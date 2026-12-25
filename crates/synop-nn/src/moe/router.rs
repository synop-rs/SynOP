use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_hal::CopyEndpoint;
use synop_math::analysis::{vector_norm, NormKind};
use synop_math::probability::shannon_entropy;

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::{join_param_path, Module, NoopParamOverlay, ParamOverlay, UnaryModule};

// ============================================================================
// SPI 1: MoeTokenProjector (Standard vs Latent MoE)
// ============================================================================

/// Open SPI projecting tokens into/out of the expert computation & EP communication space.
pub trait MoeTokenProjector: Send + Sync {
    fn projector_name(&self) -> &'static str;
    fn model_dim(&self) -> usize;
    fn expert_dim(&self) -> usize;

    /// Compresses `[T, model_dim]` -> `[T, expert_dim]` (call BEFORE EP `All-to-All` for $D/d_{\text{lat}}$ savings!).
    fn compress(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor>;
    /// Overlay-aware compress supporting LoRA/QLoRA/Adapter on `w_down` / `latent_norm`.
    fn compress_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let _ = (prefix, overlay);
        self.compress(ctx, x)
    }
    /// Expands `[T, expert_dim]` -> `[T, model_dim]` (call AFTER EP `All-to-All` combine!).
    fn expand(&self, ctx: &ComputeContext, z: &DenseTensor) -> ComputeResult<DenseTensor>;
    /// Overlay-aware expand supporting LoRA/QLoRA/Adapter on `w_up`.
    fn expand_with_overlay(
        &self,
        ctx: &ComputeContext,
        z: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let _ = (prefix, overlay);
        self.expand(ctx, z)
    }

    fn param_refs(&self) -> Vec<&DenseTensor> {
        Vec::new()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        Vec::new()
    }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> {
        Vec::new()
    }
}

/// Identity projector (`expert_dim == model_dim`) for standard MoE architectures.
pub struct IdentityProjector {
    d_model: usize,
}

impl IdentityProjector {
    pub fn new(d_model: usize) -> Self {
        Self { d_model }
    }
}

impl MoeTokenProjector for IdentityProjector {
    fn projector_name(&self) -> &'static str {
        "identity_projector"
    }
    fn model_dim(&self) -> usize {
        self.d_model
    }
    fn expert_dim(&self) -> usize {
        self.d_model
    }
    fn compress(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        clone_d2d(ctx, x)
    }
    fn expand(&self, ctx: &ComputeContext, z: &DenseTensor) -> ComputeResult<DenseTensor> {
        clone_d2d(ctx, z)
    }
}

/// NVIDIA Nemotron **Latent MoE** bottleneck projector (`D -> d_latent -> D`, e.g., 4× compression):
/// Compresses hidden tokens before Expert FFN & EP All-to-All, slashing memory traffic & comm bytes
/// by `d_model / d_latent` while enabling 4× more active experts at matched cost!
pub struct LatentBottleneckProjector {
    d_model: usize,
    d_latent: usize,
    w_down: Linear,
    w_up: Linear,
    latent_norm: Option<RmsNorm>,
}

impl LatentBottleneckProjector {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        d_latent: usize,
        use_latent_norm: bool,
        seed: u64,
    ) -> ComputeResult<Self> {
        if d_latent == 0 || d_latent > d_model {
            return Err(ComputeError::InvalidArgument(
                "LatentBottleneckProjector requires 0 < d_latent <= d_model",
            ));
        }
        let mut rng = SplitMix64::new(seed);
        let w_down = Linear::new(ctx, d_model, d_latent, &mut rng)?;
        let w_up = Linear::new(ctx, d_latent, d_model, &mut rng)?;
        let latent_norm = if use_latent_norm {
            Some(RmsNorm::new(ctx, d_latent, 1e-5)?)
        } else {
            None
        };
        Ok(Self {
            d_model,
            d_latent,
            w_down,
            w_up,
            latent_norm,
        })
    }

    pub fn compression_ratio(&self) -> f32 {
        self.d_model as f32 / self.d_latent as f32
    }
}

impl MoeTokenProjector for LatentBottleneckProjector {
    fn projector_name(&self) -> &'static str {
        "latent_bottleneck_projector"
    }
    fn model_dim(&self) -> usize {
        self.d_model
    }
    fn expert_dim(&self) -> usize {
        self.d_latent
    }
    fn compress(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.compress_with_overlay(ctx, x, "", &NoopParamOverlay)
    }
    fn compress_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let z = self.w_down.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "w_down"),
            overlay,
        )?;
        if let Some(ref norm) = self.latent_norm {
            norm.forward_infer_with_overlay(
                ctx,
                &z,
                &join_param_path(prefix, "latent_norm"),
                overlay,
            )
        } else {
            Ok(z)
        }
    }
    fn expand(&self, ctx: &ComputeContext, z: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.expand_with_overlay(ctx, z, "", &NoopParamOverlay)
    }
    fn expand_with_overlay(
        &self,
        ctx: &ComputeContext,
        z: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        self.w_up.forward_infer_with_overlay(
            ctx,
            z,
            &join_param_path(prefix, "w_up"),
            overlay,
        )
    }
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.w_down.param_refs();
        v.extend(self.w_up.param_refs());
        if let Some(ref n) = self.latent_norm {
            v.extend(n.param_refs());
        }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.w_down.param_muts();
        v.extend(self.w_up.param_muts());
        if let Some(ref mut n) = self.latent_norm {
            v.extend(n.param_muts());
        }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self.w_down.named_parameters(&join_param_path(prefix, "w_down"));
        v.extend(self.w_up.named_parameters(&join_param_path(prefix, "w_up")));
        if let Some(ref n) = self.latent_norm {
            v.extend(n.named_parameters(&join_param_path(prefix, "latent_norm")));
        }
        v
    }
}

// ============================================================================
// SPI 2 & 3: MoeRouter + DeepSeek-V3 Aux-Loss-Free Bias Balancing + Telemetry
// ============================================================================

/// Affinity scoring function applied to router logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffinityKind {
    /// Mixtral / Qwen-MoE standard: `softmax(logits)`.
    Softmax,
    /// DeepSeek-V3 standard: `sigmoid(logits)` (independent affinities before top-k renorm).
    Sigmoid,
}

/// Expert selection constraint policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingSelection {
    /// Global Top-K across all `num_experts`.
    StandardTopK,
    /// DeepSeek-V2/V3 Node/Group-Limited Routing: partitions `num_experts` into `num_groups`,
    /// picks top `topk_groups` groups (by sum of top-2 group scores), and selects Top-K ONLY inside them!
    GroupLimitedTopK {
        num_groups: usize,
        topk_groups: usize,
    },
}

/// DeepSeek-V3 Auxiliary-Loss-Free Bias Balancing state (non-differentiable per-expert routing bias).
#[derive(Debug, Clone)]
pub struct AuxLossFreeBiasState {
    /// Per-expert bias added ONLY to selection score (`s_sel = affinity + bias`), NEVER to gate weights!
    pub expert_bias: Vec<f32>,
    /// Update step size `gamma` (`b_e += gamma * sign(avg_load - load_e)`).
    pub update_rate_gamma: f32,
    /// Optional symmetric clamp `[-clamp, +clamp]` preventing extreme bias drift.
    pub bias_clamp: Option<f32>,
}

impl AuxLossFreeBiasState {
    pub fn new(num_experts: usize, update_rate_gamma: f32, bias_clamp: Option<f32>) -> Self {
        Self {
            expert_bias: vec![0.0f32; num_experts],
            update_rate_gamma,
            bias_clamp,
        }
    }

    /// DeepSeek-V3 sign-based load-balance bias update:
    /// overloaded experts (`load > avg`) get `-gamma`, underloaded experts (`load < avg`) get `+gamma`.
    pub fn update_from_loads(&mut self, expert_loads: &[usize]) {
        if expert_loads.len() != self.expert_bias.len() || expert_loads.is_empty() {
            return;
        }
        let total: usize = expert_loads.iter().sum();
        let avg = total as f32 / expert_loads.len() as f32;
        for (b, &load) in self.expert_bias.iter_mut().zip(expert_loads.iter()) {
            let err = avg - load as f32;
            if err > 1e-6 {
                *b += self.update_rate_gamma;
            } else if err < -1e-6 {
                *b -= self.update_rate_gamma;
            }
            if let Some(c) = self.bias_clamp {
                *b = b.clamp(-c, c);
            }
        }
    }
}

/// Combined load-balancing & router-stability objective configuration.
#[derive(Debug, Clone, Copy)]
pub struct MoeBalancePolicy {
    pub switch_aux_coeff: f32,
    pub seq_aux_coeff: f32,
    pub router_z_loss_coeff: f32,
    pub enable_aux_loss_free_bias: bool,
}

impl Default for MoeBalancePolicy {
    fn default() -> Self {
        Self {
            switch_aux_coeff: 0.0,
            seq_aux_coeff: 1e-4,      // DeepSeek-V3 complementary sequence-wise balance loss
            router_z_loss_coeff: 1e-3, // ST-MoE / PaLM-2 logit stabilization
            enable_aux_loss_free_bias: true,
        }
    }
}

/// Complete per-step MoE routing & load-balancing telemetry.
#[derive(Debug, Clone)]
pub struct MoeRoutingTelemetry {
    pub expert_loads: Vec<usize>,
    /// Coefficient of variation (`std / mean`) of expert token loads (`0.0` = perfectly balanced!).
    pub load_cv: f32,
    /// `max_load / mean_load` (`1.0` = perfectly balanced).
    pub max_overload_ratio: f32,
    pub total_routed_assignments: usize,
    pub dropped_assignments: usize,
    pub drop_rate: f32,
    pub switch_aux_loss: f32,
    pub seq_aux_loss: f32,
    pub router_z_loss: f32,
    pub total_balance_loss: f32,
    pub bias_min: f32,
    pub bias_max: f32,
}

/// Token dispatch strategy (Dropless MegaBlocks vs Capacity-Factor Token Dropping).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TokenDropPolicy {
    FirstCome,
    HighestProb,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MoeDispatchPolicy {
    /// Zero token drops, zero padding (variable-length expert buckets).
    Dropless,
    /// Hard per-expert token cap `ceil(factor * T * top_k / E)`; excess tokens bypass routed experts.
    CapacityFactor {
        factor: f32,
        drop_policy: TokenDropPolicy,
    },
}

/// Routing output per token before dispatch.
pub struct MoeRoutingPlan {
    /// Expert-contiguous source token indices `[M]` (each in `0..T`).
    pub packed_src_tokens: Vec<i32>,
    /// Expert-contiguous bias-free normalized gate weights `[M]`.
    pub packed_weights: Vec<f32>,
    /// Exclusive end offsets per expert (`len == num_experts`, `group_ends.last() == M`).
    pub group_ends: Vec<usize>,
    /// Per-token selected `(expert_id, gate_weight)` (for distributed EP All-to-All integration!).
    pub per_token_routes: Vec<Vec<(usize, f32)>>,
    pub telemetry: MoeRoutingTelemetry,
}

/// Configurable MoE Router supporting Softmax/Sigmoid, Group-Limited Routing, Bias Balancing,
/// Router Z-Loss, Complementary Sequence Aux Loss, and Dropless/Capacity Dispatch.
pub struct UniversalMoeRouter {
    pub gate: Linear,
    pub num_experts: usize,
    pub top_k: usize,
    pub affinity: AffinityKind,
    pub selection: RoutingSelection,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub balance_policy: MoeBalancePolicy,
    pub dispatch_policy: MoeDispatchPolicy,
    pub bias_state: AuxLossFreeBiasState,
}

impl UniversalMoeRouter {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        num_experts: usize,
        top_k: usize,
        affinity: AffinityKind,
        selection: RoutingSelection,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        balance_policy: MoeBalancePolicy,
        dispatch_policy: MoeDispatchPolicy,
        bias_gamma: f32,
        seed: u64,
    ) -> ComputeResult<Self> {
        if num_experts == 0 || top_k == 0 || top_k > num_experts {
            return Err(ComputeError::InvalidArgument(
                "UniversalMoeRouter requires 0 < top_k <= num_experts",
            ));
        }
        if let RoutingSelection::GroupLimitedTopK {
            num_groups,
            topk_groups,
        } = selection
        {
            if num_groups == 0
                || num_experts % num_groups != 0
                || topk_groups == 0
                || topk_groups > num_groups
            {
                return Err(ComputeError::InvalidArgument(
                    "GroupLimitedTopK invalid num_groups / topk_groups",
                ));
            }
        }
        let mut rng = SplitMix64::new(seed);
        let gate = Linear::new(ctx, d_model, num_experts, &mut rng)?;
        let bias_state = AuxLossFreeBiasState::new(num_experts, bias_gamma, Some(5.0));
        Ok(Self {
            gate,
            num_experts,
            top_k,
            affinity,
            selection,
            norm_topk_prob,
            routed_scaling_factor,
            balance_policy,
            dispatch_policy,
            bias_state,
        })
    }

    /// Computes routing plan & telemetry for `x_2d: [B * T, d_model]` (`seq_len = T` for seq-wise aux loss).
    pub fn route(
        &self,
        ctx: &ComputeContext,
        x_2d: &DenseTensor,
        batch_size: usize,
        seq_len: usize,
    ) -> ComputeResult<MoeRoutingPlan> {
        self.route_with_overlay(ctx, x_2d, batch_size, seq_len, "", &NoopParamOverlay)
    }

    pub fn route_with_overlay(
        &self,
        ctx: &ComputeContext,
        x_2d: &DenseTensor,
        batch_size: usize,
        seq_len: usize,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<MoeRoutingPlan> {
        let n_tok = batch_size * seq_len;
        let e_cnt = self.num_experts;
        let logits_t = self.gate.forward_infer_with_overlay(
            ctx,
            x_2d,
            &join_param_path(prefix, "gate"),
            overlay,
        )?;
        let logits = logits_t.to_f32_vec(ctx)?;

        let mut affinities = vec![0.0f32; n_tok * e_cnt];
        let mut z_loss_sum = 0.0f32;

        // 1. Compute affinities (`Softmax` or `Sigmoid`) and Router Z-Loss (`mean(logsumexp(logits)^2)`).
        for t in 0..n_tok {
            let row = &logits[t * e_cnt..(t + 1) * e_cnt];
            let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = row.iter().map(|&x| (x - max_l).exp()).sum();
            let lse = max_l + sum_exp.ln();
            z_loss_sum += lse * lse;

            match self.affinity {
                AffinityKind::Softmax => {
                    for e in 0..e_cnt {
                        affinities[t * e_cnt + e] = (row[e] - max_l).exp() / sum_exp;
                    }
                }
                AffinityKind::Sigmoid => {
                    for e in 0..e_cnt {
                        affinities[t * e_cnt + e] = 1.0f32 / (1.0f32 + (-row[e]).exp());
                    }
                }
            }
        }
        let router_z_loss = z_loss_sum / n_tok.max(1) as f32;

        // 2. Select Top-K using `sel_score = affinity + bias` (bias ONLY affects selection, NOT gate weight!).
        let mut per_expert_candidates: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e_cnt];
        let mut per_token_routes: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_tok];
        let mut raw_loads = vec![0usize; e_cnt];

        for t in 0..n_tok {
            let aff_row = &affinities[t * e_cnt..(t + 1) * e_cnt];
            let sel_scores: Vec<f32> = (0..e_cnt)
                .map(|e| {
                    if self.balance_policy.enable_aux_loss_free_bias {
                        aff_row[e] + self.bias_state.expert_bias[e]
                    } else {
                        aff_row[e]
                    }
                })
                .collect();

            // Build candidate expert set (all experts OR restricted to top `topk_groups` groups!).
            let candidate_experts: Vec<usize> = match self.selection {
                RoutingSelection::StandardTopK => (0..e_cnt).collect(),
                RoutingSelection::GroupLimitedTopK {
                    num_groups,
                    topk_groups,
                } => {
                    let per_g = e_cnt / num_groups;
                    let mut group_scores: Vec<(usize, f32)> = (0..num_groups)
                        .map(|g| {
                            let mut gs: Vec<f32> = sel_scores[g * per_g..(g + 1) * per_g].to_vec();
                            gs.sort_by(|a, b| b.total_cmp(a));
                            // DeepSeek-V3 group score = sum of top-2 scores inside group
                            let score: f32 = gs.iter().take(2.min(per_g)).sum();
                            (g, score)
                        })
                        .collect();
                    group_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let mut allowed = Vec::with_capacity(topk_groups * per_g);
                    for &(g, _) in group_scores.iter().take(topk_groups) {
                        for e in (g * per_g)..((g + 1) * per_g) {
                            allowed.push(e);
                        }
                    }
                    allowed
                }
            };

            let mut scored: Vec<(usize, f32)> = candidate_experts
                .into_iter()
                .map(|e| (e, sel_scores[e]))
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            let chosen: Vec<usize> = scored.into_iter().take(self.top_k).map(|(e, _)| e).collect();

            // Gate weights strictly use BIAS-FREE `aff_row[e]`!
            let mut weights: Vec<f32> = chosen.iter().map(|&e| aff_row[e]).collect();
            if self.norm_topk_prob {
                let s: f32 = weights.iter().sum::<f32>().max(1e-12);
                for w in &mut weights {
                    *w = (*w / s) * self.routed_scaling_factor;
                }
            } else {
                for w in &mut weights {
                    *w *= self.routed_scaling_factor;
                }
            }

            for (&e, &w) in chosen.iter().zip(weights.iter()) {
                raw_loads[e] += 1;
                per_expert_candidates[e].push((t, w));
                per_token_routes[t].push((e, w));
            }
        }

        // 3. Apply Dispatch Policy (Dropless vs CapacityFactor)
        let total_routed_assignments = n_tok * self.top_k;
        let mut dropped_assignments = 0usize;
        let mut final_loads = vec![0usize; e_cnt];
        let mut packed_src_tokens = Vec::with_capacity(total_routed_assignments);
        let mut packed_weights = Vec::with_capacity(total_routed_assignments);
        let mut group_ends = Vec::with_capacity(e_cnt);

        let cap_opt = match self.dispatch_policy {
            MoeDispatchPolicy::Dropless => None,
            MoeDispatchPolicy::CapacityFactor { factor, .. } => {
                let cap = ((factor * total_routed_assignments as f32 / e_cnt as f32).ceil() as usize).max(1);
                Some(cap)
            }
        };

        for e in 0..e_cnt {
            let mut cands = core::mem::take(&mut per_expert_candidates[e]);
            if let Some(cap) = cap_opt {
                if cands.len() > cap {
                    if let MoeDispatchPolicy::CapacityFactor {
                        drop_policy: TokenDropPolicy::HighestProb,
                        ..
                    } = self.dispatch_policy
                    {
                        cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                    }
                    dropped_assignments += cands.len() - cap;
                    cands.truncate(cap);
                }
            }
            final_loads[e] = cands.len();
            for (tok, w) in cands {
                packed_src_tokens.push(tok as i32);
                packed_weights.push(w);
            }
            group_ends.push(packed_src_tokens.len());
        }

        // 4. Switch Global Aux Loss & DeepSeek-V3 Complementary Sequence-Wise Aux Loss
        let mut mean_prob = vec![0.0f32; e_cnt];
        for t in 0..n_tok {
            let sum_a: f32 = affinities[t * e_cnt..(t + 1) * e_cnt].iter().sum::<f32>().max(1e-12);
            for e in 0..e_cnt {
                mean_prob[e] += (affinities[t * e_cnt + e] / sum_a) / n_tok.max(1) as f32;
            }
        }
        let switch_aux_loss: f32 = (0..e_cnt)
            .map(|e| {
                let f_e = raw_loads[e] as f32 / total_routed_assignments.max(1) as f32;
                e_cnt as f32 * f_e * mean_prob[e]
            })
            .sum();

        let mut seq_aux_acc = 0.0f32;
        for bi in 0..batch_size {
            let mut seq_loads = vec![0usize; e_cnt];
            let mut seq_p = vec![0.0f32; e_cnt];
            for s in 0..seq_len {
                let t = bi * seq_len + s;
                let sum_a: f32 = affinities[t * e_cnt..(t + 1) * e_cnt].iter().sum::<f32>().max(1e-12);
                for e in 0..e_cnt {
                    seq_p[e] += (affinities[t * e_cnt + e] / sum_a) / seq_len.max(1) as f32;
                }
                for &(e, _) in &per_token_routes[t] {
                    seq_loads[e] += 1;
                }
            }
            let denom = (seq_len * self.top_k).max(1) as f32;
            let s_loss: f32 = (0..e_cnt)
                .map(|e| e_cnt as f32 * (seq_loads[e] as f32 / denom) * seq_p[e])
                .sum();
            seq_aux_acc += s_loss / batch_size.max(1) as f32;
        }

        let avg_load = total_routed_assignments as f32 / e_cnt as f32;
        let centered: Vec<f64> = raw_loads.iter().map(|&l| (l as f64) - (avg_load as f64)).collect();
        let l2 = vector_norm(&centered, NormKind::L2).unwrap_or(0.0);
        let load_cv = ((l2 / (e_cnt as f64).sqrt()) as f32) / avg_load.max(1e-6);
        let _routing_entropy = if total_routed_assignments > 0 {
            let p_load: Vec<f64> = raw_loads
                .iter()
                .map(|&l| (l as f64) / (total_routed_assignments as f64))
                .collect();
            shannon_entropy(&p_load).unwrap_or(0.0)
        } else {
            0.0
        };
        let max_load = raw_loads.iter().copied().max().unwrap_or(0) as f32;
        let max_overload_ratio = max_load / avg_load.max(1e-6);
        let bias_min = self.bias_state.expert_bias.iter().copied().fold(f32::INFINITY, f32::min);
        let bias_max = self.bias_state.expert_bias.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        let total_balance_loss = self.balance_policy.switch_aux_coeff * switch_aux_loss
            + self.balance_policy.seq_aux_coeff * seq_aux_acc
            + self.balance_policy.router_z_loss_coeff * router_z_loss;

        let telemetry = MoeRoutingTelemetry {
            expert_loads: raw_loads,
            load_cv,
            max_overload_ratio,
            total_routed_assignments,
            dropped_assignments,
            drop_rate: dropped_assignments as f32 / total_routed_assignments.max(1) as f32,
            switch_aux_loss,
            seq_aux_loss: seq_aux_acc,
            router_z_loss,
            total_balance_loss,
            bias_min,
            bias_max,
        };

        Ok(MoeRoutingPlan {
            packed_src_tokens,
            packed_weights,
            group_ends,
            per_token_routes,
            telemetry,
        })
    }
}

fn clone_d2d(ctx: &ComputeContext, src: &DenseTensor) -> ComputeResult<DenseTensor> {
    let shape: Vec<i64> = src.dims()[..src.rank()].iter().map(|&d| d as i64).collect();
    let dst = DenseTensor::allocate(ctx, &shape, src.dtype())?;
    ctx.device().copy_async(
        ctx.stream().as_ref(),
        CopyEndpoint::device_buf(src.buffer(), 0),
        CopyEndpoint::device_buf(dst.buffer(), 0),
        src.byte_len(),
    )?;
    Ok(dst)
}
