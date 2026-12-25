//! Protein Folding & 3D Geometric Attention Modules (`AlphaFold2` / `AlphaFold3` / `RFdiffusion`).
//!
//! Pure-Rust `#![forbid(unsafe_code)]` implementations of:
//! - [`Rigid3D`]: `SE(3)` rigid-body frames `(R, t)` with quaternion conversion, composition, and local/global point transforms.
//! - [`InvariantPointAttention`] (`IPA`): `SE(3)`-invariant 3D rigid-frame attention combining scalar QKV, pair bias, and 3D point distance terms.
//! - [`TriangleMultiplicativeUpdate`]: Outgoing & Incoming gated triangle updates over pair representations `[N, N, C_z]`.
//! - [`TriangleAttention`]: Starting-node & Ending-node pair-biased axial self-attention over `[N, N, C_z]`.
//! - [`fape_loss`]: Clamped Frame Aligned Point Error (`SE(3)`-invariant structural loss).

use synop_compute::{
    activation, binary_broadcast, matmul, mul, permute_nd, softmax, ActivationOp,
    BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_math::algebra::{SE3, SO3};
use synop_math::analysis::{vector_distance, NormKind};

use crate::layers::{Linear, SplitMix64};
use crate::module::{Module, UnaryModule, join_param_path};
use crate::vision_norm::LayerNorm;

// ============================================================================
// 1. Rigid3D — SE(3) Rigid-Body Frames (R ∈ SO(3), t ∈ R^3)
// ============================================================================

/// Batch of `N` 3D rigid-body frames `T_i = (R_i, t_i) ∈ SE(3)`.
/// - `rot`: `N` row-major `3×3` orthonormal rotation matrices (`rot[i][r * 3 + c]`).
/// - `trans`: `N` 3D translation vectors (`trans[i] = [tx, ty, tz]`).
#[derive(Clone, Debug)]
pub struct Rigid3D {
    pub rot: Vec<[f32; 9]>,
    pub trans: Vec<[f32; 3]>,
}

impl Rigid3D {
    pub fn identity(n: usize) -> Self {
        Self {
            rot: vec![[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]; n],
            trans: vec![[0.0, 0.0, 0.0]; n],
        }
    }

    pub fn len(&self) -> usize {
        self.rot.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rot.is_empty()
    }

    /// Construct a single `SO(3)` rotation matrix from an unnormalized quaternion `[w, x, y, z]`.
    pub fn rot_from_quat(q: [f32; 4]) -> [f32; 9] {
        let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
            .sqrt()
            .max(1e-12);
        let (w, x, y, z) = (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm);
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ]
    }

    /// Returns frame `i` as a `synop_math::algebra::SE3` Lie group element.
    #[inline]
    pub fn frame_se3(&self, i: usize) -> SE3 {
        let r = self.rot[i];
        let t = self.trans[i];
        SE3 {
            rot: SO3 {
                r: [
                    r[0] as f64, r[1] as f64, r[2] as f64,
                    r[3] as f64, r[4] as f64, r[5] as f64,
                    r[6] as f64, r[7] as f64, r[8] as f64,
                ],
            },
            trans: [t[0] as f64, t[1] as f64, t[2] as f64],
        }
    }

    /// Constructs a `Rigid3D` batch from `synop_math::algebra::SE3` Lie group elements.
    pub fn from_se3_frames(frames: &[SE3]) -> Self {
        let mut rot = Vec::with_capacity(frames.len());
        let mut trans = Vec::with_capacity(frames.len());
        for f in frames {
            let r = f.rot.r;
            rot.push([
                r[0] as f32, r[1] as f32, r[2] as f32,
                r[3] as f32, r[4] as f32, r[5] as f32,
                r[6] as f32, r[7] as f32, r[8] as f32,
            ]);
            trans.push([f.trans[0] as f32, f.trans[1] as f32, f.trans[2] as f32]);
        }
        Self { rot, trans }
    }

    /// Apply frame `i` to a local 3D point `p` via `synop_math::algebra::SE3::act`.
    #[inline]
    pub fn apply_point(&self, i: usize, p: [f32; 3]) -> [f32; 3] {
        let out = self.frame_se3(i).act([p[0] as f64, p[1] as f64, p[2] as f64]);
        [out[0] as f32, out[1] as f32, out[2] as f32]
    }

    /// Apply inverse frame `T_i^{-1}` to a global 3D point `p` via `synop_math::algebra::SE3::inverse`.
    #[inline]
    pub fn invert_apply_point(&self, i: usize, p: [f32; 3]) -> [f32; 3] {
        let out = self
            .frame_se3(i)
            .inverse()
            .act([p[0] as f64, p[1] as f64, p[2] as f64]);
        [out[0] as f32, out[1] as f32, out[2] as f32]
    }

    /// Left-compose every frame in `self` with a global rigid transform `(R_g, t_g)` via `SE3::compose`.
    pub fn left_compose_global(&self, rg: [f32; 9], tg: [f32; 3]) -> Self {
        let g = SE3 {
            rot: SO3 {
                r: [
                    rg[0] as f64, rg[1] as f64, rg[2] as f64,
                    rg[3] as f64, rg[4] as f64, rg[5] as f64,
                    rg[6] as f64, rg[7] as f64, rg[8] as f64,
                ],
            },
            trans: [tg[0] as f64, tg[1] as f64, tg[2] as f64],
        };
        let composed: Vec<SE3> = (0..self.len()).map(|i| g.compose(&self.frame_se3(i))).collect();
        Self::from_se3_frames(&composed)
    }
}

/// Frame Aligned Point Error (`FAPE`, AlphaFold2 Algorithm 28):
/// Strictly `SE(3)`-invariant structural loss measuring clamped Euclidean distance
/// between predicted atoms `x_pred` and true atoms `x_true` expressed in each residue's
/// local rigid frame:
/// `FAPE = mean_{i, j} min(|| T_pred_i^{-1}(x_pred_j) - T_true_i^{-1}(x_true_j) ||_2, clamp_dist) / length_scale`.
pub fn fape_loss(
    pred_frames: &Rigid3D,
    true_frames: &Rigid3D,
    pred_points: &[[f32; 3]],
    true_points: &[[f32; 3]],
    clamp_dist: f32,
    length_scale: f32,
    eps: f32,
) -> ComputeResult<f32> {
    let n_frames = pred_frames.len();
    let n_pts = pred_points.len();
    if n_frames == 0 || n_pts == 0 || true_frames.len() != n_frames || true_points.len() != n_pts {
        return Err(ComputeError::InvalidArgument(
            "fape_loss: frame/point counts must be > 0 and match between pred and true",
        ));
    }
    if length_scale <= 0.0 || clamp_dist <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "fape_loss: clamp_dist and length_scale must be > 0",
        ));
    }
    let mut total = 0.0f64;
    for i in 0..n_frames {
        for j in 0..n_pts {
            let lp = pred_frames.invert_apply_point(i, pred_points[j]);
            let lt = true_frames.invert_apply_point(i, true_points[j]);
            let d = vector_distance(
                &[lp[0] as f64, lp[1] as f64, lp[2] as f64],
                &[lt[0] as f64, lt[1] as f64, lt[2] as f64],
                NormKind::L2,
            )?;
            let dist = ((d * d + eps as f64).sqrt() as f32).min(clamp_dist);
            total += (dist / length_scale) as f64;
        }
    }
    Ok((total / (n_frames * n_pts) as f64) as f32)
}

// ============================================================================
// 2. Invariant Point Attention (IPA — AlphaFold2 Algorithm 22 / RFdiffusion)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct IpaConfig {
    pub c_s: usize,
    pub c_z: usize,
    pub c_hidden: usize,
    pub n_heads: usize,
    pub n_qk_points: usize,
    pub n_v_points: usize,
}

/// `SE(3)`-Invariant Point Attention (`IPA`, AlphaFold2 Algorithm 22).
///
/// Combines three attention affinity terms for each head `h`:
/// 1. Standard scalar dot-product: `q_i^h · k_j^h / sqrt(c_hidden)`
/// 2. Pair representation bias: `b_{ij}^h`
/// 3. 3D rigid-frame point L2 affinity: `-0.5 * gamma_h * sum_p || T_i(q_pt_{i}^{h,p}) - T_j(k_pt_{j}^{h,p}) ||^2`
///
/// Aggregated 3D value points are mapped back into each query's local frame `T_i^{-1}` so both
/// local coordinates and their L2 norms are strictly invariant to global `SE(3)` rotations & translations.
pub struct InvariantPointAttention {
    pub cfg: IpaConfig,
    pub linear_q: Linear,
    pub linear_kv: Linear,
    pub linear_q_points: Linear,
    pub linear_kv_points: Linear,
    pub linear_b: Linear,
    /// Per-head learnable raw point weights (passed through `softplus` -> `gamma_h`).
    pub head_weights: DenseTensor,
    pub linear_out: Linear,
}

impl InvariantPointAttention {
    pub fn new(
        ctx: &ComputeContext,
        cfg: IpaConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.c_s == 0
            || cfg.c_z == 0
            || cfg.c_hidden == 0
            || cfg.n_heads == 0
            || cfg.n_qk_points == 0
            || cfg.n_v_points == 0
        {
            return Err(ComputeError::InvalidArgument(
                "IpaConfig dimensions must all be > 0",
            ));
        }
        let h = cfg.n_heads;
        let out_in = h * (cfg.c_z + cfg.c_hidden + 4 * cfg.n_v_points);
        let hw_init = vec![0.54132485f32; h]; // softplus(0.5413) ≈ 1.0
        Ok(Self {
            cfg,
            linear_q: Linear::new(ctx, cfg.c_s, h * cfg.c_hidden, rng)?,
            linear_kv: Linear::new(ctx, cfg.c_s, 2 * h * cfg.c_hidden, rng)?,
            linear_q_points: Linear::new_with_bias(ctx, cfg.c_s, h * cfg.n_qk_points * 3, rng)?,
            linear_kv_points: Linear::new_with_bias(
                ctx,
                cfg.c_s,
                h * (cfg.n_qk_points + cfg.n_v_points) * 3,
                rng,
            )?,
            linear_b: Linear::new(ctx, cfg.c_z, h, rng)?,
            head_weights: DenseTensor::from_slice(ctx, &[h as i64], &hw_init)?,
            linear_out: Linear::new_with_bias(ctx, out_in, cfg.c_s, rng)?,
        })
    }

    /// Forward pass:
    /// - `s`: single representation `[N, c_s]`
    /// - `z`: pair representation `[N, N, c_z]`
    /// - `frames`: `N` rigid-body frames `T_i ∈ SE(3)`
    /// Returns updated single representation delta `[N, c_s]`.
    pub fn forward(
        &self,
        ctx: &ComputeContext,
        s: &DenseTensor,
        z: &DenseTensor,
        frames: &Rigid3D,
    ) -> ComputeResult<DenseTensor> {
        if s.rank() != 2 || z.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "IPA::forward expects s [N, c_s] and z [N, N, c_z]",
            ));
        }
        let n = s.dims()[0];
        if s.dims()[1] != self.cfg.c_s
            || z.dims()[0] != n
            || z.dims()[1] != n
            || z.dims()[2] != self.cfg.c_z
            || frames.len() != n
        {
            return Err(ComputeError::InvalidArgument("IPA::forward shape mismatch"));
        }

        let h = self.cfg.n_heads;
        let ch = self.cfg.c_hidden;
        let cz = self.cfg.c_z;
        let nq = self.cfg.n_qk_points;
        let nv = self.cfg.n_v_points;

        let q_vec = self.linear_q.forward_infer(ctx, s)?.to_f32_vec(ctx)?;
        let kv_vec = self.linear_kv.forward_infer(ctx, s)?.to_f32_vec(ctx)?;
        let qp_local = self.linear_q_points.forward_infer(ctx, s)?.to_f32_vec(ctx)?;
        let kvp_local = self.linear_kv_points.forward_infer(ctx, s)?.to_f32_vec(ctx)?;
        let z_flat = z.reshape(&[(n * n) as i64, cz as i64])?;
        let b_vec = self.linear_b.forward_infer(ctx, &z_flat)?.to_f32_vec(ctx)?;
        let z_vec = z.to_f32_vec(ctx)?;
        let hw_raw = self.head_weights.to_f32_vec(ctx)?;

        let gamma: Vec<f32> = hw_raw
            .iter()
            .map(|&w| {
                if w > 20.0 {
                    w
                } else {
                    (1.0 + w.exp()).ln()
                }
            })
            .collect();

        // Transform local query/key/value points into global coordinates via T_i.
        let mut qp_glob = vec![[0.0f32; 3]; n * h * nq];
        let mut kp_glob = vec![[0.0f32; 3]; n * h * nq];
        let mut vp_glob = vec![[0.0f32; 3]; n * h * nv];

        for i in 0..n {
            for hi in 0..h {
                for p in 0..nq {
                    let q_off = ((i * h + hi) * nq + p) * 3;
                    qp_glob[(i * h + hi) * nq + p] = frames.apply_point(
                        i,
                        [qp_local[q_off], qp_local[q_off + 1], qp_local[q_off + 2]],
                    );
                    let kv_base = (i * h + hi) * (nq + nv);
                    let k_off = (kv_base + p) * 3;
                    kp_glob[(i * h + hi) * nq + p] = frames.apply_point(
                        i,
                        [kvp_local[k_off], kvp_local[k_off + 1], kvp_local[k_off + 2]],
                    );
                }
                for p in 0..nv {
                    let kv_base = (i * h + hi) * (nq + nv);
                    let v_off = (kv_base + nq + p) * 3;
                    vp_glob[(i * h + hi) * nv + p] = frames.apply_point(
                        i,
                        [kvp_local[v_off], kvp_local[v_off + 1], kvp_local[v_off + 2]],
                    );
                }
            }
        }

        let w_l = (1.0f32 / 3.0f32).sqrt();
        let scalar_scale = 1.0f32 / (ch as f32).sqrt();
        let pt_scale = (2.0f32 / (9.0f32 * nq as f32)).sqrt();

        let concat_dim = h * (cz + ch + 4 * nv);
        let mut concat = vec![0.0f32; n * concat_dim];

        let run_residue = |i: usize, row_out: &mut [f32]| {
            let mut cursor = 0usize;
            for hi in 0..h {
                // 1. Attention logits a_{ij}^h
                let mut logits = vec![0.0f32; n];
                let mut max_l = f32::NEG_INFINITY;
                for j in 0..n {
                    let mut dot = 0.0f32;
                    let q_off = (i * h + hi) * ch;
                    let k_off = (j * 2 * h + hi) * ch;
                    for d in 0..ch {
                        dot += q_vec[q_off + d] * kv_vec[k_off + d];
                    }
                    let bias = b_vec[(i * n + j) * h + hi];
                    let mut sq_dist = 0.0f32;
                    for p in 0..nq {
                        let a = qp_glob[(i * h + hi) * nq + p];
                        let b = kp_glob[(j * h + hi) * nq + p];
                        let dx = a[0] - b[0];
                        let dy = a[1] - b[1];
                        let dz = a[2] - b[2];
                        sq_dist += dx * dx + dy * dy + dz * dz;
                    }
                    let val = w_l * (scalar_scale * dot + bias - 0.5 * gamma[hi] * pt_scale * sq_dist);
                    logits[j] = val;
                    if val > max_l {
                        max_l = val;
                    }
                }
                let mut sum_e = 0.0f32;
                for j in 0..n {
                    logits[j] = (logits[j] - max_l).exp();
                    sum_e += logits[j];
                }
                let inv_e = 1.0 / sum_e.max(1e-12);
                for j in 0..n {
                    logits[j] *= inv_e;
                }

                // 2. Pair output: sum_j a_{ij}^h z_{ij}
                for d in 0..cz {
                    let mut acc = 0.0f32;
                    for j in 0..n {
                        acc += logits[j] * z_vec[(i * n + j) * cz + d];
                    }
                    row_out[cursor + d] = acc;
                }
                cursor += cz;

                // 3. Scalar value output: sum_j a_{ij}^h v_j^h
                for d in 0..ch {
                    let mut acc = 0.0f32;
                    for j in 0..n {
                        let v_off = (j * 2 * h + h + hi) * ch;
                        acc += logits[j] * kv_vec[v_off + d];
                    }
                    row_out[cursor + d] = acc;
                }
                cursor += ch;

                // 4. Point value output mapped back into local frame T_i^{-1} + norm
                for p in 0..nv {
                    let mut g = [0.0f32; 3];
                    for j in 0..n {
                        let vp = vp_glob[(j * h + hi) * nv + p];
                        let w = logits[j];
                        g[0] += w * vp[0];
                        g[1] += w * vp[1];
                        g[2] += w * vp[2];
                    }
                    let loc = frames.invert_apply_point(i, g);
                    let norm = (loc[0] * loc[0] + loc[1] * loc[1] + loc[2] * loc[2] + 1e-8).sqrt();
                    row_out[cursor] = loc[0];
                    row_out[cursor + 1] = loc[1];
                    row_out[cursor + 2] = loc[2];
                    row_out[cursor + 3] = norm;
                    cursor += 4;
                }
            }
        };

        if let Some(cpu) = ctx.cpu_device() {
            cpu.pool()
                .parallel_for_chunks_mut(&mut concat, concat_dim, 2, run_residue);
        } else {
            for (i, row_out) in concat.chunks_exact_mut(concat_dim).enumerate() {
                run_residue(i, row_out);
            }
        }

        let concat_t = DenseTensor::from_slice(ctx, &[n as i64, concat_dim as i64], &concat)?;
        self.linear_out.forward_infer(ctx, &concat_t)
    }
}

impl Module for InvariantPointAttention {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.linear_q.param_refs());
        v.extend(self.linear_kv.param_refs());
        v.extend(self.linear_q_points.param_refs());
        v.extend(self.linear_kv_points.param_refs());
        v.extend(self.linear_b.param_refs());
        v.push(&self.head_weights);
        v.extend(self.linear_out.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.linear_q.param_muts());
        v.extend(self.linear_kv.param_muts());
        v.extend(self.linear_q_points.param_muts());
        v.extend(self.linear_kv_points.param_muts());
        v.extend(self.linear_b.param_muts());
        v.push(&mut self.head_weights);
        v.extend(self.linear_out.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = Vec::new();
        v.extend(self.linear_q.named_parameters(&join_param_path(prefix, "linear_q")));
        v.extend(self.linear_kv.named_parameters(&join_param_path(prefix, "linear_kv")));
        v.extend(self.linear_q_points.named_parameters(&join_param_path(prefix, "linear_q_points")));
        v.extend(self.linear_kv_points.named_parameters(&join_param_path(prefix, "linear_kv_points")));
        v.extend(self.linear_b.named_parameters(&join_param_path(prefix, "linear_b")));
        v.push((join_param_path(prefix, "head_weights"), &self.head_weights));
        v.extend(self.linear_out.named_parameters(&join_param_path(prefix, "linear_out")));
        v
    }
}

// ============================================================================
// 3. Triangle Multiplicative Update (AlphaFold2 Algorithms 11 & 12)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriangleDirection {
    /// Outgoing edges: `sum_k a_{ik} ⊙ b_{jk}` (Algorithm 11)
    Outgoing,
    /// Incoming edges: `sum_k a_{ki} ⊙ b_{kj}` (Algorithm 12)
    Incoming,
}

/// Gated Triangle Multiplicative Update over pair representation `Z [N, N, c_z]`.
pub struct TriangleMultiplicativeUpdate {
    pub c_z: usize,
    pub c_hidden: usize,
    pub direction: TriangleDirection,
    pub norm_in: LayerNorm,
    pub linear_a_p: Linear,
    pub linear_a_g: Linear,
    pub linear_b_p: Linear,
    pub linear_b_g: Linear,
    pub norm_out: LayerNorm,
    pub linear_z: Linear,
    pub linear_g: Linear,
}

impl TriangleMultiplicativeUpdate {
    pub fn new(
        ctx: &ComputeContext,
        c_z: usize,
        c_hidden: usize,
        direction: TriangleDirection,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if c_z == 0 || c_hidden == 0 {
            return Err(ComputeError::InvalidArgument(
                "TriangleMultiplicativeUpdate: c_z and c_hidden must be > 0",
            ));
        }
        Ok(Self {
            c_z,
            c_hidden,
            direction,
            norm_in: LayerNorm::new(ctx, c_z, 1e-5)?,
            linear_a_p: Linear::new_with_bias(ctx, c_z, c_hidden, rng)?,
            linear_a_g: Linear::new_with_bias(ctx, c_z, c_hidden, rng)?,
            linear_b_p: Linear::new_with_bias(ctx, c_z, c_hidden, rng)?,
            linear_b_g: Linear::new_with_bias(ctx, c_z, c_hidden, rng)?,
            norm_out: LayerNorm::new(ctx, c_hidden, 1e-5)?,
            linear_z: Linear::new_with_bias(ctx, c_hidden, c_z, rng)?,
            linear_g: Linear::new_with_bias(ctx, c_z, c_z, rng)?,
        })
    }

    /// Forward pass on `z [N, N, c_z]` -> returns residual update `[N, N, c_z]`.
    /// 100% device-resident batched GEMM (`matmul` over `[c_hidden, N, N]`, zero D2H).
    pub fn forward(&self, ctx: &ComputeContext, z: &DenseTensor) -> ComputeResult<DenseTensor> {
        if z.rank() != 3 || z.dims()[0] != z.dims()[1] || z.dims()[2] != self.c_z {
            return Err(ComputeError::InvalidArgument(
                "TriangleMultiplicativeUpdate::forward expects [N, N, c_z]",
            ));
        }
        let n = z.dims()[0];
        let ch = self.c_hidden;
        let cz = self.c_z;

        let z_flat = z.reshape(&[(n * n) as i64, cz as i64])?;
        let zn = self.norm_in.forward_infer(ctx, &z_flat)?;

        let ap = self.linear_a_p.forward_infer(ctx, &zn)?;
        let ag = activation(ctx, &self.linear_a_g.forward_infer(ctx, &zn)?, ActivationOp::Sigmoid)?;
        let bp = self.linear_b_p.forward_infer(ctx, &zn)?;
        let bg = activation(ctx, &self.linear_b_g.forward_infer(ctx, &zn)?, ActivationOp::Sigmoid)?;
        let g_out = activation(ctx, &self.linear_g.forward_infer(ctx, &zn)?, ActivationOp::Sigmoid)?;

        let a = mul(ctx, &ap, &ag)?.reshape(&[n as i64, n as i64, ch as i64])?;
        let b = mul(ctx, &bp, &bg)?.reshape(&[n as i64, n as i64, ch as i64])?;

        // Batched GEMM over channel axis [ch, N, N] (multi-core CPU or CUDA cuBLAS)
        let tri_cnn = match self.direction {
            TriangleDirection::Outgoing => {
                // tri[c, i, j] = sum_k a[c, i, k] * b[c, j, k] = a_c @ b_c^T
                let a_c = permute_nd(ctx, &a, &[2, 0, 1])?;
                let b_c = permute_nd(ctx, &b, &[2, 0, 1])?;
                matmul(ctx, &a_c, &b_c, true)?
            }
            TriangleDirection::Incoming => {
                // tri[c, i, j] = sum_k a[c, k, i] * b[c, k, j] = (a_c^T) @ b_c
                let a_ct = permute_nd(ctx, &a, &[2, 1, 0])?;
                let b_c = permute_nd(ctx, &b, &[2, 0, 1])?;
                matmul(ctx, &a_ct, &b_c, false)?
            }
        };

        let tri_t = permute_nd(ctx, &tri_cnn, &[1, 2, 0])?
            .reshape(&[(n * n) as i64, ch as i64])?;
        let tri_n = self.norm_out.forward_infer(ctx, &tri_t)?;
        let proj = self.linear_z.forward_infer(ctx, &tri_n)?;
        let out = mul(ctx, &g_out, &proj)?;
        out.reshape(&[n as i64, n as i64, cz as i64])
    }
}

impl Module for TriangleMultiplicativeUpdate {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.norm_in.param_refs());
        v.extend(self.linear_a_p.param_refs());
        v.extend(self.linear_a_g.param_refs());
        v.extend(self.linear_b_p.param_refs());
        v.extend(self.linear_b_g.param_refs());
        v.extend(self.norm_out.param_refs());
        v.extend(self.linear_z.param_refs());
        v.extend(self.linear_g.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.norm_in.param_muts());
        v.extend(self.linear_a_p.param_muts());
        v.extend(self.linear_a_g.param_muts());
        v.extend(self.linear_b_p.param_muts());
        v.extend(self.linear_b_g.param_muts());
        v.extend(self.norm_out.param_muts());
        v.extend(self.linear_z.param_muts());
        v.extend(self.linear_g.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = Vec::new();
        v.extend(self.norm_in.named_parameters(&join_param_path(prefix, "norm_in")));
        v.extend(self.linear_a_p.named_parameters(&join_param_path(prefix, "linear_a_p")));
        v.extend(self.linear_a_g.named_parameters(&join_param_path(prefix, "linear_a_g")));
        v.extend(self.linear_b_p.named_parameters(&join_param_path(prefix, "linear_b_p")));
        v.extend(self.linear_b_g.named_parameters(&join_param_path(prefix, "linear_b_g")));
        v.extend(self.norm_out.named_parameters(&join_param_path(prefix, "norm_out")));
        v.extend(self.linear_z.named_parameters(&join_param_path(prefix, "linear_z")));
        v.extend(self.linear_g.named_parameters(&join_param_path(prefix, "linear_g")));
        v
    }
}

// ============================================================================
// 4. Triangle Self-Attention (AlphaFold2 Algorithms 13 & 14)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriangleAttnAxis {
    /// Around starting node `i` (row-wise attention over `j, k` with bias `b_{jk}`)
    StartingNode,
    /// Around ending node `j` (column-wise attention over `i, k` with bias `b_{ki}`)
    EndingNode,
}

/// Pair-biased Triangle Self-Attention over `[N, N, c_z]` with output gating.
pub struct TriangleAttention {
    pub c_z: usize,
    pub c_hidden: usize,
    pub n_heads: usize,
    pub axis: TriangleAttnAxis,
    pub norm: LayerNorm,
    pub linear_q: Linear,
    pub linear_k: Linear,
    pub linear_v: Linear,
    pub linear_b: Linear,
    pub linear_g: Linear,
    pub linear_out: Linear,
}

impl TriangleAttention {
    pub fn new(
        ctx: &ComputeContext,
        c_z: usize,
        c_hidden: usize,
        n_heads: usize,
        axis: TriangleAttnAxis,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if c_z == 0 || c_hidden == 0 || n_heads == 0 {
            return Err(ComputeError::InvalidArgument(
                "TriangleAttention dimensions must be > 0",
            ));
        }
        let hc = n_heads * c_hidden;
        Ok(Self {
            c_z,
            c_hidden,
            n_heads,
            axis,
            norm: LayerNorm::new(ctx, c_z, 1e-5)?,
            linear_q: Linear::new(ctx, c_z, hc, rng)?,
            linear_k: Linear::new(ctx, c_z, hc, rng)?,
            linear_v: Linear::new(ctx, c_z, hc, rng)?,
            linear_b: Linear::new(ctx, c_z, n_heads, rng)?,
            linear_g: Linear::new_with_bias(ctx, c_z, hc, rng)?,
            linear_out: Linear::new_with_bias(ctx, hc, c_z, rng)?,
        })
    }

    /// 100% device-resident pair-biased Triangle Self-Attention (batched GEMM + softmax, zero D2H).
    pub fn forward(&self, ctx: &ComputeContext, z: &DenseTensor) -> ComputeResult<DenseTensor> {
        if z.rank() != 3 || z.dims()[0] != z.dims()[1] || z.dims()[2] != self.c_z {
            return Err(ComputeError::InvalidArgument(
                "TriangleAttention::forward expects [N, N, c_z]",
            ));
        }
        let n = z.dims()[0];
        let cz = self.c_z;
        let ch = self.c_hidden;
        let h = self.n_heads;
        let hc = h * ch;
        let nh = n * h;

        let z_flat = z.reshape(&[(n * n) as i64, cz as i64])?;
        let zn = self.norm.forward_infer(ctx, &z_flat)?;
        let q4 = self
            .linear_q
            .forward_infer(ctx, &zn)?
            .reshape(&[n as i64, n as i64, h as i64, ch as i64])?;
        let k4 = self
            .linear_k
            .forward_infer(ctx, &zn)?
            .reshape(&[n as i64, n as i64, h as i64, ch as i64])?;
        let v4 = self
            .linear_v
            .forward_infer(ctx, &zn)?
            .reshape(&[n as i64, n as i64, h as i64, ch as i64])?;
        let b3 = self
            .linear_b
            .forward_infer(ctx, &zn)?
            .reshape(&[n as i64, n as i64, h as i64])?;
        let g_gate = activation(
            ctx,
            &self.linear_g.forward_infer(ctx, &zn)?,
            ActivationOp::Sigmoid,
        )?;

        let (perm_qkv, perm_b, perm_inv) = match self.axis {
            // StartingNode (row i fixed): [i, j, h, ch] -> [i, h, j, ch]; bias b[j, k, h] -> [1, h, j, k]
            TriangleAttnAxis::StartingNode => ([0, 2, 1, 3], [2, 0, 1], [0, 2, 1, 3]),
            // EndingNode (col j fixed): [i, j, h, ch] -> [j, h, i, ch]; bias b[k, i, h] -> [1, h, i, k]
            TriangleAttnAxis::EndingNode => ([1, 2, 0, 3], [2, 1, 0], [2, 0, 1, 3]),
        };

        let q_nh = permute_nd(ctx, &q4, &perm_qkv)?.reshape(&[nh as i64, n as i64, ch as i64])?;
        let k_nh = permute_nd(ctx, &k4, &perm_qkv)?.reshape(&[nh as i64, n as i64, ch as i64])?;
        let v_nh = permute_nd(ctx, &v4, &perm_qkv)?.reshape(&[nh as i64, n as i64, ch as i64])?;

        let scale_t = DenseTensor::from_slice(ctx, &[1], &[1.0f32 / (ch as f32).sqrt()])?;
        let scores = binary_broadcast(ctx, &matmul(ctx, &q_nh, &k_nh, true)?, &scale_t, BinaryBroadcastOp::Mul)?
            .reshape(&[n as i64, h as i64, n as i64, n as i64])?;
        let b_4d = permute_nd(ctx, &b3, &perm_b)?
            .reshape(&[1, h as i64, n as i64, n as i64])?;
        let logits = binary_broadcast(ctx, &scores, &b_4d, BinaryBroadcastOp::Add)?
            .reshape(&[nh as i64, n as i64, n as i64])?;
        let probs = softmax(ctx, &logits)?;
        let out_nh = matmul(ctx, &probs, &v_nh, false)?
            .reshape(&[n as i64, h as i64, n as i64, ch as i64])?;
        let attn_flat = permute_nd(ctx, &out_nh, &perm_inv)?
            .reshape(&[(n * n) as i64, hc as i64])?;
        let gated = mul(ctx, &g_gate, &attn_flat)?;
        let y = self.linear_out.forward_infer(ctx, &gated)?;
        y.reshape(&[n as i64, n as i64, cz as i64])
    }
}

impl Module for TriangleAttention {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.norm.param_refs());
        v.extend(self.linear_q.param_refs());
        v.extend(self.linear_k.param_refs());
        v.extend(self.linear_v.param_refs());
        v.extend(self.linear_b.param_refs());
        v.extend(self.linear_g.param_refs());
        v.extend(self.linear_out.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.norm.param_muts());
        v.extend(self.linear_q.param_muts());
        v.extend(self.linear_k.param_muts());
        v.extend(self.linear_v.param_muts());
        v.extend(self.linear_b.param_muts());
        v.extend(self.linear_g.param_muts());
        v.extend(self.linear_out.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = Vec::new();
        v.extend(self.norm.named_parameters(&join_param_path(prefix, "norm")));
        v.extend(self.linear_q.named_parameters(&join_param_path(prefix, "linear_q")));
        v.extend(self.linear_k.named_parameters(&join_param_path(prefix, "linear_k")));
        v.extend(self.linear_v.named_parameters(&join_param_path(prefix, "linear_v")));
        v.extend(self.linear_b.named_parameters(&join_param_path(prefix, "linear_b")));
        v.extend(self.linear_g.named_parameters(&join_param_path(prefix, "linear_g")));
        v.extend(self.linear_out.named_parameters(&join_param_path(prefix, "linear_out")));
        v
    }
}

// ============================================================================
// Unit Tests (Exact SE(3) Invariance & Triangle Pair Consistency)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipa_and_fape_exact_se3_invariance() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let mut rng = SplitMix64::new(77);
        let n = 5usize;
        let ipa = InvariantPointAttention::new(
            &ctx,
            IpaConfig {
                c_s: 8,
                c_z: 4,
                c_hidden: 4,
                n_heads: 2,
                n_qk_points: 2,
                n_v_points: 2,
            },
            &mut rng,
        )
        .unwrap();

        let s_data: Vec<f32> = (0..n * 8).map(|i| ((i as f32) * 0.21).sin()).collect();
        let z_data: Vec<f32> = (0..n * n * 4).map(|i| ((i as f32) * 0.17).cos()).collect();
        let s = DenseTensor::from_slice(&ctx, &[n as i64, 8], &s_data).unwrap();
        let z = DenseTensor::from_slice(&ctx, &[n as i64, n as i64, 4], &z_data).unwrap();

        let mut rot = Vec::with_capacity(n);
        let mut trans = Vec::with_capacity(n);
        for i in 0..n {
            let f = i as f32 + 1.0;
            rot.push(Rigid3D::rot_from_quat([1.0, 0.3 * f, -0.2 * f, 0.1 * f]));
            trans.push([1.5 * f, -0.7 * f, 0.4 * f]);
        }
        let frames = Rigid3D { rot, trans };

        // Arbitrary global SE(3) rotation + large translation
        let rg = Rigid3D::rot_from_quat([0.5, -0.4, 0.6, 0.3]);
        let tg = [123.4, -56.7, 89.1];
        let frames_se3 = frames.left_compose_global(rg, tg);

        let y1 = ipa.forward(&ctx, &s, &z, &frames).unwrap().to_f32_vec(&ctx).unwrap();
        let y2 = ipa.forward(&ctx, &s, &z, &frames_se3).unwrap().to_f32_vec(&ctx).unwrap();
        let max_diff = y1
            .iter()
            .zip(y2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "IPA violated SE(3) invariance: max_diff={max_diff}"
        );

        // Verify FAPE SE(3) invariance under independent global rigid transform on predicted structure
        let pts_pred: Vec<[f32; 3]> = (0..n).map(|i| [i as f32, 0.5 * i as f32, -0.3]).collect();
        let pts_true: Vec<[f32; 3]> = (0..n).map(|i| [i as f32 + 0.1, 0.5 * i as f32, 0.0]).collect();
        let pts_pred_se3: Vec<[f32; 3]> = pts_pred
            .iter()
            .map(|&p| {
                [
                    rg[0] * p[0] + rg[1] * p[1] + rg[2] * p[2] + tg[0],
                    rg[3] * p[0] + rg[4] * p[1] + rg[5] * p[2] + tg[1],
                    rg[6] * p[0] + rg[7] * p[1] + rg[8] * p[2] + tg[2],
                ]
            })
            .collect();
        let l1 = fape_loss(&frames, &frames, &pts_pred, &pts_true, 10.0, 10.0, 1e-8).unwrap();
        let l2 = fape_loss(&frames_se3, &frames, &pts_pred_se3, &pts_true, 10.0, 10.0, 1e-8).unwrap();
        assert!(
            (l1 - l2).abs() < 1e-4,
            "FAPE violated SE(3) invariance: l1={l1}, l2={l2}"
        );
    }

    #[test]
    fn triangle_mult_and_triangle_attn_shapes_and_finite() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let mut rng = SplitMix64::new(99);
        let n = 4usize;
        let cz = 8usize;
        let z_data: Vec<f32> = (0..n * n * cz).map(|i| ((i as f32) * 0.11).sin()).collect();
        let z = DenseTensor::from_slice(&ctx, &[n as i64, n as i64, cz as i64], &z_data).unwrap();

        let tri_out = TriangleMultiplicativeUpdate::new(
            &ctx,
            cz,
            6,
            TriangleDirection::Outgoing,
            &mut rng,
        )
        .unwrap();
        let tri_in = TriangleMultiplicativeUpdate::new(
            &ctx,
            cz,
            6,
            TriangleDirection::Incoming,
            &mut rng,
        )
        .unwrap();
        let y_out = tri_out.forward(&ctx, &z).unwrap();
        let y_in = tri_in.forward(&ctx, &z).unwrap();
        assert_eq!(&y_out.dims()[..3], &[n, n, cz]);
        assert_eq!(&y_in.dims()[..3], &[n, n, cz]);
        assert!(y_out.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));
        assert!(y_in.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));

        let ta_start =
            TriangleAttention::new(&ctx, cz, 4, 2, TriangleAttnAxis::StartingNode, &mut rng)
                .unwrap();
        let ta_end =
            TriangleAttention::new(&ctx, cz, 4, 2, TriangleAttnAxis::EndingNode, &mut rng)
                .unwrap();
        let ys = ta_start.forward(&ctx, &z).unwrap();
        let ye = ta_end.forward(&ctx, &z).unwrap();
        assert_eq!(&ys.dims()[..3], &[n, n, cz]);
        assert_eq!(&ye.dims()[..3], &[n, n, cz]);
        assert!(ys.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));
        assert!(ye.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));
    }
}
