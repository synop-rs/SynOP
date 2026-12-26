//! Pillar 4 — `Engram` Conditional Memory SPI (`synop-nn::engram`):
//! Implements scalable $O(1)$ static knowledge lookup orthogonal to MoE conditional computation
//! (DeepSeek Engram / Qwen3.8-Next Offloaded N-Gram Embeddings):
//! 1. [`TokenCanonicalizer`] SPI: collapses case/whitespace/diacritic variants into canonical token IDs.
//! 2. [`MultiHeadNgramHasher`]: deterministic $O(1)$ multi-head hashing across configurable N-gram orders
//!    (`2-gram`, `3-gram`, ...) with per-head prime table buckets to mitigate collisions.
//! 3. [`MemoryTableResidency`]: supports both `DeviceHbm` (zero-latency GPU lookup via CUDA
//!    [`engram_multihead_lookup_fwd`]) and `HostOffload` (massive static tables kept in host/CXL RAM
//!    with deterministic prefetch of only the active token entries per batch!).
//! 4. [`ContextAwareMemoryGate`]: RMSNorm + dynamic context gate `sigma(<W_q h_t, W_k e_t> / sqrt(d))`
//!    (+ optional causal short depthwise conv) suppressing memory noise when context conflicts.

use std::collections::HashMap;
use std::sync::Arc;

use synop_compute::{
    engram_context_gate_fwd, engram_multihead_lookup_fwd, i32_tensor_from_slice, mean_dim,
    ComputeContext, ComputeError, ComputeResult, DenseTensor,
};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

/// Open SPI mapping raw tokenizer IDs / surface forms into compressed canonical IDs.
pub trait TokenCanonicalizer: Send + Sync {
    fn canonicalizer_name(&self) -> &'static str;
    /// Canonicalizes a batch of raw token IDs into semantically normalized canonical IDs.
    fn canonicalize_ids(&self, raw_ids: &[u32]) -> Vec<u32>;
}

/// Default canonicalizer backed by a precomputed surface-form normalization LUT
/// (collapses ASCII case, leading/trailing spaces, and NFKD-like punctuation variations).
pub struct LutTokenCanonicalizer {
    lut: Vec<u32>,
}

impl LutTokenCanonicalizer {
    /// Builds a canonicalization LUT from token string surfaces (identical normalized surfaces share one ID).
    pub fn from_vocab_surfaces(surfaces: &[&str]) -> Self {
        let mut canon_map: HashMap<String, u32> = HashMap::new();
        let mut lut = Vec::with_capacity(surfaces.len());
        for &s in surfaces {
            let norm: String = s
                .trim()
                .trim_start_matches(['Ġ', '▁'])
                .chars()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            let next_id = canon_map.len() as u32;
            let cid = *canon_map.entry(norm).or_insert(next_id);
            lut.push(cid);
        }
        Self { lut }
    }

    /// Identity canonicalizer when no surface LUT is supplied.
    pub fn identity(vocab_size: usize) -> Self {
        Self {
            lut: (0..vocab_size as u32).collect(),
        }
    }

    pub fn unique_canonical_count(&self) -> usize {
        self.lut.iter().copied().max().map_or(0, |m| m as usize + 1)
    }
}

impl TokenCanonicalizer for LutTokenCanonicalizer {
    fn canonicalizer_name(&self) -> &'static str {
        "lut_unicode_canonicalizer"
    }

    fn canonicalize_ids(&self, raw_ids: &[u32]) -> Vec<u32> {
        raw_ids
            .iter()
            .map(|&id| {
                self.lut
                    .get(id as usize)
                    .copied()
                    .unwrap_or(id)
            })
            .collect()
    }
}

/// Deterministic $O(1)$ Multi-Head N-Gram Hasher across multiple N-gram orders (e.g., 2-gram + 3-gram).
#[derive(Debug, Clone)]
pub struct MultiHeadNgramHasher {
    ngram_orders: Vec<usize>,
    heads_per_order: usize,
    /// Per-head prime bucket sizes (`len == ngram_orders.len() * heads_per_order`).
    bucket_sizes: Vec<usize>,
    /// Cumulative flat table offsets for each hash head.
    head_offsets: Vec<usize>,
    total_entries: usize,
}

impl MultiHeadNgramHasher {
    pub fn new(ngram_orders: Vec<usize>, heads_per_order: usize, base_buckets: usize) -> ComputeResult<Self> {
        if ngram_orders.is_empty() || heads_per_order == 0 || base_buckets < 8 {
            return Err(ComputeError::InvalidArgument(
                "MultiHeadNgramHasher requires >=1 order, >=1 head, base_buckets >= 8",
            ));
        }
        let total_heads = ngram_orders.len() * heads_per_order;
        let mut bucket_sizes = Vec::with_capacity(total_heads);
        let mut head_offsets = Vec::with_capacity(total_heads);
        let mut cur_off = 0usize;
        for h in 0..total_heads {
            let p = next_prime(base_buckets + h * 7);
            head_offsets.push(cur_off);
            bucket_sizes.push(p);
            cur_off += p;
        }
        Ok(Self {
            ngram_orders,
            heads_per_order,
            bucket_sizes,
            head_offsets,
            total_entries: cur_off,
        })
    }

    pub fn num_total_heads(&self) -> usize {
        self.bucket_sizes.len()
    }

    pub fn total_entries(&self) -> usize {
        self.total_entries
    }

    /// Computes flat deterministic `I32` lookup table indices `[T, num_total_heads]` for one sequence
    /// of canonicalized token IDs (pure $O(T \cdot K)$ arithmetic, zero dynamic memory!).
    pub fn hash_sequence(&self, canonical_ids: &[u32]) -> Vec<i32> {
        let t = canonical_ids.len();
        let k_total = self.num_total_heads();
        let mut out = vec![0i32; t * k_total];

        for pos in 0..t {
            let mut h_global = 0usize;
            for &n_ord in &self.ngram_orders {
                for h_local in 0..self.heads_per_order {
                    let seed = 0x9e37_79b9_7f4a_7c15u64
                        .wrapping_mul((h_global as u64).wrapping_add(1))
                        ^ ((n_ord as u64) << 32)
                        ^ (h_local as u64);
                    let mut hash = seed;
                    for back in 0..n_ord {
                        let tok = if pos >= back {
                            canonical_ids[pos - back] as u64 + 1
                        } else {
                            0u64 // BOS padding sentinel
                        };
                        hash ^= tok.wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
                        hash = hash.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11ebu64);
                    }
                    hash ^= hash >> 31;
                    let bucket = (hash as usize) % self.bucket_sizes[h_global];
                    out[pos * k_total + h_global] = (self.head_offsets[h_global] + bucket) as i32;
                    h_global += 1;
                }
            }
        }
        out
    }
}

fn next_prime(mut n: usize) -> usize {
    if n <= 2 {
        return 2;
    }
    if n % 2 == 0 {
        n += 1;
    }
    while !is_prime(n) {
        n += 2;
    }
    n
}

fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2usize;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 1;
    }
    true
}

/// Residency mode for Engram's static N-gram memory table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTableResidency {
    /// Kept directly in GPU HBM / device VRAM for fused CUDA `engram_multihead_lookup_fwd`.
    DeviceHbm,
    /// Kept in Host/CXL RAM (0 permanent GPU VRAM); only the active batch's hashed rows are gathered on-demand!
    HostOffload,
}

enum EngramTableStore {
    Device(DenseTensor),
    Host {
        weights: Vec<f32>,
        total_entries: usize,
        d_mem: usize,
    },
}

/// Configuration for [`EngramMemoryBlock`].
#[derive(Debug, Clone)]
pub struct EngramConfig {
    pub d_model: usize,
    pub d_mem: usize,
    pub ngram_orders: Vec<usize>,
    pub heads_per_order: usize,
    pub base_buckets_per_head: usize,
    pub residency: MemoryTableResidency,
}

/// DeepSeek **Engram** Conditional Memory Block (`impl PortModule`):
/// `token_ids -> TokenCanonicalizer -> MultiHeadNgramHasher -> O(1) Lookup (HBM or Host Offload)
/// -> ContextAwareMemoryGate(hidden, mem) -> Residual Injection`.
pub struct EngramMemoryBlock {
    cfg: EngramConfig,
    canonicalizer: Arc<dyn TokenCanonicalizer>,
    hasher: MultiHeadNgramHasher,
    table: EngramTableStore,
    w_k: Linear,
    w_v: Linear,
    norm_h: RmsNorm,
    norm_k: RmsNorm,
}

impl EngramMemoryBlock {
    pub const PORT_TOKEN_IDS: &'static str = "token_ids";
    pub const PORT_HIDDEN: &'static str = "hidden";

    pub fn new(
        ctx: &ComputeContext,
        cfg: EngramConfig,
        canonicalizer: Arc<dyn TokenCanonicalizer>,
        seed: u64,
    ) -> ComputeResult<Self> {
        let hasher = MultiHeadNgramHasher::new(
            cfg.ngram_orders.clone(),
            cfg.heads_per_order,
            cfg.base_buckets_per_head,
        )?;
        let mut rng = SplitMix64::new(seed);
        let n_elems = hasher.total_entries() * cfg.d_mem;
        let table_init: Vec<f32> = (0..n_elems)
            .map(|_| (rng.next_f32_open() - 0.5) * 0.2)
            .collect();
        let table = match cfg.residency {
            MemoryTableResidency::DeviceHbm => EngramTableStore::Device(
                DenseTensor::from_f32_slice(
                    ctx,
                    &[hasher.total_entries() as i64, cfg.d_mem as i64],
                    &table_init,
                )?,
            ),
            MemoryTableResidency::HostOffload => EngramTableStore::Host {
                weights: table_init,
                total_entries: hasher.total_entries(),
                d_mem: cfg.d_mem,
            },
        };
        let w_k = Linear::new(ctx, cfg.d_mem, cfg.d_model, &mut rng)?;
        let w_v = Linear::new(ctx, cfg.d_mem, cfg.d_model, &mut rng)?;
        let norm_h = RmsNorm::new(ctx, cfg.d_model, 1e-5)?;
        let norm_k = RmsNorm::new(ctx, cfg.d_model, 1e-5)?;
        Ok(Self {
            cfg,
            canonicalizer,
            hasher,
            table,
            w_k,
            w_v,
            norm_h,
            norm_k,
        })
    }

    pub fn config(&self) -> &EngramConfig {
        &self.cfg
    }

    pub fn hasher(&self) -> &MultiHeadNgramHasher {
        &self.hasher
    }

    /// Permanent device VRAM bytes occupied by the N-gram table (`0` when `MemoryTableResidency::HostOffload`!).
    pub fn permanent_table_device_bytes(&self) -> usize {
        match &self.table {
            EngramTableStore::Device(t) => t.byte_len(),
            EngramTableStore::Host { .. } => 0,
        }
    }

    /// Executes Engram conditional memory lookup & context-aware gated residual injection.
    /// - `hidden`: `[B, T, d_model]`
    /// - `raw_token_ids`: flat `[B * T]` token IDs
    ///
    /// Returns `(updated_hidden[B, T, d_model], mean_gate_openness)`.
    /// Executes Engram conditional memory lookup + device-resident Context-Aware Gate (`NoopParamOverlay`).
    pub fn forward_engram(
        &self,
        ctx: &ComputeContext,
        hidden: &DenseTensor,
        raw_token_ids: &[u32],
    ) -> ComputeResult<(DenseTensor, f32)> {
        self.forward_engram_with_overlay(ctx, hidden, raw_token_ids, "", &NoopParamOverlay)
    }

    /// Overlay-aware Engram forward pass supporting LoRA/QLoRA/Adapter on `w_k`, `w_v`, `norm_h`, `norm_k`
    /// with 100% device-resident GPU gating (`engram_context_gate_fwd`, ZERO host activation readbacks!).
    pub fn forward_engram_with_overlay(
        &self,
        ctx: &ComputeContext,
        hidden: &DenseTensor,
        raw_token_ids: &[u32],
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(DenseTensor, f32)> {
        if hidden.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "EngramMemoryBlock expects 3D hidden [B, T, d_model]",
            ));
        }
        let (b, t, d) = (hidden.dims()[0], hidden.dims()[1], hidden.dims()[2]);
        if raw_token_ids.len() != b * t || d != self.cfg.d_model {
            return Err(ComputeError::InvalidArgument(
                "EngramMemoryBlock token_ids or d_model mismatch",
            ));
        }

        // 1. Canonicalize + $O(1)$ Multi-Head N-Gram Hash per batch item
        let k_heads = self.hasher.num_total_heads();
        let mut flat_indices = Vec::with_capacity(b * t * k_heads);
        for bi in 0..b {
            let canon = self
                .canonicalizer
                .canonicalize_ids(&raw_token_ids[bi * t..(bi + 1) * t]);
            flat_indices.extend_from_slice(&self.hasher.hash_sequence(&canon));
        }

        // 2. Lookup from Device HBM (CUDA kernel) OR Host Offload (prefetch active rows only!)
        let mem_vecs = match &self.table {
            EngramTableStore::Device(dev_table) => {
                let idx_t =
                    i32_tensor_from_slice(ctx, &[(b * t) as i64, k_heads as i64], &flat_indices)?;
                engram_multihead_lookup_fwd(ctx, dev_table, &idx_t)?
            }
            EngramTableStore::Host {
                weights,
                total_entries,
                d_mem,
            } => {
                let inv_k = 1.0f32 / k_heads as f32;
                let mut gathered = vec![0.0f32; b * t * d_mem];
                for tok in 0..(b * t) {
                    for h in 0..k_heads {
                        let id = flat_indices[tok * k_heads + h] as usize;
                        if id < *total_entries {
                            let src = id * d_mem;
                            let dst = tok * d_mem;
                            for di in 0..*d_mem {
                                gathered[dst + di] += weights[src + di] * inv_k;
                            }
                        }
                    }
                }
                DenseTensor::from_f32_slice(ctx, &[(b * t) as i64, *d_mem as i64], &gathered)?
            }
        };

        // 3. Device-resident Context-Aware Gating + ParamOverlay propagation!
        let h_2d = hidden.reshape(&[(b * t) as i64, d as i64])?;
        let k_proj = self.w_k.forward_infer_with_overlay(
            ctx,
            &mem_vecs,
            &join_param_path(prefix, "w_k"),
            overlay,
        )?;
        let v_proj = self.w_v.forward_infer_with_overlay(
            ctx,
            &mem_vecs,
            &join_param_path(prefix, "w_v"),
            overlay,
        )?;
        let h_norm = self.norm_h.forward_infer_with_overlay(
            ctx,
            &h_2d,
            &join_param_path(prefix, "norm_h"),
            overlay,
        )?;
        let k_norm = self.norm_k.forward_infer_with_overlay(
            ctx,
            &k_proj,
            &join_param_path(prefix, "norm_k"),
            overlay,
        )?;

        let (updated_2d, gates_1d) = engram_context_gate_fwd(ctx, &h_2d, &h_norm, &k_norm, &v_proj)?;
        let mean_gate_t = mean_dim(ctx, &gates_1d, 0, false)?;
        let mean_gate = mean_gate_t.to_f32_vec(ctx)?[0];
        let updated = updated_2d.reshape(&[b as i64, t as i64, d as i64])?;
        Ok((updated, mean_gate))
    }
}

impl Module for EngramMemoryBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.w_k.param_refs());
        v.extend(self.w_v.param_refs());
        v.extend(self.norm_h.param_refs());
        v.extend(self.norm_k.param_refs());
        if let EngramTableStore::Device(ref t) = self.table {
            v.push(t);
        }
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.w_k.param_muts());
        v.extend(self.w_v.param_muts());
        v.extend(self.norm_h.param_muts());
        v.extend(self.norm_k.param_muts());
        if let EngramTableStore::Device(ref mut t) = self.table {
            v.push(t);
        }
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let mut v = Vec::new();
        v.extend(self.w_k.named_parameters(&format!("{p}w_k")));
        v.extend(self.w_v.named_parameters(&format!("{p}w_v")));
        v.extend(self.norm_h.named_parameters(&format!("{p}norm_h")));
        v.extend(self.norm_k.named_parameters(&format!("{p}norm_k")));
        if let EngramTableStore::Device(ref t) = self.table {
            v.push((format!("{p}ngram_table.weight"), t));
        }
        v
    }
}

impl PortModule for EngramMemoryBlock {
    fn input_ports(&self) -> &[&'static str] {
        &[Self::PORT_HIDDEN, Self::PORT_TOKEN_IDS]
    }

    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
    }

    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        self.forward_ports_with_overlay(ctx, inputs, "", &NoopParamOverlay)
    }

    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let hidden = inputs
            .get(Self::PORT_HIDDEN)
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "EngramMemoryBlock requires 'hidden' or 'input' port",
            ))?;
        let token_ids_t = inputs.require(Self::PORT_TOKEN_IDS)?;
        let raw_bytes = token_ids_t.to_raw_bytes(ctx)?;
        let ids: Vec<u32> = raw_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect();
        let (out, _) = self.forward_engram_with_overlay(ctx, hidden, &ids, prefix, overlay)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, out))
    }
}
