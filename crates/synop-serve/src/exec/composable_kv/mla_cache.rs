//! Model-agnostic Paged Absorbed Latent KV Cache (`MlaLatentKvCache`) for Multi-Head Latent
//! Attention (MLA) architectures.
//!
//! Stores compressed per-token latent vectors `c_kv: [num_blocks, block_size, kv_lora_rank]`
//! (either F32 or TurboQuant-compressed when enabled) alongside exact FP32 decoupled RoPE keys
//! `k_pe: [num_blocks, block_size, qk_rope_head_dim]`.
//!
//! Execution paths:
//! - F32 with `kv_lora_rank + qk_rope_head_dim <= 512`: fused `synop_compute::absorbed_mla_paged_attention`
//!   directly over concatenated `[c_kv, k_pe]` pages (CPU + CUDA!).
//! - F32 with `kv_lora_rank + qk_rope_head_dim > 512`: exact dense per-sequence absorbed dot-product
//!   `q_absorbed @ c_kv^T + q_pe @ k_pe^T` via `matmul` + `softmax` + `probs @ c_kv`.
//! - TurboQuant latent compression: compresses `c_kv` into `TurboQuantPagedKvBuffers` (1 head,
//!   power-of-2 padded `kv_lora_rank <= 512`), reconstructs active slots on decode via
//!   `turboquant_dequantize_slots`, adds exact FP32 `q_pe @ k_pe^T`, and accumulates `o_latent`.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use synop_compute::{
    absorbed_mla_paged_attention, cat_dim, i32_tensor_from_slice, matmul,
    quest_block_sparse_scores, scalar_op, slice_dim, softmax, turboquant_dequantize_slots,
    turboquant_paged_kv_scatter, ComputeContext, DenseTensor, TurboQuantConfig,
    TurboQuantPagedKvBuffers,
};
use synop_dtype::ScalarDType;

use crate::core::sched::{ServeError, ServeResult};
use crate::exec::composable_kv::cache::{
    copy_tensor_block_d2d, copy_tensor_block_d2h, copy_tensor_block_h2d,
    select_sparse_blocks_for_seq, tensor_block_bytes, PagedBlockBounds,
};
use crate::exec::composable_kv::policy::BlockSparseConfig;
use crate::exec::composable_kv::spec::KvCompressionCodec;

#[derive(Clone, Debug)]
struct OffloadedMlaTqBlock {
    k_packed: Vec<u8>,
    v_packed: Vec<u8>,
    k_norms: Vec<u8>,
    v_norms: Vec<u8>,
    k_qjl_signs: Option<Vec<u8>>,
    k_qjl_gammas: Option<Vec<u8>>,
    k_pe: Option<Vec<u8>>,
}

impl OffloadedMlaTqBlock {
    fn host_bytes(&self) -> usize {
        self.k_packed.len()
            + self.v_packed.len()
            + self.k_norms.len()
            + self.v_norms.len()
            + self.k_qjl_signs.as_ref().map_or(0, Vec::len)
            + self.k_qjl_gammas.as_ref().map_or(0, Vec::len)
            + self.k_pe.as_ref().map_or(0, Vec::len)
    }
}

#[derive(Clone, Debug)]
enum OffloadedMlaLayer {
    FusedF32 {
        blocks: Vec<Vec<u8>>,
    },
    SplitF32 {
        c_kv_blocks: Vec<Vec<u8>>,
        k_pe_blocks: Option<Vec<Vec<u8>>>,
    },
    TurboQuantLatent {
        config: TurboQuantConfig,
        storage_r: usize,
        blocks: Vec<OffloadedMlaTqBlock>,
    },
}

impl OffloadedMlaLayer {
    fn host_bytes(&self) -> usize {
        match self {
            Self::FusedF32 { blocks } => blocks.iter().map(Vec::len).sum(),
            Self::SplitF32 {
                c_kv_blocks,
                k_pe_blocks,
            } => {
                c_kv_blocks.iter().map(Vec::len).sum::<usize>()
                    + k_pe_blocks
                        .as_ref()
                        .map_or(0, |bs| bs.iter().map(Vec::len).sum())
            }
            Self::TurboQuantLatent { blocks, .. } => {
                blocks.iter().map(OffloadedMlaTqBlock::host_bytes).sum()
            }
        }
    }
}

/// Per-block serialized `(k_min_bytes, k_max_bytes)` pairs for one offloaded MLA layer.
type OffloadedLayerBlockBounds = Vec<(Vec<u8>, Vec<u8>)>;

/// Host-RAM snapshot of a preempted [`MlaLatentKvCache`] sequence across all layers and pages.
#[derive(Clone, Debug)]
pub struct OffloadedMlaSequence {
    num_layers: usize,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    block_size: usize,
    codec: KvCompressionCodec,
    kv_len: usize,
    num_blocks: usize,
    layers: Vec<OffloadedMlaLayer>,
    layer_block_bounds: Vec<Option<OffloadedLayerBlockBounds>>,
}

impl OffloadedMlaSequence {
    /// Total raw latent KV payload bytes held in host RAM.
    pub fn host_bytes(&self) -> usize {
        let base: usize = self.layers.iter().map(OffloadedMlaLayer::host_bytes).sum();
        let bounds: usize = self
            .layer_block_bounds
            .iter()
            .flatten()
            .flat_map(|v| v.iter())
            .map(|(mn, mx)| mn.len() + mx.len())
            .sum();
        base + bounds
    }

    /// Number of cached tokens stored in this offloaded MLA sequence.
    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    /// Number of physical pages per layer required to restore this sequence.
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }
}

/// Live memory and compression telemetry for [`MlaLatentKvCache`].
#[derive(Clone, Debug)]
pub struct MlaLatentKvStats {
    pub num_layers: usize,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub codec: &'static str,
    pub active_sequences: usize,
    pub total_cached_tokens: usize,
    pub pool_allocated_bytes: usize,
    pub active_used_bytes: usize,
    pub used_blocks: usize,
    pub free_blocks: usize,
    pub sparse_decode_calls: u64,
    pub sparse_candidate_blocks: u64,
    pub sparse_attended_blocks: u64,
}

struct SplitF32LatentPool {
    c_kv: DenseTensor,
    k_pe: Option<DenseTensor>,
}

struct TurboQuantLatentPool {
    tq: TurboQuantPagedKvBuffers,
    k_pe: Option<DenseTensor>,
    storage_r: usize,
}

enum LatentLayerPool {
    /// Concatenated `[num_blocks, block_size, kv_lora_rank + qk_rope_head_dim]` (F32)
    FusedF32 { buf: Box<DenseTensor> },
    /// Separate `c_kv` (`[B_phys, blk, r]`) + `k_pe` (`[B_phys, blk, d_pe]`) when `r + d_pe > 512`
    SplitF32(Box<SplitF32LatentPool>),
    /// TurboQuant-compressed `c_kv` (`H_kv = 1`, `storage_r = r.next_power_of_two()`) + FP32 `k_pe`
    TurboQuantLatent(Box<TurboQuantLatentPool>),
}

impl LatentLayerPool {
    fn total_bytes(&self) -> usize {
        match self {
            Self::FusedF32 { buf } => buf.numel() * 4,
            Self::SplitF32(pool) => {
                let SplitF32LatentPool { c_kv, k_pe } = pool.as_ref();
                (c_kv.numel() + k_pe.as_ref().map_or(0, |t| t.numel())) * 4
            }
            Self::TurboQuantLatent(pool) => {
                let TurboQuantLatentPool { tq, k_pe, .. } = pool.as_ref();
                // Only K buffers store c_kv latents (V slot mirrors K in shared API).
                tq.total_bytes() + k_pe.as_ref().map_or(0, |t| t.numel() * 4)
            }
        }
    }

    fn copy_block(&self, ctx: &ComputeContext, src_block: i32, dst_block: i32) -> ServeResult<()> {
        match self {
            Self::FusedF32 { buf } => copy_tensor_block_d2d(ctx, buf, src_block, dst_block),
            Self::SplitF32(pool) => {
                let SplitF32LatentPool { c_kv, k_pe } = pool.as_ref();
                copy_tensor_block_d2d(ctx, c_kv, src_block, dst_block)?;
                if let Some(pe) = k_pe {
                    copy_tensor_block_d2d(ctx, pe, src_block, dst_block)?;
                }
                Ok(())
            }
            Self::TurboQuantLatent(pool) => {
                let TurboQuantLatentPool { tq, k_pe, .. } = pool.as_ref();
                copy_tensor_block_d2d(ctx, &tq.k_packed, src_block, dst_block)?;
                copy_tensor_block_d2d(ctx, &tq.v_packed, src_block, dst_block)?;
                copy_tensor_block_d2d(ctx, &tq.k_norms, src_block, dst_block)?;
                copy_tensor_block_d2d(ctx, &tq.v_norms, src_block, dst_block)?;
                if let Some(s) = &tq.k_qjl_signs {
                    copy_tensor_block_d2d(ctx, s, src_block, dst_block)?;
                }
                if let Some(g) = &tq.k_qjl_gammas {
                    copy_tensor_block_d2d(ctx, g, src_block, dst_block)?;
                }
                if let Some(pe) = k_pe {
                    copy_tensor_block_d2d(ctx, pe, src_block, dst_block)?;
                }
                Ok(())
            }
        }
    }

    fn offload_blocks(
        &self,
        ctx: &ComputeContext,
        block_table: &[i32],
    ) -> ServeResult<OffloadedMlaLayer> {
        match self {
            Self::FusedF32 { buf } => {
                let blk_bytes = tensor_block_bytes(buf)?;
                let mut blocks = Vec::with_capacity(block_table.len());
                for &bid in block_table {
                    if bid < 0 {
                        return Err(ServeError::InvalidPageRange(
                            "negative physical block index in MLA FusedF32 D2H offload",
                        ));
                    }
                    blocks.push(copy_tensor_block_d2h(ctx, buf, bid as usize, blk_bytes)?);
                }
                Ok(OffloadedMlaLayer::FusedF32 { blocks })
            }
            Self::SplitF32(pool) => {
                let SplitF32LatentPool { c_kv, k_pe } = pool.as_ref();
                let c_blk = tensor_block_bytes(c_kv)?;
                let pe_blk = k_pe.as_ref().map(tensor_block_bytes).transpose()?;
                let mut c_kv_blocks = Vec::with_capacity(block_table.len());
                let mut k_pe_blocks = if k_pe.is_some() {
                    Some(Vec::with_capacity(block_table.len()))
                } else {
                    None
                };
                for &bid in block_table {
                    if bid < 0 {
                        return Err(ServeError::InvalidPageRange(
                            "negative physical block index in MLA SplitF32 D2H offload",
                        ));
                    }
                    let b = bid as usize;
                    c_kv_blocks.push(copy_tensor_block_d2h(ctx, c_kv, b, c_blk)?);
                    if let (Some(pe), Some(sz), Some(dst)) =
                        (k_pe.as_ref(), pe_blk, k_pe_blocks.as_mut())
                    {
                        dst.push(copy_tensor_block_d2h(ctx, pe, b, sz)?);
                    }
                }
                Ok(OffloadedMlaLayer::SplitF32 {
                    c_kv_blocks,
                    k_pe_blocks,
                })
            }
            Self::TurboQuantLatent(pool) => {
                let TurboQuantLatentPool {
                    tq,
                    k_pe,
                    storage_r,
                } = pool.as_ref();
                let kp_blk = tensor_block_bytes(&tq.k_packed)?;
                let vp_blk = tensor_block_bytes(&tq.v_packed)?;
                let kn_blk = tensor_block_bytes(&tq.k_norms)?;
                let vn_blk = tensor_block_bytes(&tq.v_norms)?;
                let qs_blk = tq.k_qjl_signs.as_ref().map(tensor_block_bytes).transpose()?;
                let qg_blk = tq
                    .k_qjl_gammas
                    .as_ref()
                    .map(tensor_block_bytes)
                    .transpose()?;
                let pe_blk = k_pe.as_ref().map(tensor_block_bytes).transpose()?;
                let mut blocks = Vec::with_capacity(block_table.len());
                for &bid in block_table {
                    if bid < 0 {
                        return Err(ServeError::InvalidPageRange(
                            "negative physical block index in MLA TurboQuant D2H offload",
                        ));
                    }
                    let b = bid as usize;
                    let k_packed = copy_tensor_block_d2h(ctx, &tq.k_packed, b, kp_blk)?;
                    let v_packed = copy_tensor_block_d2h(ctx, &tq.v_packed, b, vp_blk)?;
                    let k_norms = copy_tensor_block_d2h(ctx, &tq.k_norms, b, kn_blk)?;
                    let v_norms = copy_tensor_block_d2h(ctx, &tq.v_norms, b, vn_blk)?;
                    let k_qjl_signs = match (tq.k_qjl_signs.as_ref(), qs_blk) {
                        (Some(s), Some(sz)) => Some(copy_tensor_block_d2h(ctx, s, b, sz)?),
                        _ => None,
                    };
                    let k_qjl_gammas = match (tq.k_qjl_gammas.as_ref(), qg_blk) {
                        (Some(g), Some(sz)) => Some(copy_tensor_block_d2h(ctx, g, b, sz)?),
                        _ => None,
                    };
                    let k_pe_b = match (k_pe.as_ref(), pe_blk) {
                        (Some(pe), Some(sz)) => Some(copy_tensor_block_d2h(ctx, pe, b, sz)?),
                        _ => None,
                    };
                    blocks.push(OffloadedMlaTqBlock {
                        k_packed,
                        v_packed,
                        k_norms,
                        v_norms,
                        k_qjl_signs,
                        k_qjl_gammas,
                        k_pe: k_pe_b,
                    });
                }
                Ok(OffloadedMlaLayer::TurboQuantLatent {
                    config: tq.config,
                    storage_r: *storage_r,
                    blocks,
                })
            }
        }
    }

    fn validate_offloaded_layer(
        &self,
        offloaded: &OffloadedMlaLayer,
        expected_blocks: usize,
    ) -> ServeResult<()> {
        match (self, offloaded) {
            (Self::FusedF32 { buf }, OffloadedMlaLayer::FusedF32 { blocks }) => {
                if blocks.len() != expected_blocks {
                    return Err(ServeError::InvalidConfig {
                        reason: "offloaded MLA FusedF32 block count mismatch on restore",
                    });
                }
                let blk_bytes = tensor_block_bytes(buf)?;
                if blocks.iter().any(|b| b.len() != blk_bytes) {
                    return Err(ServeError::InvalidConfig {
                        reason: "offloaded MLA FusedF32 block byte size mismatch on restore",
                    });
                }
                Ok(())
            }
            (
                Self::SplitF32(pool),
                OffloadedMlaLayer::SplitF32 {
                    c_kv_blocks,
                    k_pe_blocks,
                },
            ) => {
                let SplitF32LatentPool { c_kv, k_pe } = pool.as_ref();
                if c_kv_blocks.len() != expected_blocks {
                    return Err(ServeError::InvalidConfig {
                        reason: "offloaded MLA SplitF32 block count mismatch on restore",
                    });
                }
                let c_blk = tensor_block_bytes(c_kv)?;
                if c_kv_blocks.iter().any(|b| b.len() != c_blk) {
                    return Err(ServeError::InvalidConfig {
                        reason: "offloaded MLA SplitF32 c_kv block size mismatch on restore",
                    });
                }
                match (k_pe.as_ref(), k_pe_blocks.as_ref()) {
                    (Some(pe), Some(pe_bs)) => {
                        let pe_blk = tensor_block_bytes(pe)?;
                        if pe_bs.len() != expected_blocks || pe_bs.iter().any(|b| b.len() != pe_blk)
                        {
                            return Err(ServeError::InvalidConfig {
                                reason: "offloaded MLA SplitF32 k_pe block size mismatch on restore",
                            });
                        }
                    }
                    (None, None) => {}
                    _ => {
                        return Err(ServeError::InvalidConfig {
                            reason: "offloaded MLA SplitF32 k_pe presence mismatch on restore",
                        });
                    }
                }
                Ok(())
            }
            (
                Self::TurboQuantLatent(pool),
                OffloadedMlaLayer::TurboQuantLatent {
                    config,
                    storage_r: off_sr,
                    blocks,
                },
            ) => {
                let TurboQuantLatentPool {
                    tq,
                    k_pe,
                    storage_r,
                } = pool.as_ref();
                if *config != tq.config || *off_sr != *storage_r || blocks.len() != expected_blocks {
                    return Err(ServeError::InvalidConfig {
                        reason: "offloaded MLA TurboQuant config or block count mismatch on restore",
                    });
                }
                let kp_blk = tensor_block_bytes(&tq.k_packed)?;
                let vp_blk = tensor_block_bytes(&tq.v_packed)?;
                let kn_blk = tensor_block_bytes(&tq.k_norms)?;
                let vn_blk = tensor_block_bytes(&tq.v_norms)?;
                let qs_blk = tq.k_qjl_signs.as_ref().map(tensor_block_bytes).transpose()?;
                let qg_blk = tq
                    .k_qjl_gammas
                    .as_ref()
                    .map(tensor_block_bytes)
                    .transpose()?;
                let pe_blk = k_pe.as_ref().map(tensor_block_bytes).transpose()?;
                for blk in blocks {
                    if blk.k_packed.len() != kp_blk
                        || blk.v_packed.len() != vp_blk
                        || blk.k_norms.len() != kn_blk
                        || blk.v_norms.len() != vn_blk
                        || blk.k_qjl_signs.as_ref().map(Vec::len) != qs_blk
                        || blk.k_qjl_gammas.as_ref().map(Vec::len) != qg_blk
                        || blk.k_pe.as_ref().map(Vec::len) != pe_blk
                    {
                        return Err(ServeError::InvalidConfig {
                            reason: "offloaded MLA TurboQuant block byte size mismatch on restore",
                        });
                    }
                }
                Ok(())
            }
            _ => Err(ServeError::InvalidConfig {
                reason: "offloaded MLA layer storage variant mismatch on restore",
            }),
        }
    }

    fn upload_offloaded_blocks(
        &mut self,
        ctx: &ComputeContext,
        dst_blocks: &[i32],
        offloaded: &OffloadedMlaLayer,
    ) -> ServeResult<()> {
        match (self, offloaded) {
            (Self::FusedF32 { buf }, OffloadedMlaLayer::FusedF32 { blocks }) => {
                let blk_bytes = tensor_block_bytes(buf)?;
                for (&dst_bid, src) in dst_blocks.iter().zip(blocks.iter()) {
                    if dst_bid < 0 {
                        return Err(ServeError::InvalidPageRange(
                            "negative physical block index in MLA FusedF32 H2D restore",
                        ));
                    }
                    copy_tensor_block_h2d(ctx, buf, dst_bid as usize, blk_bytes, src)?;
                }
                Ok(())
            }
            (
                Self::SplitF32(pool),
                OffloadedMlaLayer::SplitF32 {
                    c_kv_blocks,
                    k_pe_blocks,
                },
            ) => {
                let SplitF32LatentPool { c_kv, k_pe } = pool.as_mut();
                let c_blk = tensor_block_bytes(c_kv)?;
                let pe_blk = k_pe.as_ref().map(tensor_block_bytes).transpose()?;
                for (idx, &dst_bid) in dst_blocks.iter().enumerate() {
                    if dst_bid < 0 {
                        return Err(ServeError::InvalidPageRange(
                            "negative physical block index in MLA SplitF32 H2D restore",
                        ));
                    }
                    let b = dst_bid as usize;
                    copy_tensor_block_h2d(ctx, c_kv, b, c_blk, &c_kv_blocks[idx])?;
                    if let (Some(pe), Some(sz), Some(pe_bs)) =
                        (k_pe.as_mut(), pe_blk, k_pe_blocks.as_ref())
                    {
                        copy_tensor_block_h2d(ctx, pe, b, sz, &pe_bs[idx])?;
                    }
                }
                Ok(())
            }
            (
                Self::TurboQuantLatent(pool),
                OffloadedMlaLayer::TurboQuantLatent { blocks, .. },
            ) => {
                let TurboQuantLatentPool { tq, k_pe, .. } = pool.as_mut();
                let kp_blk = tensor_block_bytes(&tq.k_packed)?;
                let vp_blk = tensor_block_bytes(&tq.v_packed)?;
                let kn_blk = tensor_block_bytes(&tq.k_norms)?;
                let vn_blk = tensor_block_bytes(&tq.v_norms)?;
                let qs_blk = tq.k_qjl_signs.as_ref().map(tensor_block_bytes).transpose()?;
                let qg_blk = tq
                    .k_qjl_gammas
                    .as_ref()
                    .map(tensor_block_bytes)
                    .transpose()?;
                let pe_blk = k_pe.as_ref().map(tensor_block_bytes).transpose()?;
                for (&dst_bid, blk) in dst_blocks.iter().zip(blocks.iter()) {
                    if dst_bid < 0 {
                        return Err(ServeError::InvalidPageRange(
                            "negative physical block index in MLA TurboQuant H2D restore",
                        ));
                    }
                    let b = dst_bid as usize;
                    copy_tensor_block_h2d(ctx, &mut tq.k_packed, b, kp_blk, &blk.k_packed)?;
                    copy_tensor_block_h2d(ctx, &mut tq.v_packed, b, vp_blk, &blk.v_packed)?;
                    copy_tensor_block_h2d(ctx, &mut tq.k_norms, b, kn_blk, &blk.k_norms)?;
                    copy_tensor_block_h2d(ctx, &mut tq.v_norms, b, vn_blk, &blk.v_norms)?;
                    if let (Some(s), Some(sz), Some(src)) = (
                        tq.k_qjl_signs.as_mut(),
                        qs_blk,
                        blk.k_qjl_signs.as_deref(),
                    ) {
                        copy_tensor_block_h2d(ctx, s, b, sz, src)?;
                    }
                    if let (Some(g), Some(sz), Some(src)) = (
                        tq.k_qjl_gammas.as_mut(),
                        qg_blk,
                        blk.k_qjl_gammas.as_deref(),
                    ) {
                        copy_tensor_block_h2d(ctx, g, b, sz, src)?;
                    }
                    if let (Some(pe), Some(sz), Some(src)) =
                        (k_pe.as_mut(), pe_blk, blk.k_pe.as_deref())
                    {
                        copy_tensor_block_h2d(ctx, pe, b, sz, src)?;
                    }
                }
                Ok(())
            }
            _ => Err(ServeError::InvalidConfig {
                reason: "offloaded MLA layer storage variant mismatch during H2D upload",
            }),
        }
    }
}

struct MlaSeqMeta {
    block_table: Vec<i32>,
    kv_len: usize,
    pending_slots: Vec<i32>,
    pending_reset_blocks: Vec<Vec<i32>>,
}

/// Paged compressed latent KV-cache for Multi-Head Latent Attention (MLA).
pub struct MlaLatentKvCache {
    pub num_layers: usize,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub block_size: usize,
    pub total_blocks: usize,
    pub codec: KvCompressionCodec,
    pools: Vec<LatentLayerPool>,
    layer_block_bounds: Vec<Option<PagedBlockBounds>>,
    block_sparse: Option<BlockSparseConfig>,
    sparse_decode_calls: AtomicU64,
    sparse_candidate_blocks: AtomicU64,
    sparse_attended_blocks: AtomicU64,
    free_blocks: VecDeque<i32>,
    sequences: HashMap<u64, MlaSeqMeta>,
}

impl MlaLatentKvCache {
    pub fn new(
        ctx: &ComputeContext,
        num_layers: usize,
        kv_lora_rank: usize,
        qk_rope_head_dim: usize,
        block_size: usize,
        num_blocks: usize,
        codec: KvCompressionCodec,
    ) -> ServeResult<Self> {
        if kv_lora_rank == 0 || block_size == 0 || num_blocks == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "MlaLatentKvCache requires kv_lora_rank, block_size, num_blocks > 0",
            });
        }
        let mut pools = Vec::with_capacity(num_layers);
        let total_r = kv_lora_rank + qk_rope_head_dim;
        for li in 0..num_layers {
            let pool = if let Some(tq_cfg) = codec.turboquant_config(li) {
                if kv_lora_rank > 512 {
                    return Err(ServeError::InvalidConfig {
                        reason: "TurboQuant MlaLatentKvCache requires kv_lora_rank <= 512",
                    });
                }
                let storage_r = kv_lora_rank.next_power_of_two().clamp(16, 512);
                let tq = TurboQuantPagedKvBuffers::allocate(
                    ctx, num_blocks, block_size, 1, storage_r, tq_cfg,
                )?;
                let k_pe = if qk_rope_head_dim > 0 {
                    Some(DenseTensor::zeros(
                        ctx,
                        &[num_blocks as i64, block_size as i64, qk_rope_head_dim as i64],
                        ScalarDType::F32,
                    )?)
                } else {
                    None
                };
                LatentLayerPool::TurboQuantLatent(Box::new(TurboQuantLatentPool {
                    tq,
                    k_pe,
                    storage_r,
                }))
            } else if total_r <= 512 {
                let buf = DenseTensor::zeros(
                    ctx,
                    &[num_blocks as i64, block_size as i64, total_r as i64],
                    ScalarDType::F32,
                )?;
                LatentLayerPool::FusedF32 { buf: Box::new(buf) }
            } else {
                let c_kv = DenseTensor::zeros(
                    ctx,
                    &[num_blocks as i64, block_size as i64, kv_lora_rank as i64],
                    ScalarDType::F32,
                )?;
                let k_pe = if qk_rope_head_dim > 0 {
                    Some(DenseTensor::zeros(
                        ctx,
                        &[num_blocks as i64, block_size as i64, qk_rope_head_dim as i64],
                        ScalarDType::F32,
                    )?)
                } else {
                    None
                };
                LatentLayerPool::SplitF32(Box::new(SplitF32LatentPool { c_kv, k_pe }))
            };
            pools.push(pool);
        }
        let free_blocks = (0..num_blocks as i32).collect();
        let layer_block_bounds = (0..num_layers).map(|_| None).collect();
        Ok(Self {
            num_layers,
            kv_lora_rank,
            qk_rope_head_dim,
            block_size,
            total_blocks: num_blocks,
            codec,
            pools,
            layer_block_bounds,
            block_sparse: None,
            sparse_decode_calls: AtomicU64::new(0),
            sparse_candidate_blocks: AtomicU64::new(0),
            sparse_attended_blocks: AtomicU64::new(0),
            free_blocks,
            sequences: HashMap::new(),
        })
    }

    /// Configures and validates query-aware Dynamic Block-Sparse PagedAttention (Quest/NSA/DSA)
    /// over MLA absorbed `[c_kv, k_pe]` latent pages (`[num_blocks, 1, kv_lora_rank + qk_rope_head_dim]`).
    pub fn set_block_sparse(
        &mut self,
        ctx: &ComputeContext,
        cfg: Option<BlockSparseConfig>,
    ) -> ServeResult<()> {
        if let Some(c) = cfg {
            c.validate()?;
        }
        if cfg.is_some() {
            let total_d = self.kv_lora_rank + self.qk_rope_head_dim;
            for slot in &mut self.layer_block_bounds {
                if slot.is_none() {
                    *slot = Some(PagedBlockBounds::allocate_sentinel(
                        ctx,
                        self.total_blocks,
                        1,
                        total_d,
                    )?);
                }
            }
        }
        self.block_sparse = cfg;
        Ok(())
    }

    /// Returns the active [`BlockSparseConfig`] if Dynamic Block-Sparse attention is enabled.
    pub fn block_sparse_config(&self) -> Option<BlockSparseConfig> {
        self.block_sparse
    }

    pub fn init_sequence(&mut self, seq_id: u64) {
        if self.sequences.contains_key(&seq_id) {
            self.free_sequence(seq_id);
        }
        self.sequences.insert(
            seq_id,
            MlaSeqMeta {
                block_table: Vec::new(),
                kv_len: 0,
                pending_slots: Vec::new(),
                pending_reset_blocks: vec![Vec::new(); self.num_layers],
            },
        );
    }

    pub fn free_sequence(&mut self, seq_id: u64) {
        if let Some(seq) = self.sequences.remove(&seq_id) {
            for bid in seq.block_table {
                self.free_blocks.push_back(bid);
            }
        }
    }

    /// Forks `src_seq_id`'s paged latent KV state into `dst_seq_id` (freeing any previous
    /// `dst_seq_id` first) via on-device D2D page copies so both sequences can diverge cleanly.
    pub fn fork_sequence(
        &mut self,
        ctx: &ComputeContext,
        src_seq_id: u64,
        dst_seq_id: u64,
    ) -> ServeResult<()> {
        let Some(src_meta) = self.sequences.get(&src_seq_id) else {
            return Err(ServeError::InvalidConfig {
                reason: "unknown src_seq_id in MlaLatentKvCache::fork_sequence",
            });
        };
        if src_seq_id == dst_seq_id {
            return Ok(());
        }
        let src_block_table = src_meta.block_table.clone();
        let src_kv_len = src_meta.kv_len;

        self.free_sequence(dst_seq_id);

        let needed = src_block_table.len();
        let avail = self.free_blocks.len();
        if avail < needed {
            return Err(ServeError::KvPoolExhausted {
                requested: needed as u32,
                free: avail as u32,
            });
        }
        let mut dst_block_table = Vec::with_capacity(needed);
        for _ in 0..needed {
            dst_block_table.push(
                self.free_blocks
                    .pop_front()
                    .expect("checked free_blocks.len() >= needed"),
            );
        }

        for (li, pool) in self.pools.iter().enumerate() {
            for (&src_bid, &dst_bid) in src_block_table.iter().zip(dst_block_table.iter()) {
                if let Err(err) = pool.copy_block(ctx, src_bid, dst_bid) {
                    for bid in dst_block_table {
                        self.free_blocks.push_back(bid);
                    }
                    return Err(err);
                }
                if let Some(bounds) = self.layer_block_bounds[li].as_ref() {
                    if let Err(err) = bounds.copy_block(ctx, src_bid, dst_bid) {
                        for bid in dst_block_table {
                            self.free_blocks.push_back(bid);
                        }
                        return Err(err);
                    }
                }
            }
        }

        self.sequences.insert(
            dst_seq_id,
            MlaSeqMeta {
                block_table: dst_block_table,
                kv_len: src_kv_len,
                pending_slots: Vec::new(),
                pending_reset_blocks: vec![Vec::new(); self.num_layers],
            },
        );
        Ok(())
    }

    /// Copies all active latent KV pages for `seq_id` across all layers into host RAM and
    /// immediately frees `seq_id`'s physical pages back to the pool.
    ///
    /// Transactional: if any D2H copy fails, `seq_id` remains intact on device.
    pub fn offload_sequence_to_host(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
    ) -> ServeResult<OffloadedMlaSequence> {
        let (block_table, kv_len) = {
            let seq = self.sequences.get(&seq_id).ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in MlaLatentKvCache::offload_sequence_to_host",
            })?;
            (seq.block_table.clone(), seq.kv_len)
        };
        let mut layers = Vec::with_capacity(self.num_layers);
        let mut layer_block_bounds = Vec::with_capacity(self.num_layers);
        for (li, pool) in self.pools.iter().enumerate() {
            layers.push(pool.offload_blocks(ctx, &block_table)?);
            let off_b = self.layer_block_bounds[li]
                .as_ref()
                .map(|b| b.offload_blocks(ctx, &block_table))
                .transpose()?;
            layer_block_bounds.push(off_b);
        }
        let num_blocks = block_table.len();
        self.free_sequence(seq_id);
        Ok(OffloadedMlaSequence {
            num_layers: self.num_layers,
            kv_lora_rank: self.kv_lora_rank,
            qk_rope_head_dim: self.qk_rope_head_dim,
            block_size: self.block_size,
            codec: self.codec,
            kv_len,
            num_blocks,
            layers,
            layer_block_bounds,
        })
    }

    /// Transactionally restores an [`OffloadedMlaSequence`] from host RAM into `seq_id`.
    ///
    /// Validates layout/codec compatibility first, frees any stale `seq_id`, pre-checks physical
    /// page capacity (returning [`ServeError::KvPoolExhausted`] with 0 leaked blocks if
    /// insufficient), allocates fresh pages, uploads exact raw bytes H2D, and restores metadata.
    pub fn restore_sequence_from_host(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
        offloaded: &OffloadedMlaSequence,
    ) -> ServeResult<()> {
        if offloaded.num_layers != self.num_layers
            || offloaded.kv_lora_rank != self.kv_lora_rank
            || offloaded.qk_rope_head_dim != self.qk_rope_head_dim
            || offloaded.block_size != self.block_size
            || offloaded.codec != self.codec
            || offloaded.layers.len() != self.num_layers
            || offloaded.layer_block_bounds.len() != self.num_layers
        {
            return Err(ServeError::InvalidConfig {
                reason: "offloaded MLA sequence configuration mismatch on restore",
            });
        }
        for (li, pool) in self.pools.iter().enumerate() {
            pool.validate_offloaded_layer(&offloaded.layers[li], offloaded.num_blocks)?;
            if let (Some(bounds), Some(off_b)) = (
                self.layer_block_bounds[li].as_ref(),
                offloaded.layer_block_bounds[li].as_deref(),
            ) {
                bounds.validate_offloaded(off_b, offloaded.num_blocks)?;
            }
        }

        self.free_sequence(seq_id);

        let needed = offloaded.num_blocks;
        let avail = self.free_blocks.len();
        if avail < needed {
            return Err(ServeError::KvPoolExhausted {
                requested: needed as u32,
                free: avail as u32,
            });
        }
        let mut dst_block_table = Vec::with_capacity(needed);
        for _ in 0..needed {
            dst_block_table.push(
                self.free_blocks
                    .pop_front()
                    .expect("checked free_blocks.len() >= needed"),
            );
        }
        for (li, pool) in self.pools.iter_mut().enumerate() {
            if let Err(err) =
                pool.upload_offloaded_blocks(ctx, &dst_block_table, &offloaded.layers[li])
            {
                for bid in dst_block_table {
                    self.free_blocks.push_back(bid);
                }
                return Err(err);
            }
            if let Some(bounds) = self.layer_block_bounds[li].as_mut() {
                let res = if let Some(off_b) = offloaded.layer_block_bounds[li].as_deref() {
                    bounds.upload_blocks(ctx, &dst_block_table, off_b)
                } else {
                    bounds.reset_blocks(ctx, &dst_block_table)
                };
                if let Err(err) = res {
                    for bid in dst_block_table {
                        self.free_blocks.push_back(bid);
                    }
                    return Err(err);
                }
            }
        }
        self.sequences.insert(
            seq_id,
            MlaSeqMeta {
                block_table: dst_block_table,
                kv_len: offloaded.kv_len,
                pending_slots: Vec::new(),
                pending_reset_blocks: vec![Vec::new(); self.num_layers],
            },
        );
        Ok(())
    }

    pub fn kv_seq_len(&self, seq_id: u64) -> usize {
        self.sequences.get(&seq_id).map_or(0, |s| s.kv_len)
    }

    pub fn begin_append(&mut self, seq_id: u64, num_new_tokens: usize) -> ServeResult<()> {
        let blk = self.block_size;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in MlaLatentKvCache::begin_append",
            })?;
        let start = seq.kv_len;
        let end = start + num_new_tokens;
        let needed = end.div_ceil(blk);
        let extra = needed.saturating_sub(seq.block_table.len());
        let avail = self.free_blocks.len();
        if avail < extra {
            return Err(ServeError::KvPoolExhausted {
                requested: extra as u32,
                free: avail as u32,
            });
        }
        let mut new_blocks = Vec::with_capacity(extra);
        for _ in 0..extra {
            let bid = self
                .free_blocks
                .pop_front()
                .expect("checked free_blocks.len() >= extra");
            seq.block_table.push(bid);
            new_blocks.push(bid);
        }
        if !new_blocks.is_empty() {
            for layer_resets in &mut seq.pending_reset_blocks {
                layer_resets.extend_from_slice(&new_blocks);
            }
        }
        let mut slots = Vec::with_capacity(num_new_tokens);
        for pos in start..end {
            let page_id = seq.block_table[pos / blk];
            slots.push(page_id * (blk as i32) + (pos % blk) as i32);
        }
        seq.pending_slots = slots;
        seq.kv_len = end;
        Ok(())
    }

    pub fn rewind_sequence(&mut self, seq_id: u64, new_len: usize) -> ServeResult<()> {
        let blk = self.block_size;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in MlaLatentKvCache::rewind_sequence",
            })?;
        if new_len > seq.kv_len {
            return Err(ServeError::InvalidConfig {
                reason: "rewind target > current kv_len",
            });
        }
        seq.kv_len = new_len;
        let keep_blocks = new_len.div_ceil(blk);
        while seq.block_table.len() > keep_blocks {
            if let Some(bid) = seq.block_table.pop() {
                for layer_resets in &mut seq.pending_reset_blocks {
                    layer_resets.retain(|&x| x != bid);
                }
                self.free_blocks.push_back(bid);
            }
        }
        Ok(())
    }

    /// Scatters `c_kv_new: [N, kv_lora_rank]` and optional `k_pe_new: [N, qk_rope_head_dim]`
    /// into the pending slots allocated for `seq_id` at `layer_idx`.
    pub fn scatter_layer(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_id: u64,
        c_kv_new: &DenseTensor,
        k_pe_new: Option<&DenseTensor>,
    ) -> ServeResult<()> {
        if layer_idx >= self.num_layers {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.num_layers as u16,
            });
        }
        let (slots, to_reset) = {
            let seq = self
                .sequences
                .get_mut(&seq_id)
                .ok_or(ServeError::InvalidConfig {
                    reason: "unknown seq_id in MlaLatentKvCache::scatter_layer",
                })?;
            (
                seq.pending_slots.clone(),
                std::mem::take(&mut seq.pending_reset_blocks[layer_idx]),
            )
        };
        if let Some(bounds) = self.layer_block_bounds[layer_idx].as_mut() {
            bounds.reset_blocks(ctx, &to_reset)?;
        }
        Self::scatter_with_slots(
            ctx,
            &mut self.pools[layer_idx],
            self.layer_block_bounds[layer_idx].as_mut(),
            &slots,
            self.block_size,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            c_kv_new,
            k_pe_new,
        )
    }

    /// Scatters 1 token per sequence across `seq_ids` at `layer_idx`.
    pub fn scatter_batch(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_ids: &[u64],
        c_kv_new: &DenseTensor,
        k_pe_new: Option<&DenseTensor>,
    ) -> ServeResult<()> {
        if layer_idx >= self.num_layers {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.num_layers as u16,
            });
        }
        let mut slots = Vec::with_capacity(seq_ids.len());
        let mut to_reset = Vec::new();
        for &sid in seq_ids {
            let seq = self
                .sequences
                .get_mut(&sid)
                .ok_or(ServeError::InvalidConfig {
                    reason: "unknown seq_id in MlaLatentKvCache::scatter_batch",
                })?;
            slots.push(seq.pending_slots[0]);
            to_reset.append(&mut seq.pending_reset_blocks[layer_idx]);
        }
        if let Some(bounds) = self.layer_block_bounds[layer_idx].as_mut() {
            bounds.reset_blocks(ctx, &to_reset)?;
        }
        Self::scatter_with_slots(
            ctx,
            &mut self.pools[layer_idx],
            self.layer_block_bounds[layer_idx].as_mut(),
            &slots,
            self.block_size,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            c_kv_new,
            k_pe_new,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_with_slots(
        ctx: &ComputeContext,
        pool: &mut LatentLayerPool,
        block_bounds: Option<&mut PagedBlockBounds>,
        slots: &[i32],
        block_size: usize,
        r: usize,
        d_pe: usize,
        c_kv_new: &DenseTensor,
        k_pe_new: Option<&DenseTensor>,
    ) -> ServeResult<()> {
        let n = slots.len();
        let slot_t = i32_tensor_from_slice(ctx, &[n as i64], slots)?;
        let c_f32 = if c_kv_new.dtype() == ScalarDType::F32 {
            c_kv_new.clone()
        } else {
            c_kv_new.cast(ctx, ScalarDType::F32)?
        };
        let pe_f32 = match (d_pe > 0, k_pe_new) {
            (true, Some(p)) => Some(if p.dtype() == ScalarDType::F32 {
                p.clone()
            } else {
                p.cast(ctx, ScalarDType::F32)?
            }),
            _ => None,
        };
        let mut packed_full: Option<DenseTensor> = None;
        match pool {
            LatentLayerPool::FusedF32 { buf } => {
                let packed = if d_pe > 0 {
                    if let Some(pe) = pe_f32.as_ref() {
                        cat_dim(ctx, &[&c_f32, pe], 1)?
                    } else {
                        let z = DenseTensor::zeros(ctx, &[n as i64, d_pe as i64], ScalarDType::F32)?;
                        cat_dim(ctx, &[&c_f32, &z], 1)?
                    }
                } else {
                    c_f32.clone()
                };
                let tot_r = r + d_pe;
                let pk_3d = packed.reshape(&[n as i64, 1, tot_r as i64])?;
                let mut cache_4d =
                    buf.reshape(&[buf.dims()[0] as i64, buf.dims()[1] as i64, 1, tot_r as i64])?;
                // Reuse Layer 1 `paged_kv_scatter` in F32 (writes k_cache=cache_4d, v_cache dummy copy).
                let mut dummy_v = DenseTensor::zeros(
                    ctx,
                    &[buf.dims()[0] as i64, buf.dims()[1] as i64, 1, tot_r as i64],
                    ScalarDType::F32,
                )?;
                synop_compute::paged_kv_scatter(
                    ctx,
                    &pk_3d,
                    &pk_3d,
                    &slot_t,
                    &mut cache_4d,
                    &mut dummy_v,
                    None,
                    None,
                    synop_compute::KvCacheStorageMode::F32,
                )?;
                packed_full = Some(pk_3d);
            }
            LatentLayerPool::SplitF32(pool) => {
                let SplitF32LatentPool { c_kv, k_pe } = pool.as_mut();
                let c_3d = c_f32.reshape(&[n as i64, 1, r as i64])?;
                let mut c4 =
                    c_kv.reshape(&[c_kv.dims()[0] as i64, c_kv.dims()[1] as i64, 1, r as i64])?;
                let mut dv = DenseTensor::zeros(
                    ctx,
                    &[c_kv.dims()[0] as i64, c_kv.dims()[1] as i64, 1, r as i64],
                    ScalarDType::F32,
                )?;
                synop_compute::paged_kv_scatter(
                    ctx,
                    &c_3d,
                    &c_3d,
                    &slot_t,
                    &mut c4,
                    &mut dv,
                    None,
                    None,
                    synop_compute::KvCacheStorageMode::F32,
                )?;
                if let (Some(pe_cache), Some(pe)) = (k_pe.as_mut(), pe_f32.as_ref()) {
                    let pe_3d = pe.reshape(&[n as i64, 1, d_pe as i64])?;
                    let mut p4 = pe_cache.reshape(&[
                        pe_cache.dims()[0] as i64,
                        pe_cache.dims()[1] as i64,
                        1,
                        d_pe as i64,
                    ])?;
                    let mut pv = DenseTensor::zeros(
                        ctx,
                        &[pe_cache.dims()[0] as i64, pe_cache.dims()[1] as i64, 1, d_pe as i64],
                        ScalarDType::F32,
                    )?;
                    synop_compute::paged_kv_scatter(
                        ctx,
                        &pe_3d,
                        &pe_3d,
                        &slot_t,
                        &mut p4,
                        &mut pv,
                        None,
                        None,
                        synop_compute::KvCacheStorageMode::F32,
                    )?;
                }
            }
            LatentLayerPool::TurboQuantLatent(pool) => {
                let TurboQuantLatentPool {
                    tq,
                    k_pe,
                    storage_r,
                } = pool.as_mut();
                let cfg: TurboQuantConfig = tq.config;
                let c_pad = if r == *storage_r {
                    c_f32.clone()
                } else {
                    let z = DenseTensor::zeros(ctx, &[n as i64, (*storage_r - r) as i64], ScalarDType::F32)?;
                    cat_dim(ctx, &[&c_f32, &z], 1)?
                };
                let c_3d = c_pad.reshape(&[n as i64, 1, *storage_r as i64])?;
                turboquant_paged_kv_scatter(
                    ctx,
                    &c_3d,
                    &c_3d,
                    &slot_t,
                    &mut tq.k_packed,
                    &mut tq.v_packed,
                    &mut tq.k_norms,
                    &mut tq.v_norms,
                    tq.k_qjl_signs.as_mut(),
                    tq.k_qjl_gammas.as_mut(),
                    &cfg,
                )?;
                if let (Some(pe_cache), Some(pe)) = (k_pe.as_mut(), pe_f32.as_ref()) {
                    let pe_3d = pe.reshape(&[n as i64, 1, d_pe as i64])?;
                    let mut p4 = pe_cache.reshape(&[
                        pe_cache.dims()[0] as i64,
                        pe_cache.dims()[1] as i64,
                        1,
                        d_pe as i64,
                    ])?;
                    let mut pv = DenseTensor::zeros(
                        ctx,
                        &[pe_cache.dims()[0] as i64, pe_cache.dims()[1] as i64, 1, d_pe as i64],
                        ScalarDType::F32,
                    )?;
                    synop_compute::paged_kv_scatter(
                        ctx,
                        &pe_3d,
                        &pe_3d,
                        &slot_t,
                        &mut p4,
                        &mut pv,
                        None,
                        None,
                        synop_compute::KvCacheStorageMode::F32,
                    )?;
                }
            }
        }
        if let Some(bounds) = block_bounds {
            let k_bounds_3d = if let Some(pk_3d) = packed_full {
                pk_3d
            } else {
                let packed = if d_pe > 0 {
                    if let Some(pe) = pe_f32.as_ref() {
                        cat_dim(ctx, &[&c_f32, pe], 1)?
                    } else {
                        let z = DenseTensor::zeros(ctx, &[n as i64, d_pe as i64], ScalarDType::F32)?;
                        cat_dim(ctx, &[&c_f32, &z], 1)?
                    }
                } else {
                    c_f32
                };
                packed.reshape(&[n as i64, 1, (r + d_pe) as i64])?
            };
            bounds.update(ctx, &k_bounds_3d, &slot_t, block_size)?;
        }
        Ok(())
    }

    /// Executes Absorbed MLA decode for `q_absorbed: [B, H_q, kv_lora_rank]` and optional
    /// `q_pe: [B, H_q, qk_rope_head_dim]`, returning `[B, H_q, kv_lora_rank]` (F32).
    pub fn attend_absorbed_decode(
        &self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_ids: &[u64],
        q_absorbed: &DenseTensor,
        q_pe: Option<&DenseTensor>,
        scale: f32,
    ) -> ServeResult<DenseTensor> {
        if layer_idx >= self.num_layers {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.num_layers as u16,
            });
        }
        let b = seq_ids.len();
        let h_q = q_absorbed.dims()[1];
        let r = self.kv_lora_rank;
        let d_pe = self.qk_rope_head_dim;

        let q_abs_f32: Cow<'_, DenseTensor> = if q_absorbed.dtype() == ScalarDType::F32 {
            Cow::Borrowed(q_absorbed)
        } else {
            Cow::Owned(q_absorbed.cast(ctx, ScalarDType::F32)?)
        };
        let q_pe_f32: Option<Cow<'_, DenseTensor>> = match (d_pe > 0, q_pe) {
            (true, Some(qp)) => Some(if qp.dtype() == ScalarDType::F32 {
                Cow::Borrowed(qp)
            } else {
                Cow::Owned(qp.cast(ctx, ScalarDType::F32)?)
            }),
            _ => None,
        };

        let mut q_full_cached: Option<DenseTensor> = None;
        let sparse_selection: Option<Vec<(Vec<i32>, usize)>> = if let (Some(bs_cfg), Some(bounds)) = (
            self.block_sparse,
            self.layer_block_bounds[layer_idx].as_ref(),
        ) {
            let eff_min = bs_cfg.effective_min_blocks();
            let mut any_sparse = false;
            let mut max_blocks = 1usize;
            for &sid in seq_ids {
                let seq = self.sequences.get(&sid).ok_or(ServeError::InvalidConfig {
                    reason: "unknown seq_id in MlaLatentKvCache::attend_absorbed_decode",
                })?;
                let n_blks = seq.block_table.len();
                max_blocks = max_blocks.max(n_blks);
                if n_blks >= eff_min {
                    any_sparse = true;
                }
            }
            if any_sparse {
                let q_full = if d_pe > 0 {
                    if let Some(qp) = q_pe_f32.as_ref() {
                        cat_dim(ctx, &[q_abs_f32.as_ref(), qp.as_ref()], 2)?
                    } else {
                        let z = DenseTensor::zeros(
                            ctx,
                            &[b as i64, h_q as i64, d_pe as i64],
                            ScalarDType::F32,
                        )?;
                        cat_dim(ctx, &[q_abs_f32.as_ref(), &z], 2)?
                    }
                } else {
                    q_abs_f32.as_ref().clone()
                };
                let mut bt = vec![0i32; b * max_blocks];
                let mut nblks = Vec::with_capacity(b);
                for (bi, &sid) in seq_ids.iter().enumerate() {
                    let seq = &self.sequences[&sid];
                    for (j, &bid) in seq.block_table.iter().enumerate() {
                        bt[bi * max_blocks + j] = bid;
                    }
                    nblks.push(seq.block_table.len() as i32);
                }
                let bt_t = i32_tensor_from_slice(ctx, &[b as i64, max_blocks as i64], &bt)?;
                let nblks_t = i32_tensor_from_slice(ctx, &[b as i64], &nblks)?;
                let scores = quest_block_sparse_scores(
                    ctx,
                    &q_full,
                    &bounds.k_block_min,
                    &bounds.k_block_max,
                    &bt_t,
                    &nblks_t,
                    scale,
                )?
                .to_f32_vec(ctx)?;
                q_full_cached = Some(q_full);

                let mut sel_per_seq = Vec::with_capacity(b);
                let mut cand_total = 0u64;
                let mut att_total = 0u64;
                for (bi, &sid) in seq_ids.iter().enumerate() {
                    let seq = &self.sequences[&sid];
                    cand_total += seq.block_table.len() as u64;
                    let (sel_bt, sel_cl) = select_sparse_blocks_for_seq(
                        &seq.block_table,
                        seq.kv_len,
                        self.block_size,
                        &scores,
                        bi,
                        1,
                        max_blocks,
                        bs_cfg,
                    );
                    att_total += sel_bt.len() as u64;
                    sel_per_seq.push((sel_bt, sel_cl));
                }
                self.sparse_decode_calls.fetch_add(1, Ordering::Relaxed);
                self.sparse_candidate_blocks
                    .fetch_add(cand_total, Ordering::Relaxed);
                self.sparse_attended_blocks
                    .fetch_add(att_total, Ordering::Relaxed);
                Some(sel_per_seq)
            } else {
                None
            }
        } else {
            None
        };

        let mut seq_views: Vec<(&[i32], usize)> = Vec::with_capacity(b);
        if let Some(sel) = sparse_selection.as_ref() {
            for (bt, cl) in sel {
                seq_views.push((bt.as_slice(), *cl));
            }
        } else {
            for &sid in seq_ids {
                let seq = self.sequences.get(&sid).ok_or(ServeError::InvalidConfig {
                    reason: "unknown seq_id in MlaLatentKvCache::attend_absorbed_decode",
                })?;
                seq_views.push((seq.block_table.as_slice(), seq.kv_len));
            }
        }

        match &self.pools[layer_idx] {
            LatentLayerPool::FusedF32 { buf } => {
                let q_in = if let Some(qf) = q_full_cached {
                    qf
                } else if d_pe > 0 {
                    if let Some(qp) = q_pe_f32.as_ref() {
                        cat_dim(ctx, &[q_abs_f32.as_ref(), qp.as_ref()], 2)?
                    } else {
                        let z = DenseTensor::zeros(
                            ctx,
                            &[b as i64, h_q as i64, d_pe as i64],
                            ScalarDType::F32,
                        )?;
                        cat_dim(ctx, &[q_abs_f32.as_ref(), &z], 2)?
                    }
                } else {
                    q_abs_f32.into_owned()
                };
                let mut max_blocks = 1usize;
                for (bt_slice, _) in &seq_views {
                    max_blocks = max_blocks.max(bt_slice.len());
                }
                let mut bt = vec![0i32; b * max_blocks];
                let mut cl = Vec::with_capacity(b);
                for (bi, (bt_slice, ctx_len)) in seq_views.iter().enumerate() {
                    for (j, &bid) in bt_slice.iter().enumerate() {
                        bt[bi * max_blocks + j] = bid;
                    }
                    cl.push(*ctx_len as i32);
                }
                let bt_t = i32_tensor_from_slice(ctx, &[b as i64, max_blocks as i64], &bt)?;
                let cl_t = i32_tensor_from_slice(ctx, &[b as i64], &cl)?;
                let (out_full, _) = absorbed_mla_paged_attention(ctx, &q_in, buf, &bt_t, &cl_t, scale)?;
                if d_pe == 0 {
                    Ok(out_full)
                } else {
                    Ok(slice_dim(ctx, &out_full, 2, 0, r)?)
                }
            }
            LatentLayerPool::SplitF32(pool) => {
                let SplitF32LatentPool { c_kv, k_pe } = pool.as_ref();
                let mut outs = Vec::with_capacity(b);
                for (bi, &(bt_slice, ctx_len)) in seq_views.iter().enumerate() {
                    let c_seq = gather_paged_rows(ctx, c_kv, bt_slice, self.block_size, ctx_len)?;
                    let qa = slice_dim(ctx, q_abs_f32.as_ref(), 0, bi, bi + 1)?
                        .reshape(&[h_q as i64, r as i64])?;
                    let mut scores = matmul(ctx, &qa, &c_seq, true)?; // [H_q, ctx_len]
                    if let (Some(pe_cache), Some(qp_all)) = (k_pe.as_ref(), q_pe_f32.as_ref()) {
                        let p_seq = gather_paged_rows(ctx, pe_cache, bt_slice, self.block_size, ctx_len)?;
                        let qp = slice_dim(ctx, qp_all.as_ref(), 0, bi, bi + 1)?
                            .reshape(&[h_q as i64, d_pe as i64])?;
                        let pe_sc = matmul(ctx, &qp, &p_seq, true)?;
                        scores = synop_compute::add(ctx, &scores, &pe_sc)?;
                    }
                    let scaled = scalar_op(ctx, &scores, 3, scale)?;
                    let probs = softmax(ctx, &scaled)?;
                    let oi = matmul(ctx, &probs, &c_seq, false)?; // [H_q, r]
                    outs.push(oi.reshape(&[1, h_q as i64, r as i64])?);
                }
                if b == 1 {
                    outs.pop().ok_or(ServeError::InvalidConfig {
                        reason: "empty MLA output batch",
                    })
                } else {
                    let refs: Vec<&DenseTensor> = outs.iter().collect();
                    Ok(cat_dim(ctx, &refs, 0)?)
                }
            }
            LatentLayerPool::TurboQuantLatent(pool) => {
                let TurboQuantLatentPool {
                    tq,
                    k_pe,
                    storage_r,
                } = pool.as_ref();
                let mut outs = Vec::with_capacity(b);
                for (bi, &(bt_slice, ctx_len)) in seq_views.iter().enumerate() {
                    let slots = seq_slots(bt_slice, self.block_size, ctx_len);
                    let slot_t = i32_tensor_from_slice(ctx, &[ctx_len as i64], &slots)?;
                    let (c_deq_3d, _) = turboquant_dequantize_slots(
                        ctx,
                        &slot_t,
                        &tq.k_packed,
                        &tq.v_packed,
                        &tq.k_norms,
                        &tq.v_norms,
                        *storage_r,
                        &tq.config,
                    )?;
                    let c_full = c_deq_3d.reshape(&[ctx_len as i64, *storage_r as i64])?;
                    let c_seq = if *storage_r > r {
                        slice_dim(ctx, &c_full, 1, 0, r)?
                    } else {
                        c_full
                    };
                    let qa = slice_dim(ctx, q_abs_f32.as_ref(), 0, bi, bi + 1)?
                        .reshape(&[h_q as i64, r as i64])?;
                    let mut scores = matmul(ctx, &qa, &c_seq, true)?;
                    if let (Some(pe_cache), Some(qp_all)) = (k_pe.as_ref(), q_pe_f32.as_ref()) {
                        let p_seq = gather_paged_rows(ctx, pe_cache, bt_slice, self.block_size, ctx_len)?;
                        let qp = slice_dim(ctx, qp_all.as_ref(), 0, bi, bi + 1)?
                            .reshape(&[h_q as i64, d_pe as i64])?;
                        let pe_sc = matmul(ctx, &qp, &p_seq, true)?;
                        scores = synop_compute::add(ctx, &scores, &pe_sc)?;
                    }
                    let scaled = scalar_op(ctx, &scores, 3, scale)?;
                    let probs = softmax(ctx, &scaled)?;
                    let oi = matmul(ctx, &probs, &c_seq, false)?;
                    outs.push(oi.reshape(&[1, h_q as i64, r as i64])?);
                }
                if b == 1 {
                    outs.pop().ok_or(ServeError::InvalidConfig {
                        reason: "empty MLA output batch",
                    })
                } else {
                    let refs: Vec<&DenseTensor> = outs.iter().collect();
                    Ok(cat_dim(ctx, &refs, 0)?)
                }
            }
        }
    }

    /// Incremental chunked prefill for multi-turn Absorbed MLA (`q_absorbed: [C, H_q, kv_lora_rank]`,
    /// optional `q_pe: [C, H_q, qk_rope_head_dim]`, `c_kv_new: [C, kv_lora_rank]`, optional
    /// `k_pe_new: [C, qk_rope_head_dim]`).
    ///
    /// Expects `begin_append(seq_id, C)` to have been called for the current turn. Scatters the
    /// `C` new latent/RoPE rows into the sequence's pending slots and executes exact causal
    /// absorbed attention for each new token `qi` over `[0 .. P + qi + 1)` without recomputing
    /// the `P` cached prefix tokens. Returns `[C, H_q, kv_lora_rank]` (F32).
    #[allow(clippy::too_many_arguments)]
    pub fn append_prefill_layer(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_id: u64,
        q_absorbed: &DenseTensor,
        q_pe: Option<&DenseTensor>,
        c_kv_new: &DenseTensor,
        k_pe_new: Option<&DenseTensor>,
        scale: f32,
    ) -> ServeResult<DenseTensor> {
        if layer_idx >= self.num_layers {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.num_layers as u16,
            });
        }
        if q_absorbed.rank() != 3 || q_absorbed.dims()[2] != self.kv_lora_rank {
            return Err(ServeError::InvalidConfig {
                reason: "MlaLatentKvCache::append_prefill_layer expects q_absorbed [C, H_q, kv_lora_rank]",
            });
        }
        let c_len = q_absorbed.dims()[0];
        let h_q = q_absorbed.dims()[1];
        if c_len == 0 || c_kv_new.dims()[0] != c_len {
            return Err(ServeError::InvalidConfig {
                reason: "MlaLatentKvCache::append_prefill_layer requires C > 0 matching c_kv_new",
            });
        }
        let r = self.kv_lora_rank;
        let d_pe = self.qk_rope_head_dim;
        let (slots, block_table, end_len, to_reset) = {
            let seq = self
                .sequences
                .get_mut(&seq_id)
                .ok_or(ServeError::InvalidConfig {
                    reason: "unknown seq_id in MlaLatentKvCache::append_prefill_layer",
                })?;
            if seq.pending_slots.len() != c_len || seq.kv_len < c_len {
                return Err(ServeError::InvalidConfig {
                    reason: "pending_slots length mismatch; call begin_append(seq_id, C) before append_prefill_layer",
                });
            }
            (
                seq.pending_slots.clone(),
                seq.block_table.clone(),
                seq.kv_len,
                std::mem::take(&mut seq.pending_reset_blocks[layer_idx]),
            )
        };
        let start_len = end_len - c_len;

        if let Some(bounds) = self.layer_block_bounds[layer_idx].as_mut() {
            bounds.reset_blocks(ctx, &to_reset)?;
        }

        Self::scatter_with_slots(
            ctx,
            &mut self.pools[layer_idx],
            self.layer_block_bounds[layer_idx].as_mut(),
            &slots,
            self.block_size,
            r,
            d_pe,
            c_kv_new,
            k_pe_new,
        )?;

        let q_abs_f32 = if q_absorbed.dtype() == ScalarDType::F32 {
            q_absorbed.clone()
        } else {
            q_absorbed.cast(ctx, ScalarDType::F32)?
        };
        let q_pe_f32 = match (d_pe > 0, q_pe) {
            (true, Some(qp)) => Some(if qp.dtype() == ScalarDType::F32 {
                qp.clone()
            } else {
                qp.cast(ctx, ScalarDType::F32)?
            }),
            _ => None,
        };

        match &self.pools[layer_idx] {
            LatentLayerPool::FusedF32 { buf } => {
                let q_in = if d_pe > 0 {
                    if let Some(qp) = q_pe_f32.as_ref() {
                        cat_dim(ctx, &[&q_abs_f32, qp], 2)?
                    } else {
                        let z = DenseTensor::zeros(
                            ctx,
                            &[c_len as i64, h_q as i64, d_pe as i64],
                            ScalarDType::F32,
                        )?;
                        cat_dim(ctx, &[&q_abs_f32, &z], 2)?
                    }
                } else {
                    q_abs_f32
                };
                let max_blocks = block_table.len().max(1);
                let mut bt = vec![0i32; c_len * max_blocks];
                let mut cl = Vec::with_capacity(c_len);
                for qi in 0..c_len {
                    for (j, &bid) in block_table.iter().enumerate() {
                        bt[qi * max_blocks + j] = bid;
                    }
                    cl.push((start_len + qi + 1) as i32);
                }
                let bt_t = i32_tensor_from_slice(ctx, &[c_len as i64, max_blocks as i64], &bt)?;
                let cl_t = i32_tensor_from_slice(ctx, &[c_len as i64], &cl)?;
                let (out_full, _) =
                    absorbed_mla_paged_attention(ctx, &q_in, buf, &bt_t, &cl_t, scale)?;
                if d_pe == 0 {
                    Ok(out_full)
                } else {
                    Ok(slice_dim(ctx, &out_full, 2, 0, r)?)
                }
            }
            LatentLayerPool::SplitF32(pool) => {
                let SplitF32LatentPool { c_kv, k_pe } = pool.as_ref();
                let c_all = gather_paged_rows(ctx, c_kv, &block_table, self.block_size, end_len)?;
                let p_all = match (k_pe.as_ref(), q_pe_f32.as_ref()) {
                    (Some(pe_cache), Some(_)) => Some(gather_paged_rows(
                        ctx,
                        pe_cache,
                        &block_table,
                        self.block_size,
                        end_len,
                    )?),
                    _ => None,
                };
                let mut outs = Vec::with_capacity(c_len);
                for qi in 0..c_len {
                    let ctx_len = start_len + qi + 1;
                    let c_sub = slice_dim(ctx, &c_all, 0, 0, ctx_len)?;
                    let qa = slice_dim(ctx, &q_abs_f32, 0, qi, qi + 1)?
                        .reshape(&[h_q as i64, r as i64])?;
                    let mut scores = matmul(ctx, &qa, &c_sub, true)?;
                    if let (Some(p_seq), Some(qp_all)) = (p_all.as_ref(), q_pe_f32.as_ref()) {
                        let p_sub = slice_dim(ctx, p_seq, 0, 0, ctx_len)?;
                        let qp = slice_dim(ctx, qp_all, 0, qi, qi + 1)?
                            .reshape(&[h_q as i64, d_pe as i64])?;
                        let pe_sc = matmul(ctx, &qp, &p_sub, true)?;
                        scores = synop_compute::add(ctx, &scores, &pe_sc)?;
                    }
                    let scaled = scalar_op(ctx, &scores, 3, scale)?;
                    let probs = softmax(ctx, &scaled)?;
                    let oi = matmul(ctx, &probs, &c_sub, false)?;
                    outs.push(oi.reshape(&[1, h_q as i64, r as i64])?);
                }
                if c_len == 1 {
                    outs.pop().ok_or(ServeError::InvalidConfig {
                        reason: "empty MLA output batch",
                    })
                } else {
                    let refs: Vec<&DenseTensor> = outs.iter().collect();
                    Ok(cat_dim(ctx, &refs, 0)?)
                }
            }
            LatentLayerPool::TurboQuantLatent(pool) => {
                let TurboQuantLatentPool {
                    tq,
                    k_pe,
                    storage_r,
                } = pool.as_ref();
                let all_slots = seq_slots(&block_table, self.block_size, end_len);
                let slot_t = i32_tensor_from_slice(ctx, &[end_len as i64], &all_slots)?;
                let (c_deq_3d, _) = turboquant_dequantize_slots(
                    ctx,
                    &slot_t,
                    &tq.k_packed,
                    &tq.v_packed,
                    &tq.k_norms,
                    &tq.v_norms,
                    *storage_r,
                    &tq.config,
                )?;
                let c_full = c_deq_3d.reshape(&[end_len as i64, *storage_r as i64])?;
                let c_all = if *storage_r > r {
                    slice_dim(ctx, &c_full, 1, 0, r)?
                } else {
                    c_full
                };
                let p_all = match (k_pe.as_ref(), q_pe_f32.as_ref()) {
                    (Some(pe_cache), Some(_)) => Some(gather_paged_rows(
                        ctx,
                        pe_cache,
                        &block_table,
                        self.block_size,
                        end_len,
                    )?),
                    _ => None,
                };
                let mut outs = Vec::with_capacity(c_len);
                for qi in 0..c_len {
                    let ctx_len = start_len + qi + 1;
                    let c_sub = slice_dim(ctx, &c_all, 0, 0, ctx_len)?;
                    let qa = slice_dim(ctx, &q_abs_f32, 0, qi, qi + 1)?
                        .reshape(&[h_q as i64, r as i64])?;
                    let mut scores = matmul(ctx, &qa, &c_sub, true)?;
                    if let (Some(p_seq), Some(qp_all)) = (p_all.as_ref(), q_pe_f32.as_ref()) {
                        let p_sub = slice_dim(ctx, p_seq, 0, 0, ctx_len)?;
                        let qp = slice_dim(ctx, qp_all, 0, qi, qi + 1)?
                            .reshape(&[h_q as i64, d_pe as i64])?;
                        let pe_sc = matmul(ctx, &qp, &p_sub, true)?;
                        scores = synop_compute::add(ctx, &scores, &pe_sc)?;
                    }
                    let scaled = scalar_op(ctx, &scores, 3, scale)?;
                    let probs = softmax(ctx, &scaled)?;
                    let oi = matmul(ctx, &probs, &c_sub, false)?;
                    outs.push(oi.reshape(&[1, h_q as i64, r as i64])?);
                }
                if c_len == 1 {
                    outs.pop().ok_or(ServeError::InvalidConfig {
                        reason: "empty MLA output batch",
                    })
                } else {
                    let refs: Vec<&DenseTensor> = outs.iter().collect();
                    Ok(cat_dim(ctx, &refs, 0)?)
                }
            }
        }
    }

    pub fn memory_stats(&self) -> MlaLatentKvStats {
        let total_cached_tokens: usize = self.sequences.values().map(|s| s.kv_len).sum();
        let pool_allocated_bytes: usize = self.pools.iter().map(|p| p.total_bytes()).sum::<usize>()
            + self
                .layer_block_bounds
                .iter()
                .flatten()
                .map(PagedBlockBounds::total_bytes)
                .sum::<usize>();
        let bytes_per_tok = if self.codec.is_turboquant() {
            let sr = self.kv_lora_rank.next_power_of_two().clamp(16, 512);
            self.num_layers * (self.codec.bytes_per_token_kv_head(sr) / 2 + self.qk_rope_head_dim * 4)
        } else {
            self.num_layers * (self.kv_lora_rank + self.qk_rope_head_dim) * 4
        };
        MlaLatentKvStats {
            num_layers: self.num_layers,
            kv_lora_rank: self.kv_lora_rank,
            qk_rope_head_dim: self.qk_rope_head_dim,
            codec: self.codec.as_str(),
            active_sequences: self.sequences.len(),
            total_cached_tokens,
            pool_allocated_bytes,
            active_used_bytes: total_cached_tokens * bytes_per_tok,
            used_blocks: self.total_blocks.saturating_sub(self.free_blocks.len()),
            free_blocks: self.free_blocks.len(),
            sparse_decode_calls: self.sparse_decode_calls.load(Ordering::Relaxed),
            sparse_candidate_blocks: self.sparse_candidate_blocks.load(Ordering::Relaxed),
            sparse_attended_blocks: self.sparse_attended_blocks.load(Ordering::Relaxed),
        }
    }
}

fn seq_slots(block_table: &[i32], block_size: usize, ctx_len: usize) -> Vec<i32> {
    let mut slots = Vec::with_capacity(ctx_len);
    for pos in 0..ctx_len {
        let page_id = block_table[pos / block_size];
        slots.push(page_id * (block_size as i32) + (pos % block_size) as i32);
    }
    slots
}

fn gather_paged_rows(
    ctx: &ComputeContext,
    cache_3d: &DenseTensor,
    block_table: &[i32],
    block_size: usize,
    ctx_len: usize,
) -> ServeResult<DenseTensor> {
    let dim = cache_3d.dims()[2];
    let total_slots = cache_3d.dims()[0] * cache_3d.dims()[1];
    let flat = cache_3d.reshape(&[total_slots as i64, dim as i64])?;
    let slots_u32: Vec<u32> = seq_slots(block_table, block_size, ctx_len)
        .into_iter()
        .map(|s| s as u32)
        .collect();
    let slot_t = DenseTensor::from_u32_slice(ctx, &[ctx_len as i64], &slots_u32)?;
    Ok(synop_compute::index_select(ctx, &flat, 0, &slot_t)?)
}
