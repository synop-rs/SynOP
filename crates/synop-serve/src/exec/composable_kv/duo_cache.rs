//! Zero-gather contiguous split KV runtime for DuoAttention head routing.
//!
//! Partitions each layer's KV heads contiguously into:
//! - `[0..retrieval_kv_heads)`: full-context (or SnapKV/FastKV-pruned) Retrieval sub-cache
//! - `[retrieval_kv_heads..num_kv_heads)`: bounded O(1) Streaming (sink + window) sub-cache
//!
//! Layers that are 100% retrieval or 100% streaming execute directly against their respective
//! sub-cache with zero slicing or concatenation. Mixed layers perform contiguous `slice_dim` /
//! `cat_dim` along the head axis (`dim = 1`), preserving exact GQA head grouping.

use std::collections::HashMap;

use synop_compute::{cat_dim, slice_dim, ComputeContext, DenseTensor};

use crate::core::sched::{ServeError, ServeResult};
use crate::exec::composable_kv::cache::{
    ComposableKvCache, ComposableKvStats, OffloadedKvPayload, OffloadedKvSequence,
};
use crate::exec::composable_kv::policy::{BlockSparseConfig, DuoHeadProfile, KvPruningPolicy};
use crate::exec::composable_kv::spec::{AttentionExecutionMode, LayerKvConfig, ServingComboSpec};

/// Internal contiguous split runtime backing [`ComposableKvCache::new_with_duo_profile`].
pub(crate) struct DuoSplitRuntime {
    profile: DuoHeadProfile,
    retrieval_spec: ServingComboSpec,
    layer_configs: Vec<LayerKvConfig>,
    layer_storage_dims: Vec<usize>,
    ret_cache: Option<ComposableKvCache>,
    str_cache: Option<ComposableKvCache>,
    ret_layer_map: Vec<Option<usize>>,
    str_layer_map: Vec<Option<usize>>,
    seq_seen_lens: HashMap<u64, usize>,
}

impl DuoSplitRuntime {
    pub(crate) fn new(
        ctx: &ComputeContext,
        retrieval_spec: ServingComboSpec,
        layer_configs: &[LayerKvConfig],
        profile: DuoHeadProfile,
    ) -> ServeResult<Self> {
        retrieval_spec.validate()?;
        profile.validate()?;
        if layer_configs.is_empty() {
            return Err(ServeError::InvalidConfig {
                reason: "DuoSplitRuntime requires at least one layer",
            });
        }
        if profile.layers.len() != layer_configs.len() {
            return Err(ServeError::InvalidConfig {
                reason: "DuoHeadProfile layer count must match layer_configs",
            });
        }

        let num_layers = layer_configs.len();
        let mut layer_storage_dims = Vec::with_capacity(num_layers);
        let mut ret_layer_configs = Vec::new();
        let mut str_layer_configs = Vec::new();
        let mut ret_layer_map = Vec::with_capacity(num_layers);
        let mut str_layer_map = Vec::with_capacity(num_layers);

        for (li, (lspec, &lcfg)) in profile.layers.iter().zip(layer_configs.iter()).enumerate() {
            if lspec.layer_idx != li {
                return Err(ServeError::InvalidConfig {
                    reason: "DuoHeadProfile layer_idx must match 0..num_layers order",
                });
            }
            if lspec.num_kv_heads != lcfg.num_kv_heads {
                return Err(ServeError::InvalidConfig {
                    reason: "DuoHeadProfile num_kv_heads must match LayerKvConfig",
                });
            }
            let max_d = lcfg.qk_head_dim.max(lcfg.v_head_dim);
            if max_d == 0 || max_d > 512 {
                return Err(ServeError::InvalidConfig {
                    reason: "LayerKvConfig head dims must be in 1..=512",
                });
            }
            let storage_d = if retrieval_spec.codec.is_turboquant() {
                max_d.next_power_of_two().clamp(16, 512)
            } else {
                max_d
            };
            layer_storage_dims.push(storage_d);

            let r_kv = lspec.retrieval_kv_heads;
            let s_kv = lspec.streaming_kv_heads();

            if r_kv > 0 {
                ret_layer_map.push(Some(ret_layer_configs.len()));
                let mut rc = lcfg;
                rc.num_kv_heads = r_kv;
                ret_layer_configs.push(rc);
            } else {
                ret_layer_map.push(None);
            }

            if s_kv > 0 {
                str_layer_map.push(Some(str_layer_configs.len()));
                let mut sc = lcfg;
                sc.num_kv_heads = s_kv;
                str_layer_configs.push(sc);
            } else {
                str_layer_map.push(None);
            }
        }

        let ret_cache = if ret_layer_configs.is_empty() {
            None
        } else {
            Some(ComposableKvCache::new_with_layer_configs(
                ctx,
                retrieval_spec,
                &ret_layer_configs,
            )?)
        };

        let str_cache = if str_layer_configs.is_empty() {
            None
        } else {
            let str_mode = if retrieval_spec.mode.is_paged() {
                let (block_size, num_blocks, num_splits) = match retrieval_spec.mode {
                    AttentionExecutionMode::PagedAttention {
                        block_size,
                        num_blocks,
                        num_splits,
                    }
                    | AttentionExecutionMode::PagedAttentionSink {
                        block_size,
                        num_blocks,
                        num_splits,
                        ..
                    }
                    | AttentionExecutionMode::CascadePrefixPaged {
                        block_size,
                        num_blocks,
                        num_splits,
                    } => (block_size, num_blocks, num_splits),
                    _ => unreachable!(),
                };
                let min_stream_blocks = profile.sink_tokens.div_ceil(block_size)
                    + profile.window_size.div_ceil(block_size)
                    + 4;
                let streaming_blocks = num_blocks.max(min_stream_blocks);
                AttentionExecutionMode::PagedAttentionSink {
                    block_size,
                    num_blocks: streaming_blocks,
                    num_splits,
                    num_sink_tokens: profile.sink_tokens,
                    window_size: profile.window_size,
                }
            } else {
                AttentionExecutionMode::AttentionSink {
                    num_sink_tokens: profile.sink_tokens,
                    window_size: profile.window_size,
                    fp32_sinks: true,
                }
            };
            let str_spec = ServingComboSpec::new(str_mode, retrieval_spec.codec)?;
            let mut sc =
                ComposableKvCache::new_with_layer_configs(ctx, str_spec, &str_layer_configs)?;
            if str_mode.is_paged() {
                sc.set_physical_evict(true);
            }
            Some(sc)
        };

        Ok(Self {
            profile,
            retrieval_spec,
            layer_configs: layer_configs.to_vec(),
            layer_storage_dims,
            ret_cache,
            str_cache,
            ret_layer_map,
            str_layer_map,
            seq_seen_lens: HashMap::new(),
        })
    }

    #[inline]
    pub(crate) fn profile(&self) -> &DuoHeadProfile {
        &self.profile
    }

    #[inline]
    pub(crate) fn layer_storage_dims(&self) -> &[usize] {
        &self.layer_storage_dims
    }

    pub(crate) fn set_pruning_policy(&mut self, policy: KvPruningPolicy) -> ServeResult<()> {
        policy.validate()?;
        // Apply pruning policy ONLY to retrieval heads so DuoAttention composes with SnapKV/FastKV
        // while streaming heads remain pure Sink + Window.
        if let Some(ret) = self.ret_cache.as_mut() {
            ret.set_pruning_policy(policy)?;
        }
        Ok(())
    }

    pub(crate) fn set_block_sparse(
        &mut self,
        ctx: &ComputeContext,
        cfg: Option<BlockSparseConfig>,
    ) -> ServeResult<()> {
        if let Some(c) = cfg {
            c.validate()?;
        }
        // Apply Dynamic Block-Sparse ONLY to retrieval heads so DuoAttention composes orthogonally
        // while streaming heads remain pure bounded Sink + Window.
        if let Some(ret) = self.ret_cache.as_mut() {
            ret.set_block_sparse(ctx, cfg)?;
        }
        Ok(())
    }

    pub(crate) fn set_physical_evict(&mut self, enabled: bool) {
        if let Some(ret) = self.ret_cache.as_mut() {
            ret.set_physical_evict(enabled);
        }
        if let Some(str_c) = self.str_cache.as_mut() {
            str_c.set_physical_evict(enabled);
        }
    }

    pub(crate) fn set_evict_rollback_margin_blocks(&mut self, margin_blocks: usize) {
        if let Some(ret) = self.ret_cache.as_mut() {
            ret.set_evict_rollback_margin_blocks(margin_blocks);
        }
        if let Some(str_c) = self.str_cache.as_mut() {
            str_c.set_evict_rollback_margin_blocks(margin_blocks);
        }
    }

    pub(crate) fn set_chunked_two_stage_threshold(&mut self, threshold: usize) {
        if let Some(ret) = self.ret_cache.as_mut() {
            ret.set_chunked_two_stage_threshold(threshold);
        }
        if let Some(str_c) = self.str_cache.as_mut() {
            str_c.set_chunked_two_stage_threshold(threshold);
        }
    }

    pub(crate) fn init_sequence(&mut self, seq_id: u64) {
        self.seq_seen_lens.insert(seq_id, 0);
        if let Some(ret) = self.ret_cache.as_mut() {
            ret.init_sequence(seq_id);
        }
        if let Some(str_c) = self.str_cache.as_mut() {
            str_c.init_sequence(seq_id);
        }
    }

    pub(crate) fn free_sequence(&mut self, seq_id: u64) {
        self.seq_seen_lens.remove(&seq_id);
        if let Some(ret) = self.ret_cache.as_mut() {
            ret.free_sequence(seq_id);
        }
        if let Some(str_c) = self.str_cache.as_mut() {
            str_c.free_sequence(seq_id);
        }
    }

    pub(crate) fn fork_sequence(
        &mut self,
        ctx: &ComputeContext,
        src_seq_id: u64,
        dst_seq_id: u64,
    ) -> ServeResult<()> {
        let Some(&src_seen) = self.seq_seen_lens.get(&src_seq_id) else {
            return Err(ServeError::InvalidConfig {
                reason: "unknown src_seq_id in fork_sequence",
            });
        };
        if src_seq_id == dst_seq_id {
            return Ok(());
        }
        self.free_sequence(dst_seq_id);
        if let Some(ret) = self.ret_cache.as_mut() {
            ret.fork_sequence(ctx, src_seq_id, dst_seq_id)?;
        }
        if let Some(str_c) = self.str_cache.as_mut() {
            if let Err(err) = str_c.fork_sequence(ctx, src_seq_id, dst_seq_id) {
                if let Some(ret) = self.ret_cache.as_mut() {
                    ret.free_sequence(dst_seq_id);
                }
                return Err(err);
            }
        }
        self.seq_seen_lens.insert(dst_seq_id, src_seen);
        Ok(())
    }

    pub(crate) fn capture_sequence_to_host(
        &self,
        ctx: &ComputeContext,
        seq_id: u64,
    ) -> ServeResult<OffloadedKvSequence> {
        let Some(&seen_len) = self.seq_seen_lens.get(&seq_id) else {
            return Err(ServeError::InvalidConfig {
                reason: "unknown seq_id in DuoSplitRuntime::offload_sequence_to_host",
            });
        };
        let cached_tokens = self.kv_seq_len(seq_id);
        let ret = match self.ret_cache.as_ref() {
            Some(c) => Some(Box::new(c.capture_sequence_to_host(ctx, seq_id)?)),
            None => None,
        };
        let str_c = match self.str_cache.as_ref() {
            Some(c) => Some(Box::new(c.capture_sequence_to_host(ctx, seq_id)?)),
            None => None,
        };
        Ok(OffloadedKvSequence {
            payload: OffloadedKvPayload::DuoSplit {
                seen_len,
                cached_tokens,
                ret,
                str_c,
            },
        })
    }

    pub(crate) fn validate_offloaded_sequence(
        &self,
        offloaded: &OffloadedKvSequence,
    ) -> ServeResult<()> {
        let OffloadedKvPayload::DuoSplit { ret, str_c, .. } = &offloaded.payload else {
            return Err(ServeError::InvalidConfig {
                reason: "expected DuoSplit OffloadedKvSequence for DuoSplitRuntime",
            });
        };
        match (self.ret_cache.as_ref(), ret.as_deref()) {
            (Some(c), Some(o)) => c.validate_offloaded_sequence(o)?,
            (None, None) => {}
            _ => {
                return Err(ServeError::InvalidConfig {
                    reason: "DuoSplit retrieval sub-cache presence mismatch on restore",
                });
            }
        }
        match (self.str_cache.as_ref(), str_c.as_deref()) {
            (Some(c), Some(o)) => c.validate_offloaded_sequence(o)?,
            (None, None) => {}
            _ => {
                return Err(ServeError::InvalidConfig {
                    reason: "DuoSplit streaming sub-cache presence mismatch on restore",
                });
            }
        }
        Ok(())
    }

    pub(crate) fn check_restore_capacity(
        &self,
        offloaded: &OffloadedKvSequence,
    ) -> ServeResult<()> {
        let OffloadedKvPayload::DuoSplit { ret, str_c, .. } = &offloaded.payload else {
            return Err(ServeError::InvalidConfig {
                reason: "expected DuoSplit OffloadedKvSequence for DuoSplitRuntime",
            });
        };
        if let (Some(c), Some(o)) = (self.ret_cache.as_ref(), ret.as_deref()) {
            c.check_restore_capacity(o)?;
        }
        if let (Some(c), Some(o)) = (self.str_cache.as_ref(), str_c.as_deref()) {
            c.check_restore_capacity(o)?;
        }
        Ok(())
    }

    pub(crate) fn restore_sequence_from_host(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
        offloaded: &OffloadedKvSequence,
    ) -> ServeResult<()> {
        self.validate_offloaded_sequence(offloaded)?;
        let OffloadedKvPayload::DuoSplit {
            seen_len,
            ret,
            str_c,
            ..
        } = &offloaded.payload
        else {
            unreachable!();
        };
        self.free_sequence(seq_id);
        self.check_restore_capacity(offloaded)?;

        if let (Some(c), Some(o)) = (self.ret_cache.as_mut(), ret.as_deref()) {
            c.restore_sequence_from_host(ctx, seq_id, o)?;
        }
        if let (Some(c), Some(o)) = (self.str_cache.as_mut(), str_c.as_deref()) {
            if let Err(err) = c.restore_sequence_from_host(ctx, seq_id, o) {
                if let Some(rc) = self.ret_cache.as_mut() {
                    rc.free_sequence(seq_id);
                }
                return Err(err);
            }
        }
        self.seq_seen_lens.insert(seq_id, *seen_len);
        Ok(())
    }

    pub(crate) fn begin_append(&mut self, seq_id: u64, num_new_tokens: usize) -> ServeResult<()> {
        if !self.seq_seen_lens.contains_key(&seq_id) {
            return Err(ServeError::InvalidConfig {
                reason: "unknown seq_id in begin_append",
            });
        }
        if let Some(ret) = self.ret_cache.as_mut() {
            ret.begin_append(seq_id, num_new_tokens)?;
        }
        if let Some(str_c) = self.str_cache.as_mut() {
            str_c.begin_append(seq_id, num_new_tokens)?;
        }
        *self.seq_seen_lens.get_mut(&seq_id).unwrap() += num_new_tokens;
        Ok(())
    }

    pub(crate) fn kv_seq_len(&self, seq_id: u64) -> usize {
        self.layer_kv_seq_len(seq_id, 0)
    }

    pub(crate) fn layer_kv_seq_len(&self, seq_id: u64, layer_idx: usize) -> usize {
        if let Some(Some(rl)) = self.ret_layer_map.get(layer_idx).copied() {
            if let Some(ret) = self.ret_cache.as_ref() {
                return ret.layer_kv_seq_len(seq_id, rl);
            }
        }
        if let Some(Some(sl)) = self.str_layer_map.get(layer_idx).copied() {
            if let Some(str_c) = self.str_cache.as_ref() {
                return str_c.layer_kv_seq_len(seq_id, sl);
            }
        }
        0
    }

    pub(crate) fn seq_layer_len(&self, seq_id: u64, layer_idx: usize) -> usize {
        self.layer_kv_seq_len(seq_id, layer_idx)
    }

    pub(crate) fn layer_used_blocks(&self, layer_idx: usize) -> usize {
        let mut total = 0usize;
        if let Some(Some(rl)) = self.ret_layer_map.get(layer_idx).copied() {
            if let Some(ret) = self.ret_cache.as_ref() {
                total += ret.layer_used_blocks(rl);
            }
        }
        if let Some(Some(sl)) = self.str_layer_map.get(layer_idx).copied() {
            if let Some(str_c) = self.str_cache.as_ref() {
                total += str_c.layer_used_blocks(sl);
            }
        }
        total
    }

    pub(crate) fn layer_free_blocks(&self, layer_idx: usize) -> usize {
        let mut total = 0usize;
        if let Some(Some(rl)) = self.ret_layer_map.get(layer_idx).copied() {
            if let Some(ret) = self.ret_cache.as_ref() {
                total += ret.layer_free_blocks(rl);
            }
        }
        if let Some(Some(sl)) = self.str_layer_map.get(layer_idx).copied() {
            if let Some(str_c) = self.str_cache.as_ref() {
                total += str_c.layer_free_blocks(sl);
            }
        }
        total
    }

    pub(crate) fn seq_layer_block_count(&self, seq_id: u64, layer_idx: usize) -> usize {
        let mut total = 0usize;
        if let Some(Some(rl)) = self.ret_layer_map.get(layer_idx).copied() {
            if let Some(ret) = self.ret_cache.as_ref() {
                total += ret.seq_layer_block_count(seq_id, rl);
            }
        }
        if let Some(Some(sl)) = self.str_layer_map.get(layer_idx).copied() {
            if let Some(str_c) = self.str_cache.as_ref() {
                total += str_c.seq_layer_block_count(seq_id, sl);
            }
        }
        total
    }

    pub(crate) fn rewind_sequence(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
        new_len: usize,
    ) -> ServeResult<()> {
        if !self.seq_seen_lens.contains_key(&seq_id) {
            return Err(ServeError::InvalidConfig {
                reason: "unknown seq_id in rewind_sequence",
            });
        }
        let cur_ref = self.kv_seq_len(seq_id);
        if new_len > cur_ref {
            return Err(ServeError::InvalidConfig {
                reason: "rewind target > current kv_len",
            });
        }
        let rewind_delta = cur_ref - new_len;
        if let Some(ret) = self.ret_cache.as_mut() {
            let ret_target = if new_len == 0 {
                0
            } else {
                ret.kv_seq_len(seq_id).saturating_sub(rewind_delta)
            };
            ret.rewind_sequence(ctx, seq_id, ret_target)?;
        }
        if let Some(str_c) = self.str_cache.as_mut() {
            let str_target = if new_len == 0 {
                0
            } else {
                str_c.kv_seq_len(seq_id).saturating_sub(rewind_delta)
            };
            str_c.rewind_sequence(ctx, seq_id, str_target)?;
        }
        let seen = self.seq_seen_lens.get_mut(&seq_id).unwrap();
        *seen = if new_len == 0 {
            0
        } else {
            seen.saturating_sub(rewind_delta)
        };
        Ok(())
    }

    pub(crate) fn rewind_layer_sequence(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
        layer_idx: usize,
        new_len: usize,
    ) -> ServeResult<()> {
        if layer_idx >= self.layer_configs.len() {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.layer_configs.len() as u16,
            });
        }
        if !self.seq_seen_lens.contains_key(&seq_id) {
            return Err(ServeError::InvalidConfig {
                reason: "unknown seq_id in rewind_layer_sequence",
            });
        }
        let cur_ref = self.seq_layer_len(seq_id, layer_idx);
        if new_len > cur_ref {
            return Err(ServeError::InvalidConfig {
                reason: "rewind target > current layer kv_len",
            });
        }
        if new_len == cur_ref {
            return Ok(());
        }
        let rewind_delta = cur_ref - new_len;
        if let Some(Some(rl)) = self.ret_layer_map.get(layer_idx).copied() {
            if let Some(ret) = self.ret_cache.as_mut() {
                let ret_target = if new_len == 0 {
                    0
                } else {
                    ret.seq_layer_len(seq_id, rl).saturating_sub(rewind_delta)
                };
                ret.rewind_layer_sequence(ctx, seq_id, rl, ret_target)?;
            }
        }
        if let Some(Some(sl)) = self.str_layer_map.get(layer_idx).copied() {
            if let Some(str_c) = self.str_cache.as_mut() {
                let str_target = if new_len == 0 {
                    0
                } else {
                    str_c.seq_layer_len(seq_id, sl).saturating_sub(rewind_delta)
                };
                str_c.rewind_layer_sequence(ctx, seq_id, sl, str_target)?;
            }
        }
        Ok(())
    }

    pub(crate) fn compact_sequence_pinned_prefix(
        &mut self,
        ctx: &ComputeContext,
        seq_id: u64,
        pinned_prefix_len: usize,
        recent_window: usize,
    ) -> ServeResult<usize> {
        if !self.seq_seen_lens.contains_key(&seq_id) {
            return Err(ServeError::InvalidConfig {
                reason: "unknown seq_id in compact_sequence_pinned_prefix",
            });
        }
        if let Some(ret) = self.ret_cache.as_mut() {
            ret.compact_sequence_pinned_prefix(ctx, seq_id, pinned_prefix_len, recent_window)
        } else {
            Ok(0)
        }
    }

    fn check_layer_and_heads(
        &self,
        layer_idx: usize,
        q: &DenseTensor,
        k: &DenseTensor,
        v: &DenseTensor,
    ) -> ServeResult<(usize, usize, usize)> {
        if layer_idx >= self.profile.layers.len() {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx as u16,
                total_layers: self.profile.layers.len() as u16,
            });
        }
        if q.rank() != 3 || k.rank() != 3 || v.rank() != 3 {
            return Err(ServeError::InvalidConfig {
                reason: "DuoSplitRuntime expects 3D Q/K/V tensors [T, H, D]",
            });
        }
        let lspec = &self.profile.layers[layer_idx];
        let h_kv = lspec.num_kv_heads;
        let r_kv = lspec.retrieval_kv_heads;
        let h_q = q.dims()[1];
        if k.dims()[1] != h_kv || v.dims()[1] != h_kv {
            return Err(ServeError::InvalidConfig {
                reason: "DuoSplitRuntime K/V head count does not match DuoHeadProfile",
            });
        }
        if h_q == 0 || h_q % h_kv != 0 {
            return Err(ServeError::InvalidConfig {
                reason: "DuoSplitRuntime requires H_q > 0 divisible by H_kv",
            });
        }
        Ok((h_q, h_kv, r_kv))
    }

    pub(crate) fn prefill_layer(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_id: u64,
        q_shd: &DenseTensor,
        k_shd: &DenseTensor,
        v_shd: &DenseTensor,
    ) -> ServeResult<DenseTensor> {
        let (h_q, h_kv, r_kv) = self.check_layer_and_heads(layer_idx, q_shd, k_shd, v_shd)?;
        if r_kv == h_kv {
            let rl = self.ret_layer_map[layer_idx].unwrap();
            return self
                .ret_cache
                .as_mut()
                .unwrap()
                .prefill_layer(ctx, rl, seq_id, q_shd, k_shd, v_shd);
        }
        if r_kv == 0 {
            let sl = self.str_layer_map[layer_idx].unwrap();
            return self
                .str_cache
                .as_mut()
                .unwrap()
                .prefill_layer(ctx, sl, seq_id, q_shd, k_shd, v_shd);
        }

        let group = h_q / h_kv;
        let r_q = r_kv * group;
        let q_ret = slice_dim(ctx, q_shd, 1, 0, r_q)?;
        let q_str = slice_dim(ctx, q_shd, 1, r_q, h_q)?;
        let k_ret = slice_dim(ctx, k_shd, 1, 0, r_kv)?;
        let k_str = slice_dim(ctx, k_shd, 1, r_kv, h_kv)?;
        let v_ret = slice_dim(ctx, v_shd, 1, 0, r_kv)?;
        let v_str = slice_dim(ctx, v_shd, 1, r_kv, h_kv)?;

        let rl = self.ret_layer_map[layer_idx].unwrap();
        let sl = self.str_layer_map[layer_idx].unwrap();
        let out_ret = self
            .ret_cache
            .as_mut()
            .unwrap()
            .prefill_layer(ctx, rl, seq_id, &q_ret, &k_ret, &v_ret)?;
        let out_str = self
            .str_cache
            .as_mut()
            .unwrap()
            .prefill_layer(ctx, sl, seq_id, &q_str, &k_str, &v_str)?;
        Ok(cat_dim(ctx, &[&out_ret, &out_str], 1)?)
    }

    pub(crate) fn append_prefill_layer(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_id: u64,
        q_shd: &DenseTensor,
        k_shd: &DenseTensor,
        v_shd: &DenseTensor,
    ) -> ServeResult<DenseTensor> {
        let (h_q, h_kv, r_kv) = self.check_layer_and_heads(layer_idx, q_shd, k_shd, v_shd)?;
        if r_kv == h_kv {
            let rl = self.ret_layer_map[layer_idx].unwrap();
            return self
                .ret_cache
                .as_mut()
                .unwrap()
                .append_prefill_layer(ctx, rl, seq_id, q_shd, k_shd, v_shd);
        }
        if r_kv == 0 {
            let sl = self.str_layer_map[layer_idx].unwrap();
            return self
                .str_cache
                .as_mut()
                .unwrap()
                .append_prefill_layer(ctx, sl, seq_id, q_shd, k_shd, v_shd);
        }

        let group = h_q / h_kv;
        let r_q = r_kv * group;
        let q_ret = slice_dim(ctx, q_shd, 1, 0, r_q)?;
        let q_str = slice_dim(ctx, q_shd, 1, r_q, h_q)?;
        let k_ret = slice_dim(ctx, k_shd, 1, 0, r_kv)?;
        let k_str = slice_dim(ctx, k_shd, 1, r_kv, h_kv)?;
        let v_ret = slice_dim(ctx, v_shd, 1, 0, r_kv)?;
        let v_str = slice_dim(ctx, v_shd, 1, r_kv, h_kv)?;

        let rl = self.ret_layer_map[layer_idx].unwrap();
        let sl = self.str_layer_map[layer_idx].unwrap();
        let out_ret = self
            .ret_cache
            .as_mut()
            .unwrap()
            .append_prefill_layer(ctx, rl, seq_id, &q_ret, &k_ret, &v_ret)?;
        let out_str = self
            .str_cache
            .as_mut()
            .unwrap()
            .append_prefill_layer(ctx, sl, seq_id, &q_str, &k_str, &v_str)?;
        Ok(cat_dim(ctx, &[&out_ret, &out_str], 1)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_cascade_prefix_batch(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        prefix_seq_id: u64,
        suffix_seq_ids: &[u64],
        q_bhd: &DenseTensor,
        k_bhd: &DenseTensor,
        v_bhd: &DenseTensor,
    ) -> ServeResult<DenseTensor> {
        if !self.retrieval_spec.mode.is_paged() {
            return Err(ServeError::InvalidConfig {
                reason: "attend_cascade_prefix_batch requires a paged execution mode",
            });
        }
        let (h_q, h_kv, r_kv) = self.check_layer_and_heads(layer_idx, q_bhd, k_bhd, v_bhd)?;
        if r_kv == h_kv {
            let rl = self.ret_layer_map[layer_idx].unwrap();
            return self.ret_cache.as_mut().unwrap().attend_cascade_prefix_batch(
                ctx,
                rl,
                prefix_seq_id,
                suffix_seq_ids,
                q_bhd,
                k_bhd,
                v_bhd,
            );
        }
        if r_kv == 0 {
            let sl = self.str_layer_map[layer_idx].unwrap();
            return self.str_cache.as_mut().unwrap().attend_cascade_prefix_batch(
                ctx,
                sl,
                prefix_seq_id,
                suffix_seq_ids,
                q_bhd,
                k_bhd,
                v_bhd,
            );
        }

        let group = h_q / h_kv;
        let r_q = r_kv * group;
        let q_ret = slice_dim(ctx, q_bhd, 1, 0, r_q)?;
        let q_str = slice_dim(ctx, q_bhd, 1, r_q, h_q)?;
        let k_ret = slice_dim(ctx, k_bhd, 1, 0, r_kv)?;
        let k_str = slice_dim(ctx, k_bhd, 1, r_kv, h_kv)?;
        let v_ret = slice_dim(ctx, v_bhd, 1, 0, r_kv)?;
        let v_str = slice_dim(ctx, v_bhd, 1, r_kv, h_kv)?;

        let rl = self.ret_layer_map[layer_idx].unwrap();
        let sl = self.str_layer_map[layer_idx].unwrap();
        let out_ret = self.ret_cache.as_mut().unwrap().attend_cascade_prefix_batch(
            ctx,
            rl,
            prefix_seq_id,
            suffix_seq_ids,
            &q_ret,
            &k_ret,
            &v_ret,
        )?;
        let out_str = self.str_cache.as_mut().unwrap().attend_cascade_prefix_batch(
            ctx,
            sl,
            prefix_seq_id,
            suffix_seq_ids,
            &q_str,
            &k_str,
            &v_str,
        )?;
        Ok(cat_dim(ctx, &[&out_ret, &out_str], 1)?)
    }

    pub(crate) fn decode_layer_batch(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_ids: &[u64],
        q_bhd: &DenseTensor,
        k_bhd: &DenseTensor,
        v_bhd: &DenseTensor,
    ) -> ServeResult<DenseTensor> {
        let (h_q, h_kv, r_kv) = self.check_layer_and_heads(layer_idx, q_bhd, k_bhd, v_bhd)?;
        if r_kv == h_kv {
            let rl = self.ret_layer_map[layer_idx].unwrap();
            return self
                .ret_cache
                .as_mut()
                .unwrap()
                .decode_layer_batch(ctx, rl, seq_ids, q_bhd, k_bhd, v_bhd);
        }
        if r_kv == 0 {
            let sl = self.str_layer_map[layer_idx].unwrap();
            return self
                .str_cache
                .as_mut()
                .unwrap()
                .decode_layer_batch(ctx, sl, seq_ids, q_bhd, k_bhd, v_bhd);
        }

        let group = h_q / h_kv;
        let r_q = r_kv * group;
        let q_ret = slice_dim(ctx, q_bhd, 1, 0, r_q)?;
        let q_str = slice_dim(ctx, q_bhd, 1, r_q, h_q)?;
        let k_ret = slice_dim(ctx, k_bhd, 1, 0, r_kv)?;
        let k_str = slice_dim(ctx, k_bhd, 1, r_kv, h_kv)?;
        let v_ret = slice_dim(ctx, v_bhd, 1, 0, r_kv)?;
        let v_str = slice_dim(ctx, v_bhd, 1, r_kv, h_kv)?;

        let rl = self.ret_layer_map[layer_idx].unwrap();
        let sl = self.str_layer_map[layer_idx].unwrap();
        let out_ret = self
            .ret_cache
            .as_mut()
            .unwrap()
            .decode_layer_batch(ctx, rl, seq_ids, &q_ret, &k_ret, &v_ret)?;
        let out_str = self
            .str_cache
            .as_mut()
            .unwrap()
            .decode_layer_batch(ctx, sl, seq_ids, &q_str, &k_str, &v_str)?;
        Ok(cat_dim(ctx, &[&out_ret, &out_str], 1)?)
    }

    pub(crate) fn verify_layer_causal(
        &mut self,
        ctx: &ComputeContext,
        layer_idx: usize,
        seq_id: u64,
        q_khd: &DenseTensor,
        k_khd: &DenseTensor,
        v_khd: &DenseTensor,
    ) -> ServeResult<DenseTensor> {
        let (h_q, h_kv, r_kv) = self.check_layer_and_heads(layer_idx, q_khd, k_khd, v_khd)?;
        if r_kv == h_kv {
            let rl = self.ret_layer_map[layer_idx].unwrap();
            return self
                .ret_cache
                .as_mut()
                .unwrap()
                .verify_layer_causal(ctx, rl, seq_id, q_khd, k_khd, v_khd);
        }
        if r_kv == 0 {
            let sl = self.str_layer_map[layer_idx].unwrap();
            return self
                .str_cache
                .as_mut()
                .unwrap()
                .verify_layer_causal(ctx, sl, seq_id, q_khd, k_khd, v_khd);
        }

        let group = h_q / h_kv;
        let r_q = r_kv * group;
        let q_ret = slice_dim(ctx, q_khd, 1, 0, r_q)?;
        let q_str = slice_dim(ctx, q_khd, 1, r_q, h_q)?;
        let k_ret = slice_dim(ctx, k_khd, 1, 0, r_kv)?;
        let k_str = slice_dim(ctx, k_khd, 1, r_kv, h_kv)?;
        let v_ret = slice_dim(ctx, v_khd, 1, 0, r_kv)?;
        let v_str = slice_dim(ctx, v_khd, 1, r_kv, h_kv)?;

        let rl = self.ret_layer_map[layer_idx].unwrap();
        let sl = self.str_layer_map[layer_idx].unwrap();
        let out_ret = self
            .ret_cache
            .as_mut()
            .unwrap()
            .verify_layer_causal(ctx, rl, seq_id, &q_ret, &k_ret, &v_ret)?;
        let out_str = self
            .str_cache
            .as_mut()
            .unwrap()
            .verify_layer_causal(ctx, sl, seq_id, &q_str, &k_str, &v_str)?;
        Ok(cat_dim(ctx, &[&out_ret, &out_str], 1)?)
    }

    pub(crate) fn memory_stats(&self) -> ComposableKvStats {
        let ret_st = self.ret_cache.as_ref().map(|c| c.memory_stats());
        let str_st = self.str_cache.as_ref().map(|c| c.memory_stats());

        let total_cached_tokens: usize = self
            .seq_seen_lens
            .keys()
            .map(|&sid| self.kv_seq_len(sid))
            .sum();
        let total_seen_tokens: usize = self.seq_seen_lens.values().copied().sum();

        let kv_pool_allocated_bytes = ret_st.as_ref().map_or(0, |s| s.kv_pool_allocated_bytes)
            + str_st.as_ref().map_or(0, |s| s.kv_pool_allocated_bytes);
        let kv_active_used_bytes = ret_st.as_ref().map_or(0, |s| s.kv_active_used_bytes)
            + str_st.as_ref().map_or(0, |s| s.kv_active_used_bytes);
        let sink_tokens_pinned = ret_st.as_ref().map_or(0, |s| s.sink_tokens_pinned)
            + str_st.as_ref().map_or(0, |s| s.sink_tokens_pinned);
        let window_evictions = ret_st.as_ref().map_or(0, |s| s.window_evictions)
            + str_st.as_ref().map_or(0, |s| s.window_evictions);
        let used_blocks = ret_st.as_ref().map_or(0, |s| s.used_blocks)
            + str_st.as_ref().map_or(0, |s| s.used_blocks);
        let free_blocks = ret_st.as_ref().map_or(0, |s| s.free_blocks)
            + str_st.as_ref().map_or(0, |s| s.free_blocks);
        let sparse_decode_calls = ret_st.as_ref().map_or(0, |s| s.sparse_decode_calls)
            + str_st.as_ref().map_or(0, |s| s.sparse_decode_calls);
        let sparse_candidate_blocks = ret_st.as_ref().map_or(0, |s| s.sparse_candidate_blocks)
            + str_st.as_ref().map_or(0, |s| s.sparse_candidate_blocks);
        let sparse_attended_blocks = ret_st.as_ref().map_or(0, |s| s.sparse_attended_blocks)
            + str_st.as_ref().map_or(0, |s| s.sparse_attended_blocks);

        // Compute BF16-equivalent baseline across full H_kv x total_seen_tokens.
        let bf16_per_tok: usize = self
            .layer_configs
            .iter()
            .map(|lcfg| lcfg.num_kv_heads * (lcfg.qk_head_dim + lcfg.v_head_dim) * 2)
            .sum();
        let bytes_per_tok: usize = self
            .layer_configs
            .iter()
            .zip(self.layer_storage_dims.iter())
            .map(|(lcfg, &sd)| {
                lcfg.num_kv_heads * self.retrieval_spec.codec.bytes_per_token_kv_head(sd)
            })
            .sum();
        let kv_bf16_equiv_used_bytes = total_seen_tokens * bf16_per_tok;
        let kv_compression_ratio = if kv_active_used_bytes > 0 {
            (kv_bf16_equiv_used_bytes as f64) / (kv_active_used_bytes as f64)
        } else if bytes_per_tok > 0 {
            (bf16_per_tok as f64) / (bytes_per_tok as f64)
        } else {
            let fallback_d = self
                .layer_storage_dims
                .first()
                .copied()
                .unwrap_or(16)
                .max(16);
            self.retrieval_spec
                .codec
                .compression_ratio_vs_bf16(fallback_d)
        };

        ComposableKvStats {
            mode: self.retrieval_spec.mode.as_str(),
            codec: self.retrieval_spec.codec.as_str(),
            combo_label: format!("duo({})", self.retrieval_spec.label()),
            num_layers: self.layer_configs.len(),
            active_sequences: self.seq_seen_lens.len(),
            total_cached_tokens,
            total_seen_tokens,
            kv_pool_allocated_bytes,
            kv_active_used_bytes,
            kv_bf16_equiv_used_bytes,
            kv_compression_ratio,
            sink_tokens_pinned,
            window_evictions,
            used_blocks,
            free_blocks,
            sparse_decode_calls,
            sparse_candidate_blocks,
            sparse_attended_blocks,
        }
    }
}
