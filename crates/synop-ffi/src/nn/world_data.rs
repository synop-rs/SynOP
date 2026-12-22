use core::ptr::NonNull;
use std::sync::Arc;
use synop_nn::{
    ActionConditionedDynamics, ActionConditionedDynamicsConfig, ActionHeadMode,
    ActionSafetyConfig, Batch, BatchPrefetchIter, ContinuousActionHead, DataLoader,
    DataLoaderCursor, Dataset, NoopParamOverlay, RandomSampler, Sampler, SequentialSampler,
    SplitMix64, TensorDataset, WeightedRandomSampler,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice,
};

use super::handles::{
    SynopNnActionDynamicsHandle, SynopNnActionHeadHandle, SynopNnDataLoaderHandle,
    SynopNnTensorDatasetHandle,
};
use super::types::write_slice_out;

// ============================================================================
// 10. Embodied / World Models & TensorDataset / DataLoader
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_action_dynamics_new(
    d_latent: usize,
    d_action: usize,
    d_cond: usize,
    n_heads: usize,
    d_ff: usize,
    with_reward_head: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnActionDynamicsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = ActionConditionedDynamicsConfig {
            d_latent,
            d_action,
            d_cond,
            n_heads,
            d_ff,
            with_reward_head,
            norm_eps: 1e-5,
        };
        let dyn_m =
            ActionConditionedDynamics::new(&ctx, &cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnActionDynamicsHandle::into_raw(dyn_m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_action_dynamics_step(
    handle: *const SynopNnActionDynamicsHandle,
    latent: *const SynopTensorHandle,
    action: *const SynopTensorHandle,
    out_next_z: *mut *mut SynopTensorHandle,
    out_reward: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hl = require_non_null(latent, "latent")?;
        let ha = require_non_null(action, "action")?;
        let out_z_slot = require_non_null_mut(out_next_z, "out_next_z")?;
        let ctx = cpu_ctx()?;
        let (next_z, rew) = h
            .inner
            .step_dynamics_with_overlay(
                &ctx,
                hl.as_dense(),
                ha.as_dense(),
                None,
                None,
                None,
                "",
                &NoopParamOverlay,
            )
            .map_err(map_compute_err)?;
        *out_z_slot = SynopTensorHandle::into_raw(next_z);
        if let Some(slot) = NonNull::new(out_reward) {
            let ptr = match rew {
                Some(r) => SynopTensorHandle::into_raw(r),
                None => core::ptr::null_mut(),
            };
            // SAFETY: `slot` is non-null and writable.
            unsafe {
                *slot.as_ptr() = ptr;
            }
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_action_head_new(
    d_cond: usize,
    d_hidden: usize,
    horizon: usize,
    action_dim: usize,
    mode_tag: u32,
    limit: f32,
    max_delta: f32,
    has_max_delta: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnActionHeadHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mode = match mode_tag {
            0 => ActionHeadMode::DirectRegression,
            1 => ActionHeadMode::FlowVelocity,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown ActionHeadMode tag {mode_tag}"),
                ))
            }
        };
        let safety = ActionSafetyConfig::symmetric(
            action_dim,
            limit,
            if has_max_delta { Some(max_delta) } else { None },
        )
        .map_err(map_compute_err)?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let head = ContinuousActionHead::new(
            &ctx, d_cond, d_hidden, horizon, action_dim, mode, safety, &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnActionHeadHandle::into_raw(head);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_action_head_forward(
    handle: *const SynopNnActionHeadHandle,
    cond: *const SynopTensorHandle,
    out_actions: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null(cond, "cond")?;
        let out_slot = require_non_null_mut(out_actions, "out_actions")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_action_with_overlay(
                &ctx,
                hc.as_dense(),
                None,
                None,
                None,
                "",
                &NoopParamOverlay,
            )
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_tensor_dataset_new(
    features: *const f32,
    feat_len: usize,
    targets: *const f32,
    tgt_len: usize,
    feat_dim: usize,
    tgt_dim: usize,
    out_handle: *mut *mut SynopNnTensorDatasetHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let f_s = require_slice(features, feat_len, "features")?;
        let t_s = require_slice(targets, tgt_len, "targets")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if feat_dim == 0 || tgt_dim == 0 || feat_len % feat_dim != 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "invalid TensorDataset dimensions".to_string(),
            ));
        }
        let n = feat_len / feat_dim;
        if tgt_len != n * tgt_dim {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "targets length mismatch".to_string(),
            ));
        }
        let ds = Arc::new(TensorDataset::new(
            f_s.to_vec(),
            t_s.to_vec(),
            feat_dim,
            tgt_dim,
        ));
        *out_slot = SynopNnTensorDatasetHandle::into_raw(ds);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_tensor_dataset_len(
    handle: *const SynopNnTensorDatasetHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.len();
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_tensor_dataset_get(
    handle: *const SynopNnTensorDatasetHandle,
    index: usize,
    out_features: *mut f32,
    feat_cap: usize,
    out_feat_len: *mut usize,
    out_targets: *mut f32,
    tgt_cap: usize,
    out_tgt_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if index >= h.inner.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("dataset index {index} out of range (len={})", h.inner.len()),
            ));
        }
        let (f, t) = h.inner.get(index);
        write_slice_out(&f, out_features, feat_cap, out_feat_len, "out_features")?;
        write_slice_out(&t, out_targets, tgt_cap, out_tgt_len, "out_targets")
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_data_loader_new(
    dataset: *const SynopNnTensorDatasetHandle,
    batch_size: usize,
    sampler_tag: u32,
    seed: u64,
    weights: *const f64,
    weights_len: usize,
    num_samples: usize,
    drop_last: bool,
    prefetch_factor: usize,
    out_handle: *mut *mut SynopNnDataLoaderHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hds = require_non_null(dataset, "dataset")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let samp: Arc<dyn Sampler> = match sampler_tag {
            0 => Arc::new(SequentialSampler),
            1 => Arc::new(RandomSampler { seed }),
            2 => {
                let w = require_slice(weights, weights_len, "weights")?.to_vec();
                let ns = if num_samples == 0 { w.len() } else { num_samples };
                Arc::new(WeightedRandomSampler {
                    weights: w,
                    num_samples: ns,
                    seed,
                })
            }
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown DataLoader sampler tag {sampler_tag}"),
                ))
            }
        };
        let ds: Arc<dyn Dataset> = Arc::clone(&hds.inner) as Arc<dyn Dataset>;
        let dl = DataLoader::new(ds, samp, batch_size, drop_last, prefetch_factor);
        *out_slot = SynopNnDataLoaderHandle::into_raw(dl);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_data_loader_count_batches(
    handle: *const SynopNnDataLoaderHandle,
    epoch: usize,
    start_batch_idx: usize,
    out_num_batches: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_num_batches, "out_num_batches")?;
        let iter: BatchPrefetchIter = h.inner.iter_from(DataLoaderCursor {
            epoch,
            next_batch_idx: start_batch_idx,
        });
        *out = iter.count();
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_data_loader_collect_batch(
    handle: *const SynopNnDataLoaderHandle,
    epoch: usize,
    batch_idx: usize,
    out_batch_size: *mut usize,
    out_features: *mut f32,
    feat_cap: usize,
    out_feat_len: *mut usize,
    out_targets: *mut f32,
    tgt_cap: usize,
    out_tgt_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mut iter: BatchPrefetchIter = h.inner.iter_from(DataLoaderCursor {
            epoch,
            next_batch_idx: batch_idx,
        });
        let b: Batch = iter.next().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("batch_idx {batch_idx} out of range for epoch {epoch}"),
            )
        })?;
        if let Some(ob) = NonNull::new(out_batch_size) {
            // SAFETY: `ob` is non-null and writable.
            unsafe {
                *ob.as_ptr() = b.batch_size;
            }
        }
        write_slice_out(
            &b.features,
            out_features,
            feat_cap,
            out_feat_len,
            "out_features",
        )?;
        write_slice_out(&b.targets, out_targets, tgt_cap, out_tgt_len, "out_targets")
    })
}

