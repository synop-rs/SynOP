use core::ptr::NonNull;
use synop_framework::rl::{
    Action, EnvTransition, PrioritizedReplayBuffer, ReplayBuffer, UniformReplayBuffer,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, require_non_null,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::types::{
    SynopPrioritizedReplayBufferHandle, SynopReplayBatchHandle, SynopRlCatalog,
    SynopRlReplayTransitionInfo, SynopUniformReplayBufferHandle, map_rl_err,
};

// ============================================================================
// 7. Replay Buffers (`UniformReplayBuffer`, `PrioritizedReplayBuffer`, `ReplayBatch`)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_rl_uniform_replay_new(
    capacity: usize,
    seed: u64,
    out_handle: *mut *mut SynopUniformReplayBufferHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = UniformReplayBuffer::new(capacity, seed).map_err(map_rl_err)?;
        *out_slot = Box::into_raw(Box::new(SynopUniformReplayBufferHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_uniform_replay_free(handle: *mut SynopUniformReplayBufferHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_uniform_replay_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_uniform_replay_capacity(
    handle: *const SynopUniformReplayBufferHandle,
    out_cap: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_cap, "out_cap")?;
        *out = h.inner.capacity();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_uniform_replay_len(
    handle: *const SynopUniformReplayBufferHandle,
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
pub extern "C" fn synop_rl_uniform_replay_push(
    handle: *mut SynopUniformReplayBufferHandle,
    obs: *const f32,
    obs_len: usize,
    action: *const f32,
    action_len: usize,
    reward: f32,
    next_obs: *const f32,
    next_obs_len: usize,
    terminated: bool,
    truncated: bool,
    log_prob: f32,
    value: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let o = require_slice(obs, obs_len, "obs")?;
        let a = require_slice(action, action_len, "action")?;
        let no = require_slice(next_obs, next_obs_len, "next_obs")?;
        h.inner.push(EnvTransition {
            obs: o.to_vec(),
            action: Action::Continuous(a.to_vec()),
            reward,
            next_obs: no.to_vec(),
            terminated,
            truncated,
            log_prob,
            value,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_uniform_replay_sample(
    handle: *mut SynopUniformReplayBufferHandle,
    batch_size: usize,
    out_batch: *mut *mut SynopReplayBatchHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_slot = require_non_null_mut(out_batch, "out_batch")?;
        let batch = h.inner.sample(batch_size).map_err(map_rl_err)?;
        *out_slot = Box::into_raw(Box::new(SynopReplayBatchHandle { inner: batch }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_new(
    capacity: usize,
    alpha: f64,
    beta: f64,
    seed: u64,
    out_handle: *mut *mut SynopPrioritizedReplayBufferHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner =
            PrioritizedReplayBuffer::new(capacity, alpha, beta, seed).map_err(map_rl_err)?;
        *out_slot = Box::into_raw(Box::new(SynopPrioritizedReplayBufferHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_free(
    handle: *mut SynopPrioritizedReplayBufferHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_prioritized_replay_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_capacity(
    handle: *const SynopPrioritizedReplayBufferHandle,
    out_cap: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_cap, "out_cap")?;
        *out = h.inner.capacity();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_len(
    handle: *const SynopPrioritizedReplayBufferHandle,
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
pub extern "C" fn synop_rl_prioritized_replay_set_beta(
    handle: *mut SynopPrioritizedReplayBufferHandle,
    beta: f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        if !beta.is_finite() {
            return Err((SYNOP_ERR_NON_FINITE, format!("non-finite PER beta: {beta}")));
        }
        h.inner.set_beta(beta);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_prioritized_replay_push(
    handle: *mut SynopPrioritizedReplayBufferHandle,
    obs: *const f32,
    obs_len: usize,
    action: *const f32,
    action_len: usize,
    reward: f32,
    next_obs: *const f32,
    next_obs_len: usize,
    terminated: bool,
    truncated: bool,
    log_prob: f32,
    value: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let o = require_slice(obs, obs_len, "obs")?;
        let a = require_slice(action, action_len, "action")?;
        let no = require_slice(next_obs, next_obs_len, "next_obs")?;
        h.inner.push(EnvTransition {
            obs: o.to_vec(),
            action: Action::Continuous(a.to_vec()),
            reward,
            next_obs: no.to_vec(),
            terminated,
            truncated,
            log_prob,
            value,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_sample(
    handle: *mut SynopPrioritizedReplayBufferHandle,
    batch_size: usize,
    out_batch: *mut *mut SynopReplayBatchHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_slot = require_non_null_mut(out_batch, "out_batch")?;
        let batch = h.inner.sample(batch_size).map_err(map_rl_err)?;
        *out_slot = Box::into_raw(Box::new(SynopReplayBatchHandle { inner: batch }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_update_priorities(
    handle: *mut SynopPrioritizedReplayBufferHandle,
    indices: *const u64,
    td_errors: *const f32,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let idx_u64 = require_slice(indices, count, "indices")?;
        let tds = require_slice(td_errors, count, "td_errors")?;
        let idx: Vec<usize> = idx_u64.iter().map(|&i| i as usize).collect();
        h.inner.update_priorities(&idx, tds).map_err(map_rl_err)
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_free(handle: *mut SynopReplayBatchHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_*_replay_sample`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_len(
    handle: *const SynopReplayBatchHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.transitions.len();
        Ok(())
    })
}

pub(super) fn action_to_f32_vec(a: &Action) -> Vec<f32> {
    match a {
        Action::Discrete(v) => vec![*v as f32],
        Action::Continuous(vs) => vs.clone(),
        Action::Tokens(ids) => ids.iter().map(|&x| x as f32).collect(),
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_item_info(
    handle: *const SynopReplayBatchHandle,
    index: usize,
    out_info: *mut SynopRlReplayTransitionInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let tr = h.inner.transitions.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "batch item index {index} out of range (len={})",
                    h.inner.transitions.len()
                ),
            )
        })?;
        let act_len = match &tr.action {
            Action::Discrete(_) => 1,
            Action::Continuous(v) => v.len(),
            Action::Tokens(t) => t.len(),
        };
        *out = SynopRlReplayTransitionInfo {
            index: h.inner.indices.get(index).copied().unwrap_or(0) as u64,
            weight: h.inner.weights.get(index).copied().unwrap_or(1.0),
            reward: tr.reward,
            log_prob: tr.log_prob,
            value: tr.value,
            obs_len: tr.obs.len() as u32,
            action_len: act_len as u32,
            next_obs_len: tr.next_obs.len() as u32,
            terminated: u8::from(tr.terminated),
            truncated: u8::from(tr.truncated),
            done: u8::from(tr.done()),
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_copy_obs(
    handle: *const SynopReplayBatchHandle,
    index: usize,
    out_buf: *mut f32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tr = h.inner.transitions.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "batch item index {index} out of range (len={})",
                    h.inner.transitions.len()
                ),
            )
        })?;
        let dst = require_slice_mut(out_buf, cap, "out_buf")?;
        if cap < tr.obs.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {cap} < obs len {}", tr.obs.len()),
            ));
        }
        dst[..tr.obs.len()].copy_from_slice(&tr.obs);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_copy_action(
    handle: *const SynopReplayBatchHandle,
    index: usize,
    out_buf: *mut f32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tr = h.inner.transitions.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "batch item index {index} out of range (len={})",
                    h.inner.transitions.len()
                ),
            )
        })?;
        let act = action_to_f32_vec(&tr.action);
        let dst = require_slice_mut(out_buf, cap, "out_buf")?;
        if cap < act.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {cap} < action len {}", act.len()),
            ));
        }
        dst[..act.len()].copy_from_slice(&act);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_copy_next_obs(
    handle: *const SynopReplayBatchHandle,
    index: usize,
    out_buf: *mut f32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tr = h.inner.transitions.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "batch item index {index} out of range (len={})",
                    h.inner.transitions.len()
                ),
            )
        })?;
        let dst = require_slice_mut(out_buf, cap, "out_buf")?;
        if cap < tr.next_obs.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {cap} < next_obs len {}", tr.next_obs.len()),
            ));
        }
        dst[..tr.next_obs.len()].copy_from_slice(&tr.next_obs);
        Ok(())
    })
}

// ============================================================================
// 8. `synop_framework::rl` Runtime Catalog
// ============================================================================

/// Returns the runtime RL module counts in `SynopRlCatalog`.
#[no_mangle]
pub extern "C" fn synop_rl_catalog(out_catalog: *mut SynopRlCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_catalog, "out_catalog")?;
        *out = SynopRlCatalog {
            rl_pub_use_symbol_count: 141,
            loss_kernel_count: 33,
            advantage_estimator_count: 4,
            trainer_family_count: 20,
            replay_buffer_count: 2,
            adapter_count: 6,
            kl_estimator_count: 3,
            opd_divergence_count: 4,
        };
        Ok(())
    })
}

