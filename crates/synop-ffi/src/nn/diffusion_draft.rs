use core::ptr::NonNull;
use synop_compute::GeneratorArg;
use synop_nn::{
    ConditionedDiTBlock, ConditionedDiTConfig, DFlashBlockDiffusionDrafter, DLoopConfidenceMetric,
    DSparkConfidenceDrafter, DiscreteDiffusionScheduler, DraftContext, DraftProposal,
    HardwareAwareConfidenceScheduler, MtpDepthHead, MtpModuleChain, NoiseFlowScheduler,
    NoopParamOverlay, SpeculativeDrafter, SplitMix64, StaticVerificationScheduler,
    VerificationLengthScheduler, dloop_stage_confidence as rust_dloop_stage_confidence,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard,
    map_compute_err, require_non_null, require_non_null_mut, require_slice,
};

pub const SYNOP_NN_DLOOP_SUM_LOG_PROB: u32 = 0;
pub const SYNOP_NN_DLOOP_MEAN_LOG_PROB: u32 = 1;
pub const SYNOP_NN_DLOOP_PRODUCT_PROB: u32 = 2;

use super::handles::{
    DrafterInner, SynopNnDiTBlockHandle, SynopNnDiscreteDiffusionHandle, SynopNnDrafterHandle,
    SynopNnMtpDepthHeadHandle, SynopNnNoiseFlowHandle, SynopNnVerifySchedulerHandle,
};
use super::types::{SynopNnDiffusionStepConfig, SynopNnMaskedDiffusionElbo, write_slice_out};

// ============================================================================
// 7. Diffusion / Flow / Discrete Diffusion & Speculative Drafters
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_rectified_flow(
    shift: f32,
    out_handle: *mut *mut SynopNnNoiseFlowHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let sch = NoiseFlowScheduler::rectified_flow(shift).map_err(map_compute_err)?;
        *out_slot = SynopNnNoiseFlowHandle::into_raw(sch);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_ddim_default(
    num_train_steps: usize,
    eta: f32,
    out_handle: *mut *mut SynopNnNoiseFlowHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let sch =
            NoiseFlowScheduler::ddim_default(num_train_steps, eta).map_err(map_compute_err)?;
        *out_slot = SynopNnNoiseFlowHandle::into_raw(sch);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_timesteps(
    handle: *const SynopNnNoiseFlowHandle,
    num_inference_steps: usize,
    out_timesteps: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ts = h
            .inner
            .timesteps(num_inference_steps)
            .map_err(map_compute_err)?;
        write_slice_out(&ts, out_timesteps, cap, out_len, "out_timesteps")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_add_noise(
    handle: *const SynopNnNoiseFlowHandle,
    clean_x0: *const SynopTensorHandle,
    noise: *const SynopTensorHandle,
    t_norm: f32,
    out_xt: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx0 = require_non_null(clean_x0, "clean_x0")?;
        let hn = require_non_null(noise, "noise")?;
        let out_slot = require_non_null_mut(out_xt, "out_xt")?;
        let ctx = cpu_ctx()?;
        let xt = h
            .inner
            .add_noise(&ctx, hx0.as_dense(), hn.as_dense(), t_norm)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(xt);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_noise_flow_step(
    handle: *const SynopNnNoiseFlowHandle,
    model_output: *const SynopTensorHandle,
    t_curr: f32,
    t_next: f32,
    x_t: *const SynopTensorHandle,
    opt_cfg: *const SynopNnDiffusionStepConfig,
    seed: u64,
    out_prev: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hm = require_non_null(model_output, "model_output")?;
        let hxt = require_non_null(x_t, "x_t")?;
        let out_slot = require_non_null_mut(out_prev, "out_prev")?;
        let ctx = cpu_ctx()?;
        let out = if let Some(cfg_nn) = NonNull::new(opt_cfg as *mut SynopNnDiffusionStepConfig) {
            // SAFETY: `cfg_nn` is non-null and points to a valid `SynopNnDiffusionStepConfig`.
            let opts = unsafe { cfg_nn.as_ref().to_rust()? };
            h.inner
                .step_ex(
                    &ctx,
                    hm.as_dense(),
                    t_curr,
                    t_next,
                    hxt.as_dense(),
                    opts,
                    GeneratorArg::DefaultSeed(seed),
                )
                .map_err(map_compute_err)?
        } else {
            h.inner
                .step(&ctx, hm.as_dense(), t_curr, t_next, hxt.as_dense(), None)
                .map_err(map_compute_err)?
        };
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_sample_logit_normal(
    batch: usize,
    mean: f32,
    std: f32,
    seed: u64,
    step_idx: u64,
    out_timesteps: *mut f32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let ts = NoiseFlowScheduler::sample_logit_normal_timesteps(batch, mean, std, seed, step_idx);
        write_slice_out(
            &ts,
            out_timesteps,
            cap,
            core::ptr::null_mut(),
            "out_timesteps",
        )
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_sinusoidal_embedding(
    timesteps: *const f32,
    len: usize,
    dim: usize,
    max_period: f32,
    out_emb: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ts = require_slice(timesteps, len, "timesteps")?;
        let out_slot = require_non_null_mut(out_emb, "out_emb")?;
        let ctx = cpu_ctx()?;
        let emb = NoiseFlowScheduler::sinusoidal_timestep_embedding(&ctx, ts, dim, max_period)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(emb);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_dit_block_new(
    d_model: usize,
    d_cond: usize,
    n_heads: usize,
    d_ff: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnDiTBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = ConditionedDiTConfig::standard(d_model, d_cond, n_heads, d_ff);
        let blk = ConditionedDiTBlock::new(&ctx, &cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnDiTBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_dit_block_forward(
    handle: *const SynopNnDiTBlockHandle,
    hidden: *const SynopTensorHandle,
    cond: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(hidden, "hidden")?;
        let hc = require_non_null(cond, "cond")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_dit_with_overlay(
                &ctx,
                hh.as_dense(),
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
pub extern "C" fn synop_nn_discrete_diffusion_llada(
    vocab_size: usize,
    mask_token_id: u32,
    out_handle: *mut *mut SynopNnDiscreteDiffusionHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnDiscreteDiffusionHandle::into_raw(
            DiscreteDiffusionScheduler::llada_default(vocab_size, mask_token_id),
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_discrete_diffusion_gemma(
    vocab_size: usize,
    mask_token_id: u32,
    block_size: usize,
    out_handle: *mut *mut SynopNnDiscreteDiffusionHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnDiscreteDiffusionHandle::into_raw(
            DiscreteDiffusionScheduler::diffusion_gemma_default(
                vocab_size,
                mask_token_id,
                block_size,
            ),
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_discrete_diffusion_tidar(
    vocab_size: usize,
    mask_token_id: u32,
    out_handle: *mut *mut SynopNnDiscreteDiffusionHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnDiscreteDiffusionHandle::into_raw(
            DiscreteDiffusionScheduler::tidar_default(vocab_size, mask_token_id),
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_discrete_diffusion_corrupt(
    handle: *const SynopNnDiscreteDiffusionHandle,
    clean_ids: *const u32,
    len: usize,
    prompt_len: usize,
    t: f32,
    seed: u64,
    out_corrupted: *mut u32,
    out_mask_flags: *mut u8,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let clean = require_slice(clean_ids, len, "clean_ids")?;
        let (corrupted, flags) = h.inner.forward_corrupt_tokens(clean, prompt_len, t, seed);
        write_slice_out(&corrupted, out_corrupted, len, core::ptr::null_mut(), "out_corrupted")?;
        if !out_mask_flags.is_null() {
            let f_u8: Vec<u8> = flags.into_iter().map(u8::from).collect();
            write_slice_out(&f_u8, out_mask_flags, len, core::ptr::null_mut(), "out_mask_flags")?;
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_discrete_diffusion_elbo_loss(
    handle: *const SynopNnDiscreteDiffusionHandle,
    logits: *const SynopTensorHandle,
    clean_ids_flat: *const u32,
    mask_flags_flat: *const u8,
    batch: usize,
    seq_len: usize,
    t: f32,
    out_elbo: *mut SynopNnMaskedDiffusionElbo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hl = require_non_null(logits, "logits")?;
        let out = require_non_null_mut(out_elbo, "out_elbo")?;
        let total = batch.checked_mul(seq_len).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "batch * seq_len overflow".to_string(),
            )
        })?;
        let clean_s = require_slice(clean_ids_flat, total, "clean_ids_flat")?;
        let flags_s = require_slice(mask_flags_flat, total, "mask_flags_flat")?;
        let mut clean_2d = Vec::with_capacity(batch);
        let mut flags_2d = Vec::with_capacity(batch);
        for b in 0..batch {
            let start = b * seq_len;
            clean_2d.push(clean_s[start..start + seq_len].to_vec());
            flags_2d.push(
                flags_s[start..start + seq_len]
                    .iter()
                    .map(|&v| v != 0)
                    .collect(),
            );
        }
        let ctx = cpu_ctx()?;
        let (loss, masked_count) = h
            .inner
            .compute_masked_diffusion_elbo_loss(&ctx, hl.as_dense(), &clean_2d, &flags_2d, t)
            .map_err(map_compute_err)?;
        *out = SynopNnMaskedDiffusionElbo {
            loss: loss as f64,
            masked_count: masked_count as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_drafter_mtp_chain_new(
    vocab_size: usize,
    d_model: usize,
    depth: usize,
    loss_weight: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnDrafterHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let chain = MtpModuleChain::new(&ctx, vocab_size, d_model, depth, loss_weight, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnDrafterHandle::into_raw(DrafterInner::Mtp(chain));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_drafter_dflash_new(
    vocab_size: usize,
    d_model: usize,
    block_len: usize,
    num_injected_layers: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnDrafterHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let dflash = DFlashBlockDiffusionDrafter::new(
            &ctx,
            vocab_size,
            d_model,
            block_len,
            num_injected_layers,
            seed,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnDrafterHandle::into_raw(DrafterInner::DFlash(dflash));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_drafter_dspark_new(
    vocab_size: usize,
    d_model: usize,
    low_rank: usize,
    max_steps: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnDrafterHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let dspark =
            DSparkConfidenceDrafter::new(&ctx, vocab_size, d_model, low_rank, max_steps, seed)
                .map_err(map_compute_err)?;
        *out_slot = SynopNnDrafterHandle::into_raw(DrafterInner::DSpark(dspark));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_drafter_propose(
    handle: *const SynopNnDrafterHandle,
    last_hidden: *const SynopTensorHandle,
    anchor_tokens: *const u32,
    batch: usize,
    draft_len: usize,
    out_tokens_flat: *mut u32,
    out_conf_flat: *mut f32,
    cap: usize,
    out_total_tokens: *mut usize,
    out_forward_passes: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(last_hidden, "last_hidden")?;
        let anchors = require_slice(anchor_tokens, batch, "anchor_tokens")?.to_vec();
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: hh.as_dense().clone(),
            anchor_tokens: anchors,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler { draft_len };
        let prop: DraftProposal = match &h.inner {
            DrafterInner::Mtp(d) => d.propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay),
            DrafterInner::DFlash(d) => d.propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay),
            DrafterInner::DSpark(d) => d.propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay),
        }
        .map_err(map_compute_err)?;
        let flat_toks: Vec<u32> = prop.draft_tokens.into_iter().flatten().collect();
        let flat_conf: Vec<f32> = prop.step_confidences.into_iter().flatten().collect();
        write_slice_out(
            &flat_toks,
            out_tokens_flat,
            cap,
            out_total_tokens,
            "out_tokens_flat",
        )?;
        if !out_conf_flat.is_null() {
            write_slice_out(
                &flat_conf,
                out_conf_flat,
                cap,
                core::ptr::null_mut(),
                "out_conf_flat",
            )?;
        }
        if let Some(ofp) = NonNull::new(out_forward_passes) {
            // SAFETY: `ofp` is non-null and writable.
            unsafe {
                *ofp.as_ptr() = prop.drafter_forward_passes;
            }
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_drafter_mtp_training_loss(
    handle: *const SynopNnDrafterHandle,
    h_seq: *const SynopTensorHandle,
    token_ids_flat: *const u32,
    batch: usize,
    seq_len: usize,
    out_total_loss: *mut f64,
    out_depth_losses: *mut f32,
    depth_cap: usize,
    out_depth_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(h_seq, "h_seq")?;
        let out_loss = require_non_null_mut(out_total_loss, "out_total_loss")?;
        let mtp = match &h.inner {
            DrafterInner::Mtp(m) => m,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    "mtp_training_loss requires an MtpModuleChain drafter handle".to_string(),
                ))
            }
        };
        let total = batch.checked_mul(seq_len).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "batch * seq_len overflow".to_string(),
            )
        })?;
        let flat = require_slice(token_ids_flat, total, "token_ids_flat")?;
        let mut ids_2d = Vec::with_capacity(batch);
        for b in 0..batch {
            let start = b * seq_len;
            ids_2d.push(flat[start..start + seq_len].to_vec());
        }
        let ctx = cpu_ctx()?;
        let (total_loss, depth_losses) = mtp
            .compute_mtp_training_loss(&ctx, hh.as_dense(), &ids_2d)
            .map_err(map_compute_err)?;
        *out_loss = total_loss as f64;
        if !out_depth_losses.is_null() || !out_depth_len.is_null() {
            write_slice_out(
                &depth_losses,
                out_depth_losses,
                depth_cap,
                out_depth_len,
                "out_depth_losses",
            )?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_mtp_depth_head_new(
    d_model: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnMtpDepthHeadHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let head = MtpDepthHead::new(&ctx, d_model, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnMtpDepthHeadHandle::into_raw(head);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_mtp_depth_head_step(
    handle: *const SynopNnMtpDepthHeadHandle,
    h_prev: *const SynopTensorHandle,
    tok_emb: *const SynopTensorHandle,
    out_h: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hp = require_non_null(h_prev, "h_prev")?;
        let te = require_non_null(tok_emb, "tok_emb")?;
        let out_slot = require_non_null_mut(out_h, "out_h")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .step(&ctx, hp.as_dense(), te.as_dense(), "", &NoopParamOverlay)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_verify_scheduler_new(
    min_len: usize,
    max_len: usize,
    survival_stop_threshold: f32,
    out_handle: *mut *mut SynopNnVerifySchedulerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnVerifySchedulerHandle::into_raw(HardwareAwareConfidenceScheduler {
            min_len,
            max_len,
            survival_stop_threshold,
            ..HardwareAwareConfidenceScheduler::default()
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_verify_scheduler_should_stop(
    handle: *const SynopNnVerifySchedulerHandle,
    step_confidences: *const f32,
    len: usize,
    out_stop: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let confs = require_slice(step_confidences, len, "step_confidences")?;
        let out = require_non_null_mut(out_stop, "out_stop")?;
        *out = h.inner.should_stop_drafting(confs);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_verify_scheduler_choose_len(
    handle: *const SynopNnVerifySchedulerHandle,
    step_confidences: *const f32,
    len: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let confs = require_slice(step_confidences, len, "step_confidences")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.choose_verify_length(confs);
        Ok(())
    })
}

/// Computes NAVER AI Lab DLoop stage confidence over drafted token probabilities `probs[0..count]`.
/// `metric_tag`: `0 = SumLogProb`, `1 = MeanLogProb`, `2 = ProductProb`.
#[no_mangle]
pub extern "C" fn synop_nn_dloop_stage_confidence(
    probs: *const f32,
    count: usize,
    metric_tag: u32,
    out_score: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        if probs.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: probs".to_string()));
        }
        let out_ref = require_non_null_mut(out_score, "out_score")?;
        let metric = match metric_tag {
            SYNOP_NN_DLOOP_SUM_LOG_PROB => DLoopConfidenceMetric::SumLogProb,
            SYNOP_NN_DLOOP_MEAN_LOG_PROB => DLoopConfidenceMetric::MeanLogProb,
            SYNOP_NN_DLOOP_PRODUCT_PROB => DLoopConfidenceMetric::ProductProb,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "unknown DLoopConfidenceMetric tag {other} (expected 0=SumLogProb, 1=MeanLogProb, 2=ProductProb)"
                    ),
                ));
            }
        };
        let probs_s = require_slice(probs, count, "probs")?;
        for (i, &p) in probs_s.iter().enumerate() {
            if !p.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    format!("dloop_stage_confidence: non-finite probability at index {i}"),
                ));
            }
        }
        let score = rust_dloop_stage_confidence(probs_s, metric).map_err(map_compute_err)?;
        *out_ref = score;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firewall::SYNOP_OK;
    use core::ptr;

    #[test]
    fn dloop_stage_confidence_metrics_and_validation() {
        let mut score = 0.0f32;
        assert_eq!(
            synop_nn_dloop_stage_confidence(ptr::null(), 3, SYNOP_NN_DLOOP_SUM_LOG_PROB, &mut score),
            SYNOP_ERR_NULL_POINTER
        );
        let probs = [0.9f32, 0.8f32, 0.5f32];
        assert_eq!(
            synop_nn_dloop_stage_confidence(
                probs.as_ptr(),
                probs.len(),
                SYNOP_NN_DLOOP_SUM_LOG_PROB,
                ptr::null_mut(),
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_nn_dloop_stage_confidence(probs.as_ptr(), probs.len(), 99, &mut score),
            SYNOP_ERR_INVALID_ARG
        );
        assert_eq!(
            synop_nn_dloop_stage_confidence(probs.as_ptr(), 0, SYNOP_NN_DLOOP_SUM_LOG_PROB, &mut score),
            SYNOP_ERR_INVALID_ARG
        );
        let nan_probs = [0.9f32, f32::NAN];
        assert_eq!(
            synop_nn_dloop_stage_confidence(
                nan_probs.as_ptr(),
                nan_probs.len(),
                SYNOP_NN_DLOOP_SUM_LOG_PROB,
                &mut score,
            ),
            SYNOP_ERR_NON_FINITE
        );
        let neg_probs = [0.9f32, -0.1f32];
        assert_eq!(
            synop_nn_dloop_stage_confidence(
                neg_probs.as_ptr(),
                neg_probs.len(),
                SYNOP_NN_DLOOP_PRODUCT_PROB,
                &mut score,
            ),
            SYNOP_ERR_INVALID_ARG
        );

        let expected_sum = (0.9f64.ln() + 0.8f64.ln() + 0.5f64.ln()) as f32;
        let expected_mean = expected_sum / 3.0;
        let expected_prod = (0.9f64 * 0.8f64 * 0.5f64) as f32;

        assert_eq!(
            synop_nn_dloop_stage_confidence(
                probs.as_ptr(),
                probs.len(),
                SYNOP_NN_DLOOP_SUM_LOG_PROB,
                &mut score,
            ),
            SYNOP_OK
        );
        assert!((score - expected_sum).abs() < 1e-6);

        assert_eq!(
            synop_nn_dloop_stage_confidence(
                probs.as_ptr(),
                probs.len(),
                SYNOP_NN_DLOOP_MEAN_LOG_PROB,
                &mut score,
            ),
            SYNOP_OK
        );
        assert!((score - expected_mean).abs() < 1e-6);

        assert_eq!(
            synop_nn_dloop_stage_confidence(
                probs.as_ptr(),
                probs.len(),
                SYNOP_NN_DLOOP_PRODUCT_PROB,
                &mut score,
            ),
            SYNOP_OK
        );
        assert!((score - expected_prod).abs() < 1e-6);
    }
}

