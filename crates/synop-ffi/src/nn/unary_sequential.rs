use core::ptr::NonNull;
use std::sync::Arc;
use synop_compute::InterpolateMode;
use synop_nn::{
    Activation, AdaptiveAvgPool2d, AvgPool2d, BatchNorm1d, BatchNorm2d, Conv1d, Conv2d, Conv3d,
    ConvTranspose2d, DeformConv2d, DropPath, Dropout, Dropout2d, Flatten, GroupNorm,
    InstanceNorm2d, LayerNorm, Linear, MaxPool2d, Module, PReLU, Pad2d, PixelShuffle,
    PixelUnshuffle, PortCrossFusionBlock, PortModule, ResidualBlock, RmsNorm, RunningNormStats,
    Sequential, SpectralConv1d, SplitMix64, SsmBlock, TensorPacket, UnaryModule,
    UnaryPortAdapter, Upsample2d,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard,
    map_compute_err, require_non_null, require_non_null_mut,
};

use super::handles::{
    SynopNnPortFusionHandle, SynopNnRunningNormStatsHandle, SynopNnSequentialHandle,
    SynopNnUnaryModuleHandle,
};
use super::types::write_optional_tensor;

// --- Dyn-compatible `UnaryModule` factories + `Sequential` ---

#[no_mangle]
pub extern "C" fn synop_nn_unary_forward(
    handle: *const SynopNnUnaryModuleHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_param_count(
    handle: *const SynopNnUnaryModuleHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.param_refs().len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_linear(
    in_features: usize,
    out_features: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = if bias {
            Linear::new_with_bias(&ctx, in_features, out_features, &mut rng)
        } else {
            Linear::new(&ctx, in_features, out_features, &mut rng)
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(lin));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_rmsnorm(
    d_model: usize,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let rn = RmsNorm::new(&ctx, d_model, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(rn));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_layernorm(
    normalized_shape: usize,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let ln = LayerNorm::new(&ctx, normalized_shape, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(ln));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_groupnorm(
    num_groups: usize,
    num_channels: usize,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let gn =
            GroupNorm::new(&ctx, num_groups, num_channels, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(gn));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_batchnorm1d(
    num_features: usize,
    momentum: f32,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let bn = BatchNorm1d::new(&ctx, num_features, momentum, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(bn));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_batchnorm2d(
    num_features: usize,
    momentum: f32,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let bn = BatchNorm2d::new(&ctx, num_features, momentum, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(bn));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_instancenorm2d(
    num_features: usize,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let inst = InstanceNorm2d::new(&ctx, num_features, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(inst));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_unary_conv1d(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let c = Conv1d::new(
            &ctx,
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_unary_conv2d(
    in_channels: usize,
    out_channels: usize,
    k_h: usize,
    k_w: usize,
    s_h: usize,
    s_w: usize,
    p_h: usize,
    p_w: usize,
    d_h: usize,
    d_w: usize,
    groups: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let c = Conv2d::new(
            &ctx,
            in_channels,
            out_channels,
            [k_h, k_w],
            [s_h, s_w],
            [p_h, p_w],
            [d_h, d_w],
            groups,
            bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_unary_conv3d(
    in_channels: usize,
    out_channels: usize,
    k_d: usize,
    k_h: usize,
    k_w: usize,
    s_d: usize,
    s_h: usize,
    s_w: usize,
    p_d: usize,
    p_h: usize,
    p_w: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let c = Conv3d::new(
            &ctx,
            in_channels,
            out_channels,
            [k_d, k_h, k_w],
            [s_d, s_h, s_w],
            [p_d, p_h, p_w],
            bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_unary_conv_transpose2d(
    in_channels: usize,
    out_channels: usize,
    k_h: usize,
    k_w: usize,
    s_h: usize,
    s_w: usize,
    p_h: usize,
    p_w: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let c = ConvTranspose2d::new(
            &ctx,
            in_channels,
            out_channels,
            [k_h, k_w],
            [s_h, s_w],
            [p_h, p_w],
            bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_max_pool2d(
    k_h: usize,
    k_w: usize,
    s_h: usize,
    s_w: usize,
    p_h: usize,
    p_w: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot =
            SynopNnUnaryModuleHandle::into_raw(Box::new(MaxPool2d::new([k_h, k_w], [s_h, s_w], [p_h, p_w])));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_avg_pool2d(
    k_h: usize,
    k_w: usize,
    s_h: usize,
    s_w: usize,
    p_h: usize,
    p_w: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot =
            SynopNnUnaryModuleHandle::into_raw(Box::new(AvgPool2d::new([k_h, k_w], [s_h, s_w], [p_h, p_w])));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_adaptive_avg_pool2d(
    out_h: usize,
    out_w: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(AdaptiveAvgPool2d::new([out_h, out_w])));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_upsample2d(
    out_h: usize,
    out_w: usize,
    mode_tag: u32,
    align_corners: bool,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mode = match mode_tag {
            0 => InterpolateMode::Nearest,
            1 => InterpolateMode::Bilinear,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown Upsample2d mode tag {mode_tag}"),
                ))
            }
        };
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(Upsample2d::new(
            [out_h, out_w],
            mode,
            align_corners,
        )));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_pixel_shuffle(
    upscale_factor: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(PixelShuffle::new(upscale_factor)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_pixel_unshuffle(
    downscale_factor: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot =
            SynopNnUnaryModuleHandle::into_raw(Box::new(PixelUnshuffle::new(downscale_factor)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_pad2d(
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
    mode_tag: u32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let p = [left, right, top, bottom];
        let pad = match mode_tag {
            0 => Pad2d::zero(p),
            1 => Pad2d::reflection(p),
            2 => Pad2d::replication(p),
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown Pad2d mode tag {mode_tag}"),
                ))
            }
        };
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(pad));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_dropout(
    p: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(Dropout::new(p)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_dropout2d(
    p: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(Dropout2d::new(p)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_drop_path(
    drop_prob: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(DropPath::new(drop_prob)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_prelu(
    num_parameters: usize,
    init: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let pr = PReLU::new(&ctx, num_parameters, init).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(pr));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_flatten(
    start_dim: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(Flatten::new(start_dim)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_activation(
    act_tag: u32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let act = match act_tag {
            0 => Activation::relu(),
            1 => Activation::gelu(),
            2 => Activation::silu(),
            3 => Activation::sigmoid(),
            4 => Activation::tanh(),
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown Activation tag {act_tag}"),
                ))
            }
        };
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(act));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_residual_block(
    dim: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = Linear::new(&ctx, dim, dim, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(ResidualBlock::new(lin)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_ssm_block(
    d_model: usize,
    d_state: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let ssm = SsmBlock::new(&ctx, d_model, d_state, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(ssm));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_unary_deform_conv2d(
    in_channels: usize,
    out_channels: usize,
    k_h: usize,
    k_w: usize,
    s_h: usize,
    s_w: usize,
    p_h: usize,
    p_w: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let dc = DeformConv2d::new(
            &ctx,
            in_channels,
            out_channels,
            [k_h, k_w],
            [s_h, s_w],
            [p_h, p_w],
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(dc));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_spectral_conv1d(
    in_channels: usize,
    out_channels: usize,
    modes: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let sc = SpectralConv1d::new(&ctx, in_channels, out_channels, modes, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(sc));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sequential_new(
    out_handle: *mut *mut SynopNnSequentialHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnSequentialHandle::into_raw(Sequential::new(Vec::new()));
        Ok(())
    })
}

/// Transfers ownership of `*layer_inout` into `seq` and zeroes `*layer_inout` to prevent double-free.
#[no_mangle]
pub extern "C" fn synop_nn_sequential_push(
    seq: *mut SynopNnSequentialHandle,
    layer_inout: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null_mut(seq, "seq")?;
        let slot = require_non_null_mut(layer_inout, "layer_inout")?;
        let nn = NonNull::new(*slot)
            .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, "null layer handle".to_string()))?;
        *slot = core::ptr::null_mut();
        // SAFETY: `nn` was created by `SynopNnUnaryModuleHandle::into_raw` and caller transferred ownership.
        let boxed = unsafe { Box::from_raw(nn.as_ptr()) };
        s.inner.layers.push(boxed.inner);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sequential_len(
    seq: *const SynopNnSequentialHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(seq, "seq")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = s.inner.layers.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sequential_param_count(
    seq: *const SynopNnSequentialHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(seq, "seq")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = s.inner.param_refs().len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sequential_forward(
    seq: *const SynopNnSequentialHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(seq, "seq")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = s
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_running_norm_stats_new(
    num_features: usize,
    out_handle: *mut *mut SynopNnRunningNormStatsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let stats = RunningNormStats::new(&ctx, num_features).map_err(map_compute_err)?;
        *out_slot = SynopNnRunningNormStatsHandle::into_raw(stats);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_running_norm_stats_tensors(
    handle: *const SynopNnRunningNormStatsHandle,
    out_mean: *mut *mut SynopTensorHandle,
    out_var: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_optional_tensor(out_mean, h.inner.running_mean.clone());
        write_optional_tensor(out_var, h.inner.running_var.clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_port_fusion_new(
    d_hidden: usize,
    d_cond: usize,
    d_out: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnPortFusionHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let h_proj = Linear::new(&ctx, d_hidden, d_out, &mut rng).map_err(map_compute_err)?;
        let c_proj = Linear::new(&ctx, d_cond, d_out, &mut rng).map_err(map_compute_err)?;
        let o_proj = Linear::new(&ctx, d_out, d_out, &mut rng).map_err(map_compute_err)?;
        let blk = PortCrossFusionBlock::new(
            h_proj,
            c_proj,
            o_proj,
            TensorPacket::PORT_HIDDEN,
            TensorPacket::PORT_COND,
            TensorPacket::PORT_OUTPUT,
        );
        *out_slot = SynopNnPortFusionHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_port_fusion_forward(
    handle: *const SynopNnPortFusionHandle,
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
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, hh.as_dense().clone());
        pkt.insert(TensorPacket::PORT_COND, hc.as_dense().clone());
        let out = h.inner.forward_ports(&ctx, &pkt).map_err(map_compute_err)?;
        let y = out.get(TensorPacket::PORT_OUTPUT).ok_or_else(|| {
            (
                SYNOP_ERR_COMPUTE,
                "PortCrossFusionBlock missing output port".to_string(),
            )
        })?;
        *out_slot = SynopTensorHandle::into_raw(y.clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_port_adapter_apply(
    in_features: usize,
    out_features: usize,
    seed: u64,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = Arc::new(
            Linear::new(&ctx, in_features, out_features, &mut rng).map_err(map_compute_err)?,
        );
        let adapter = UnaryPortAdapter::new(lin);
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_INPUT, hx.as_dense().clone());
        let out = adapter.forward_ports(&ctx, &pkt).map_err(map_compute_err)?;
        let y = out.get(TensorPacket::PORT_OUTPUT).ok_or_else(|| {
            (
                SYNOP_ERR_COMPUTE,
                "UnaryPortAdapter missing output port".to_string(),
            )
        })?;
        *out_slot = SynopTensorHandle::into_raw(y.clone());
        Ok(())
    })
}

