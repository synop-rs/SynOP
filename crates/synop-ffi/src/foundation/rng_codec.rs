use core::ptr::NonNull;

use synop_dtype::{
    PhiloxKey, PhiloxRng, RngDomain,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::types::{
    SynopDTypeCodecCatalog, SynopPhiloxRngHandle, SynopRngDomains, val_err,
};

/// Creates an opaque stateful `SynopPhiloxRngHandle` from `(seed, domain)`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_new(
    seed: u64,
    domain: u64,
    out_handle: *mut *mut SynopPhiloxRngHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let rng = PhiloxRng::from_seed(seed, domain);
        *out_slot = SynopPhiloxRngHandle::into_raw(rng);
        Ok(())
    })
}

/// Forks an independent child `SynopPhiloxRngHandle` using full 10-round Philox key folding.
#[no_mangle]
pub extern "C" fn synop_philox_rng_fork(
    handle: *const SynopPhiloxRngHandle,
    sub_tag: u64,
    out_handle: *mut *mut SynopPhiloxRngHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopPhiloxRngHandle::into_raw(h.inner.fork(sub_tag));
        Ok(())
    })
}

/// Frees a `SynopPhiloxRngHandle` allocated by `synop_philox_rng_new`/`fork` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_philox_rng_free(handle: *mut SynopPhiloxRngHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopPhiloxRngHandle::into_raw` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Draws the next uniform `u32` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_u32(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_u32();
        Ok(())
    })
}

/// Draws the next uniform `u64` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_u64(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_u64();
        Ok(())
    })
}

/// Draws a 24-bit half-open `[0.0, 1.0)` `f32` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_unit_f32(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_unit_f32();
        Ok(())
    })
}

/// Draws a 24-bit strict open `(0.0, 1.0)` `f32` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_open01_f32(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_open01_f32();
        Ok(())
    })
}

/// Draws a full 53-bit half-open `[0.0, 1.0)` `f64` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_unit_f64(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_unit_f64();
        Ok(())
    })
}

/// Draws a full 53-bit strict open `(0.0, 1.0)` `f64` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_open01_f64(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_open01_f64();
        Ok(())
    })
}

/// Draws an unbiased Rademacher `{-1.0, +1.0}` `f64` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_rademacher_f64(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_rademacher_f64();
        Ok(())
    })
}

/// Draws an unbiased Lemire-bounded `u32` in `[0, bound)`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_bounded_u32(
    handle: *mut SynopPhiloxRngHandle,
    bound: u32,
    out: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_bounded_u32(bound);
        Ok(())
    })
}

/// Draws an unbiased Lemire-bounded `u64` in `[0, bound)`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_bounded_u64(
    handle: *mut SynopPhiloxRngHandle,
    bound: u64,
    out: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_bounded_u64(bound);
        Ok(())
    })
}

/// Fills `out[0..count]` with half-open `[0.0, 1.0)` uniform `f32` samples.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_uniform_f32_fill(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f32,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dst = require_slice_mut(out, count, "out")?;
        for slot in dst.iter_mut() {
            *slot = h.inner.next_unit_f32();
        }
        Ok(())
    })
}

/// Fills `out[0..count]` with standard normal `N(0, 1)` `f32` samples via Box-Muller.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_normal_f32_fill(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f32,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dst = require_slice_mut(out, count, "out")?;
        let mut i = 0usize;
        while i < count {
            let u1 = h.inner.next_open01_f32();
            let u2 = h.inner.next_unit_f32();
            let r = (-2.0f32 * u1.ln()).sqrt();
            let theta = 2.0f32 * core::f32::consts::PI * u2;
            dst[i] = r * theta.cos();
            i += 1;
            if i < count {
                dst[i] = r * theta.sin();
                i += 1;
            }
        }
        Ok(())
    })
}

/// Writes an unbiased Fisher-Yates permutation of `0..n` into `out[0..n]`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_shuffle_indices(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut u32,
    n: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dst = require_slice_mut(out, n, "out")?;
        let mut idx: Vec<usize> = (0..n).collect();
        h.inner.shuffle(&mut idx);
        for (i, out_slot) in idx.into_iter().zip(dst.iter_mut()) {
            *out_slot = i as u32;
        }
        Ok(())
    })
}

/// Populates `SynopRngDomains` with all 13 canonical 64-bit `RngDomain` tags.
#[no_mangle]
pub extern "C" fn synop_dtype_rng_domains(out: *mut SynopRngDomains) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = SynopRngDomains {
            weight_init: RngDomain::WEIGHT_INIT,
            dropout: RngDomain::DROPOUT,
            diffusion_init: RngDomain::DIFFUSION_INIT,
            diffusion_step: RngDomain::DIFFUSION_STEP,
            diffusion_timestep: RngDomain::DIFFUSION_TIMESTEP,
            dlm_corrupt: RngDomain::DLM_CORRUPT,
            dlm_sample: RngDomain::DLM_SAMPLE,
            dlm_remask: RngDomain::DLM_REMASK,
            token_sample: RngDomain::TOKEN_SAMPLE,
            spec_verify: RngDomain::SPEC_VERIFY,
            data_shuffle: RngDomain::DATA_SHUFFLE,
            sketch_linalg: RngDomain::SKETCH_LINALG,
            telemetry: RngDomain::TELEMETRY,
        };
        Ok(())
    })
}

/// Runtime catalog & compile-time type-coverage witness anchoring ALL 112 `synop-dtype` `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_dtype_codec_catalog(out: *mut SynopDTypeCodecCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let _witness: Option<(
            synop_dtype::ActiveBitIter,
            synop_dtype::AwqInt4Codec,
            synop_dtype::BF16,
            synop_dtype::BitNet158Codec,
            synop_dtype::BitPackError,
            synop_dtype::BnbFp4Codec,
            synop_dtype::CastKind,
            synop_dtype::CompactFloatSpec,
            synop_dtype::CustomQuantEntry,
            synop_dtype::DTypeFormatError,
            synop_dtype::F128,
            synop_dtype::F16,
            synop_dtype::F8E3M4,
            synop_dtype::F8E4M3,
            synop_dtype::F8E4M3B11FNUZ,
            synop_dtype::F8E4M3FN,
            synop_dtype::F8E4M3FNUZ,
            synop_dtype::F8E5M2,
            synop_dtype::F8E5M2FNUZ,
            synop_dtype::F8E5M3FNU,
            synop_dtype::F8E8M0FNU,
            synop_dtype::DomainScalarError,
            synop_dtype::FiniteF32,
            synop_dtype::FiniteF64,
            synop_dtype::LogProbF32,
            synop_dtype::NonNegativeF32,
            synop_dtype::PositiveF32,
            synop_dtype::UnitIntervalF32,
            synop_dtype::GgufCodecError,
            synop_dtype::GgufIq1SCodec,
            synop_dtype::GgufIq3XxsCodec,
            synop_dtype::GgufIq4XsCodec,
            synop_dtype::GgufQ2KCodec,
            synop_dtype::GgufQ3KCodec,
            synop_dtype::GgufQ4_1Codec,
            synop_dtype::GgufScaleUnpacker,
            synop_dtype::GptqInt4Codec,
            synop_dtype::HqqInt2Codec,
            synop_dtype::HqqInt4Codec,
            synop_dtype::MicroscalingBlockView<'static>,
            synop_dtype::MicroscalingError,
            synop_dtype::Mxfp4Codec,
            synop_dtype::Mxfp6E2M3Codec,
            synop_dtype::Mxfp6E3M2Codec,
            synop_dtype::Mxfp8E4M3Codec,
            synop_dtype::Mxfp8E5M2Codec,
            synop_dtype::NanEncoding,
            synop_dtype::Nf4DoubleQuantCodec,
            synop_dtype::NonFiniteError,
            synop_dtype::Nvfp4TwoLevelCodec,
            synop_dtype::OverflowPolicy,
            synop_dtype::PackedSubByteCodec,
            synop_dtype::PhiloxKey,
            synop_dtype::QInt32,
            synop_dtype::QInt8,
            synop_dtype::QUInt8,
            synop_dtype::QuantCodecError,
            synop_dtype::QuantSpecError,
            synop_dtype::QuantizedDotF32,
            synop_dtype::ScalarCastError,
            synop_dtype::ScaleGranularity,
            synop_dtype::ScaleStorageMode,
            synop_dtype::SoftFloatError,
            synop_dtype::TF32,
            synop_dtype::ZeroPolicy,
            &'static dyn synop_dtype::QuantCodecPair,
        )> = None;
        let _fn_witness: (
            fn(&[f32]) -> Result<(), (usize, synop_dtype::NonFiniteError)>,
            fn(&[f64]) -> Result<(), (usize, synop_dtype::NonFiniteError)>,
            fn(u64, u64) -> PhiloxKey,
        ) = (
            synop_dtype::validate_slice_f32,
            synop_dtype::validate_slice_f64,
            PhiloxKey::from_seed_domain,
        );
        fn _assert_dtype_traits<
            A: synop_dtype::ScalarCodec,
            B: synop_dtype::ComplexScalar,
            C: synop_dtype::ScalarElement,
            D: synop_dtype::GgufBlockCodec,
            E: synop_dtype::Fp8Codec,
        >() {
        }
        let _assert_fn: fn() = _assert_dtype_traits::<
            f32,
            synop_dtype::Complex64,
            f32,
            synop_dtype::GgufQ4_0Block,
            synop_dtype::F8E4M3FN,
        >;
        *out_ref = SynopDTypeCodecCatalog {
            complex32_bytes: core::mem::size_of::<synop_dtype::Complex32>() as u32,
            complex64_bytes: core::mem::size_of::<synop_dtype::Complex64>() as u32,
            complex128_bytes: core::mem::size_of::<synop_dtype::Complex128>() as u32,
            complex256_bytes: core::mem::size_of::<synop_dtype::Complex256>() as u32,
            gguf_q4_0_block_bytes: core::mem::size_of::<synop_dtype::GgufQ4_0Block>() as u32,
            gguf_q8_0_block_bytes: core::mem::size_of::<synop_dtype::GgufQ8_0Block>() as u32,
            gguf_q4_k_block_bytes: core::mem::size_of::<synop_dtype::GgufQ4KBlock>() as u32,
            gguf_q5_k_block_bytes: core::mem::size_of::<synop_dtype::GgufQ5KBlock>() as u32,
            gguf_q6_k_block_bytes: core::mem::size_of::<synop_dtype::GgufQ6KBlock>() as u32,
            gguf_iq2_xxs_block_bytes: core::mem::size_of::<synop_dtype::GgufIq2XxsBlock>() as u32,
            gguf_iq4_nl_block_bytes: core::mem::size_of::<synop_dtype::GgufIq4NlBlock>() as u32,
            dtype_tag_bytes: core::mem::size_of::<synop_dtype::SynopDTypeTag>() as u32,
            storage_format_tag_bytes: core::mem::size_of::<synop_dtype::SynopStorageFormatTag>()
                as u32,
        };
        Ok(())
    })
}

/// Runs Stage-1 **TurboQuant_mse** (Randomized Fast Walsh-Hadamard orthogonal rotation +
/// optimal Gaussian Lloyd-Max scalar quantization + inverse rotation) over `input[0..len]`.
#[no_mangle]
pub extern "C" fn synop_dtype_turboquant_mse_roundtrip_f32(
    input: *const f32,
    len: usize,
    bits: u8,
    seed: u64,
    out_reconstructed: *mut f32,
    out_vector_norm: *mut f32,
    out_packed_bytes: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let src = require_slice(input, len, "input")?;
        let dst = require_slice_mut(out_reconstructed, len, "out_reconstructed")?;
        let tq_bits = synop_dtype::TurboQuantBits::from_u8(bits).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("TurboQuant bits must be 2, 3, or 4 (got {bits})"),
            )
        })?;
        let mut scratch_rot = vec![0.0f32; len];
        let mut scratch_idx = vec![0u8; len];
        let packed_len = tq_bits.packed_index_bytes(len);
        let mut packed = vec![0u8; packed_len];
        let norm = synop_dtype::quantize_mse_into(
            src,
            tq_bits,
            seed,
            &mut scratch_rot,
            &mut scratch_idx,
            &mut packed,
        )
        .map_err(val_err)?;
        synop_dtype::dequantize_mse_into(&packed, norm, tq_bits, seed, &mut scratch_idx, dst)
            .map_err(val_err)?;
        if let Some(ovn) = NonNull::new(out_vector_norm) {
            // SAFETY: `ovn` is non-null and writable per C API contract.
            unsafe {
                *ovn.as_ptr() = norm;
            }
        }
        if let Some(opb) = NonNull::new(out_packed_bytes) {
            // SAFETY: `opb` is non-null and writable per C API contract.
            unsafe {
                *opb.as_ptr() = packed_len + 4;
            }
        }
        Ok(())
    })
}

/// Runs 2-stage **TurboQuant_prod** (`(bits - 1)`-bit MSE + 1-bit QJL residual sketch)
/// on key vector `k[0..len]` and evaluates the unbiased inner product estimator against `q[0..len]`.
#[no_mangle]
pub extern "C" fn synop_dtype_turboquant_prod_inner_product_f32(
    q: *const f32,
    k: *const f32,
    len: usize,
    bits: u8,
    seed: u64,
    out_inner_product: *mut f32,
    out_packed_bytes: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let q_s = require_slice(q, len, "q")?;
        let k_s = require_slice(k, len, "k")?;
        let out_ip = require_non_null_mut(out_inner_product, "out_inner_product")?;
        let mse_bits = match synop_dtype::TurboQuantBits::from_u8(bits) {
            Some(synop_dtype::TurboQuantBits::Bits3) => synop_dtype::TurboQuantBits::Bits2,
            Some(synop_dtype::TurboQuantBits::Bits4) => synop_dtype::TurboQuantBits::Bits3,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("TurboQuant_prod requires total bits in {{3, 4}} (got {bits})"),
                ));
            }
        };
        let mut scratch_rot = vec![0.0f32; len];
        let mut scratch_idx = vec![0u8; len];
        let mse_packed_len = mse_bits.packed_index_bytes(len);
        let mut mse_packed = vec![0u8; mse_packed_len];
        let norm = synop_dtype::quantize_mse_into(
            k_s,
            mse_bits,
            seed,
            &mut scratch_rot,
            &mut scratch_idx,
            &mut mse_packed,
        )
        .map_err(val_err)?;
        let mut k_hat = vec![0.0f32; len];
        synop_dtype::dequantize_mse_into(
            &mse_packed,
            norm,
            mse_bits,
            seed,
            &mut scratch_idx,
            &mut k_hat,
        )
        .map_err(val_err)?;
        let mut residual = vec![0.0f32; len];
        for i in 0..len {
            residual[i] = k_s[i] - k_hat[i];
        }
        let qjl_bytes = len.div_ceil(8);
        let mut sign_bits = vec![0u8; qjl_bytes];
        let rnorm = synop_dtype::qjl_sketch_residual_into(&residual, seed, &mut sign_bits)
            .map_err(val_err)?;
        let mut base = 0.0f64;
        for (&qi, &ki) in q_s.iter().zip(k_hat.iter()) {
            base += (qi as f64) * (ki as f64);
        }
        let corr = synop_dtype::qjl_residual_inner_product(q_s, rnorm, &sign_bits, seed)
            .map_err(val_err)? as f64;
        *out_ip = (base + corr) as f32;
        if let Some(opb) = NonNull::new(out_packed_bytes) {
            // SAFETY: `opb` is non-null and writable per C API contract.
            unsafe {
                *opb.as_ptr() = mse_packed_len + qjl_bytes + 8;
            }
        }
        Ok(())
    })
}
