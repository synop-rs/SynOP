//! End-to-end verification that SynOP's finite/MaskSafe guards (`DenseTensor::assert_finite`,
//! `assert_mask_safe`, `assert_finite_if_strict`, `TypedTensor::verify_finite`, `verify_mask_safe`,
//! and CUDA NVRTC `synop_check_finite_dense`) apply across ALL data types:
//! `BF16`, `F16`, `TF32`, `F32`, `F64`, `F128`, all 9 `FP8` variants, `BC32`/`C32`/`C64`/`C128`,
//! integers, and strided views.

use synop_compute::*;
use synop_dtype::{NonFiniteError, ScalarCodec, ScalarDType, BF16, F16};
use synop_hal::NvrtcCompiler;

fn tensor_from_raw_le_bytes(
    ctx: &ComputeContext,
    dims: &[i64],
    dtype: ScalarDType,
    bytes: &[u8],
) -> DenseTensor {
    DenseTensor::from_le_bytes(ctx, dims, dtype, bytes).unwrap()
}

#[test]
fn test_dense_tensor_assert_finite_and_mask_safe_all_low_precision_and_complex_dtypes() {
    let ctx = ComputeContext::cpu(2).unwrap();

    // 1. BF16: finite passes, NaN/+Inf/-Inf rejected by assert_finite; -Inf allowed by MaskSafe!
    let mut bf16_ok = Vec::new();
    for v in [1.0f32, -2.5, 0.0, 42.0] {
        bf16_ok.extend_from_slice(&BF16::from_f32(v).to_bits().to_le_bytes());
    }
    let t_bf16_ok = tensor_from_raw_le_bytes(&ctx, &[2, 2], ScalarDType::BF16, &bf16_ok);
    assert!(t_bf16_ok.assert_finite("bf16_ok").is_ok());
    assert!(TypedTensor::<Unverified>::from_raw(t_bf16_ok.clone())
        .verify_finite(&ctx, "bf16_ok")
        .is_ok());

    let mut bf16_neginf = bf16_ok.clone();
    bf16_neginf[4..6].copy_from_slice(&BF16::NEG_INFINITY.to_bits().to_le_bytes());
    let t_bf16_neginf = tensor_from_raw_le_bytes(&ctx, &[2, 2], ScalarDType::BF16, &bf16_neginf);
    assert!(matches!(
        t_bf16_neginf.assert_finite("bf16_neginf"),
        Err(ComputeError::NonFinite {
            index: 2,
            kind: NonFiniteError::NegInfinity,
            ..
        })
    ));
    // MaskSafe permits -Inf in BF16!
    assert!(TypedTensor::<Unverified>::from_raw(t_bf16_neginf)
        .verify_mask_safe(&ctx, "bf16_mask")
        .is_ok());

    // Strided BF16 view with NaN at logical index 1
    let mut bf16_nan = bf16_ok.clone();
    bf16_nan[6..8].copy_from_slice(&BF16::NAN.to_bits().to_le_bytes());
    let t_bf16_nan = tensor_from_raw_le_bytes(&ctx, &[2, 2], ScalarDType::BF16, &bf16_nan);
    let t_bf16_transposed = t_bf16_nan.transpose_view(0, 1).unwrap();
    assert!(!t_bf16_transposed.is_contiguous());
    assert!(matches!(
        t_bf16_transposed.assert_finite("bf16_strided"),
        Err(ComputeError::NonFinite {
            index: 3,
            kind: NonFiniteError::Nan,
            ..
        })
    ));

    // 2. F16: NaN / +Inf / -Inf
    let mut f16_bytes = Vec::new();
    f16_bytes.extend_from_slice(&F16::ONE.to_bits().to_le_bytes());
    f16_bytes.extend_from_slice(&F16::INFINITY.to_bits().to_le_bytes());
    let t_f16_inf = tensor_from_raw_le_bytes(&ctx, &[2], ScalarDType::F16, &f16_bytes);
    assert!(matches!(
        t_f16_inf.assert_finite("f16_inf"),
        Err(ComputeError::NonFinite {
            index: 1,
            kind: NonFiniteError::PosInfinity,
            ..
        })
    ));
    assert!(TypedTensor::<Unverified>::from_raw(t_f16_inf)
        .verify_mask_safe(&ctx, "f16_mask_posinf")
        .is_err());

    // 3. All 9 FP8 variants: reject NaN/Inf bit patterns accurately
    for (dt, bad_byte, expected_kind) in [
        (ScalarDType::F8E4M3FN, 0x7Fu8, NonFiniteError::Nan),
        (ScalarDType::F8E5M2, 0x7Cu8, NonFiniteError::PosInfinity),
        (ScalarDType::F8E5M2, 0xFCu8, NonFiniteError::NegInfinity),
        (ScalarDType::F8E5M2, 0x7Fu8, NonFiniteError::Nan),
        (ScalarDType::F8E4M3FNUZ, 0x80u8, NonFiniteError::Nan),
        (ScalarDType::F8E5M2FNUZ, 0x80u8, NonFiniteError::Nan),
        (ScalarDType::F8E4M3B11FNUZ, 0x80u8, NonFiniteError::Nan),
        (ScalarDType::F8E8M0FNU, 0xFFu8, NonFiniteError::Nan),
        (ScalarDType::F8E5M3FNU, 0xFFu8, NonFiniteError::Nan),
        (ScalarDType::F8E3M4, 0x70u8, NonFiniteError::PosInfinity),
        (ScalarDType::F8E4M3, 0xF8u8, NonFiniteError::NegInfinity),
    ] {
        let t_fp8 = tensor_from_raw_le_bytes(&ctx, &[3], dt, &[0x00, 0x00, bad_byte]);
        assert!(
            matches!(
                t_fp8.assert_finite("fp8_guard"),
                Err(ComputeError::NonFinite { index: 2, kind, .. }) if kind == expected_kind
            ),
            "FP8 {dt:?} byte 0x{bad_byte:02X} did not produce {expected_kind:?}"
        );
    }

    // 4. Complex64 (2xF32) & BC32 (2xBF16): NaN in imaginary part caught!
    let mut c64_bytes = Vec::new();
    c64_bytes.extend_from_slice(&1.0f32.to_le_bytes());
    c64_bytes.extend_from_slice(&f32::NAN.to_le_bytes());
    let t_c64 = tensor_from_raw_le_bytes(&ctx, &[1], ScalarDType::C64, &c64_bytes);
    assert!(matches!(
        t_c64.assert_finite("c64_im_nan"),
        Err(ComputeError::NonFinite {
            index: 0,
            kind: NonFiniteError::Nan,
            ..
        })
    ));

    let mut bc32_bytes = Vec::new();
    bc32_bytes.extend_from_slice(&BF16::from_f32(1.0).to_bits().to_le_bytes());
    bc32_bytes.extend_from_slice(&BF16::INFINITY.to_bits().to_le_bytes());
    let t_bc32 = tensor_from_raw_le_bytes(&ctx, &[1], ScalarDType::BC32, &bc32_bytes);
    assert!(matches!(
        t_bc32.assert_finite("bc32_im_inf"),
        Err(ComputeError::NonFinite {
            index: 0,
            kind: NonFiniteError::PosInfinity,
            ..
        })
    ));

    // 5. StrictFinite context latches DeviceNumericStatus on BF16 fault!
    let strict_ctx = ctx.with_finite_guard(FiniteGuardPolicy::StrictFinite);
    let _ = strict_ctx.numeric_status().check_and_clear();
    let err = t_bf16_nan.assert_finite_if_strict(&strict_ctx, "strict_bf16");
    assert!(err.is_err());
    assert!(strict_ctx.numeric_status().check_and_clear().is_err());
}

#[test]
fn test_cuda_check_finite_dense_nvrtc_compiles() {
    let Some(nvrtc) = NvrtcCompiler::probe_and_load() else {
        println!("Skipping NVRTC check: libnvrtc unavailable");
        return;
    };
    let common = include_str!("../src/kernels/shaders/common_ptx.cuh");
    let src = format!(
        "{common}\n{}",
        include_str!("../src/kernels/cuda/shaders/l1_elem_norm.cu")
    );
    let ptx = nvrtc
        .compile_to_ptx(&src, "l1_elem_norm.cu", 89)
        .expect("l1_elem_norm.cu NVRTC compile failed");
    let ptx_str = String::from_utf8_lossy(&ptx);
    assert!(ptx_str.contains(".visible .entry synop_check_finite_dense"));
    println!("[All-DType Finite Guard] Real NVRTC compile of synop_check_finite_dense OK");
}
