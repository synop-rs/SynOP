//! # `synop-dtype`
//!
//! SynOP v1.3 `#![no_std]` leaf crate with zero external dependencies and zero `libm`.
//!
//! Implements the 9 atomic modules (`001`–`009`, 81 concrete types):
//! - [`format`] (`001`): 8B `StorageFormat`, 25-variant `ScalarDType`, 4B `CompactFloatSpec`, C99 ABI tags, `AccumulationPolicyTable`.
//! - [`softfloat`] (`002`): 10-attribute pure-integer `FloatSpec`, `GenericSoftFloatEngine`, `Philox4x32`.
//! - [`scalar`] (`003`): `ScalarCodec`, `ComplexScalar`, `F16`, `BF16`, `TF32`, `Complex64`, `Complex128`.
//! - [`fp8`] (`004`): `Fp8Codec` with branchless 8-lane SWAR NaN checks and all 9 FP8 wrapper types.
//! - [`bitpacked`] (`005`): 64-bit `BitPackedWord`, `ActiveBitIter`, `BitPackedSliceCodec`, zero-`libm` surrogate gradients.
//! - [`quant`] (`006`–`009`): 17 `QuantScheme`s, `BlockAlignmentGuard`, 7 anti-`E0793` GGUF codecs, OCP MX / NVFP4 / `PackedSubByte`, NF4 / AWQ / GPTQ / BitNet1.58, `QuantBlockRegistry`, and `QuantizedDotF32`.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(any(test, feature = "std"))]
extern crate std;

pub mod bitpacked;
pub mod fast_convert;
pub mod finite;
pub mod format;
pub mod fp8;
pub mod mutability;
pub mod quad_and_element;
pub mod quant;
pub mod rng;
pub mod scalar;
pub mod softfloat;
pub mod turboquant;

pub use bitpacked::{
    ActiveBitIter, BitPackError, BitPackedSliceCodec, BitPackedWord, SurrogateEvaluator,
    SurrogateKind, SurrogateParams,
};
pub use fast_convert::{
    bf16_bits_to_f32_fast, bf16_slice_to_f32, e4m3fn_slice_to_f32, e5m2_slice_to_f32,
    f16_bits_to_f32_fast, f16_slice_to_f32, f32_slice_to_bf16_rne, f32_slice_to_e4m3fn_rne,
    f32_slice_to_e5m2_rne, f32_slice_to_f16_rne, f32_slice_to_f64, f32_slice_to_i8_sym,
    f32_to_bf16_rne_fast, f32_to_e4m3fn_rne_fast, f32_to_f16_rne_fast, f64_slice_to_f32,
    i8_slice_to_f32_sym,
};
pub use finite::{
    validate_dense_bytes, validate_mask_safe_dense_bytes, validate_slice_f32, validate_slice_f64,
    validate_storage_bytes, DomainScalarError, FiniteBF16, FiniteComplex, FiniteComplex128,
    FiniteComplex64, FiniteF16, FiniteF32, FiniteF64, FiniteF8E3M4, FiniteF8E4M3,
    FiniteF8E4M3B11FNUZ, FiniteF8E4M3FN, FiniteF8E4M3FNUZ, FiniteF8E5M2, FiniteF8E5M2FNUZ,
    FiniteF8E5M3FNU, FiniteF8E8M0FNU, FiniteScalar, FiniteTF32, LogProbF32, NonFiniteError,
    NonNegativeF32, PositiveF32, UnitIntervalF32,
};
pub use format::{
    AccumulationPolicyTable, CastKind, CompactFloatSpec, CustomQuantId, DTypeCategory,
    DTypeFormatError, ScalarDType, StorageFormat, SynopDTypeTag, SynopStorageFormatTag,
};
pub use fp8::{
    F8E3M4, F8E4M3, F8E4M3B11FNUZ, F8E4M3FN, F8E4M3FNUZ, F8E5M2, F8E5M2FNUZ, F8E5M3FNU, F8E8M0FNU,
    Fp8Codec,
};
pub use mutability::{Access, AccessMode, Immutable, MutKey, MutabilityError, Mutable};
pub use quad_and_element::{
    cast_dense_bytes, read_dense_elem_c128, write_dense_elem_c128, Complex256, Complex32, QInt32,
    QInt8, QUInt8, ScalarElement, F128,
};
#[cfg(any(test, feature = "std"))]
pub use quant::{CustomQuantEntry, CustomQuantRegistry};
pub use quant::{
    decode_fp4_e2m1_x2, encode_fp4_e2m1_x2, AmaxComputeAlgo, AwqInt4Codec, BitNet158Codec,
    BlockAlignmentGuard, BnbFp4Codec, DelayedAmaxCalculator, GgufBlockCodec, GgufCodecError,
    GgufIq1SCodec, GgufIq2XxsBlock, GgufIq3XxsCodec, GgufIq4NlBlock, GgufIq4XsCodec,
    GgufQ2KCodec, GgufQ3KCodec, GgufQ4KBlock, GgufQ4_0Block, GgufQ4_1Codec, GgufQ5KBlock,
    GgufQ6KBlock, GgufQ8_0Block, GgufScaleUnpacker, GptqInt4Codec, HqqInt2Codec, HqqInt4Codec,
    MicroscalingBlockView, MicroscalingError, Mxfp4Codec, Mxfp6E2M3Codec, Mxfp6E3M2Codec,
    Mxfp8E4M3Codec, Mxfp8E5M2Codec, Nf4DoubleQuantCodec, Nvfp4TwoLevelCodec, PackedSubByteCodec,
    QuantBlockRegistry, QuantBlockSpec, QuantCodecError, QuantCodecPair, QuantScheme,
    QuantSpecError, QuantizedDotF32, ScaleGranularity, ScaleStorageMode, SliceAlignmentVerdict,
    SliceFallbackPolicy,
};
pub use rng::{fnv1a_64, fnv1a_64_update, PhiloxRng, RngDomain};
pub use scalar::{Complex128, Complex64, ComplexScalar, ScalarCastError, ScalarCodec, BF16, F16, TF32};
pub use softfloat::{
    FloatSpec, FloatSpecLimits, GenericSoftFloatEngine, NanEncoding, OverflowPolicy, Philox4x32,
    PhiloxKey, RoundingMode, SoftFloatError, ZeroPolicy,
};
#[cfg(any(test, feature = "std"))]
pub use turboquant::owned::{TurboQuantCodec, TurboQuantVector};
pub use turboquant::{
    dequantize_mse_into, qjl_residual_inner_product, qjl_sketch_residual_into, quantize_mse_into,
    rht_forward_inplace, rht_inverse_inplace, sqrt_f64_no_libm, TurboQuantBits, TurboQuantError,
    LLOYD_MAX_2BIT, LLOYD_MAX_3BIT, LLOYD_MAX_4BIT, SQRT_PI_OVER_2,
};
