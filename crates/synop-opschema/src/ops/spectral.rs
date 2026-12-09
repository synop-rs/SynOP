//! Module `024`: Spectral Operators (`FFT`/`IFFT`/`RFFT`/`IRFFT`, `STFT`, `FNO` mode truncation,
//! Wirtinger complex adjoints).

use core::num::NonZeroU32;
use synop_dtype::ScalarDType;

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::handles::SymDim;
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::FiveAxisNumericPolicy;

/// Domain 11 (`SPECTRAL`: `0x0A00..=0x0AFF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const FFT_ND: OpCode = OpCode(0x0A00);
    pub const IFFT_ND: OpCode = OpCode(0x0A01);
    pub const RFFT_ND: OpCode = OpCode(0x0A02);
    pub const IRFFT_ND: OpCode = OpCode(0x0A03);
    pub const STFT: OpCode = OpCode(0x0A04);
    pub const FNO_SPECTRAL_CONV: OpCode = OpCode(0x0A05);
    pub const MFCC_EXTRACT: OpCode = OpCode(0x0A06);
    pub const GRIFFIN_LIM: OpCode = OpCode(0x0A07);
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SpectralOpKind {
    FftNd = 0,
    IfftNd = 1,
    RfftNd = 2,
    IrfftNd = 3,
    Stft = 4,
    FnoSpectralConv = 5,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FftNormMode {
    Backward = 0,
    Forward = 1,
    Ortho = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct FftAxes {
    pub axes: [i8; 4],
    pub count: u8,
    pub _pad: [u8; 3],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct FftNdAttrs {
    pub kind: SpectralOpKind,
    pub norm: FftNormMode,
    pub axes: FftAxes,
    pub sizes: [Option<NonZeroU32>; 4],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct StftAttrs {
    pub n_fft: u32,
    pub hop_length: u32,
    pub win_length: u32,
    pub center: bool,
    pub onesided: bool,
    pub norm: FftNormMode,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct FnoModeTruncation {
    pub modes: [u32; 3],
    pub spatial_dims: u8,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum WirtingerAdjointKind {
    Conjugate = 0,
    Holomorphic = 1,
    RealProjection = 2,
}

pub struct SpectralMetaRule;

impl SpectralMetaRule {
    /// RFFT: real input `[..., N]` -> complex half-spectrum `[..., N/2 + 1]` (`C64`/`C128`).
    /// C2C FFT: preserves shape and promotes real/F32->C64 or F64->C128.
    pub fn infer_fft(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let r = x.shape.rank() as usize;
        if r == 0 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let dt = x.as_dense_dtype().ok_or(OpSchemaError::UnsupportedDType {
            opcode: ctx.opcode,
            format: x.format,
        })?;
        let ax = x.shape.normalize_axis(ctx.attr_i64_or("axis", -1)? as i32)?;
        let mut dims = x.shape.dims;
        let out_dt = match ctx.opcode {
            opcodes::RFFT_ND => {
                let half = ctx.resolver.floor_div(dims[ax], SymDim::concrete(2)?)?;
                dims[ax] = ctx.resolver.add(half, SymDim::ONE)?;
                match dt {
                    ScalarDType::F64 => ScalarDType::C128,
                    _ => ScalarDType::C64,
                }
            }
            opcodes::IRFFT_ND => {
                let target_n = if let Ok(n) = ctx.attr_i64("n") {
                    SymDim::concrete(n)?
                } else {
                    let m1 = ctx.resolver.sub(dims[ax], SymDim::ONE)?;
                    ctx.resolver.mul(m1, SymDim::concrete(2)?)?
                };
                dims[ax] = target_n;
                match dt {
                    ScalarDType::C128 | ScalarDType::F64 => ScalarDType::F64,
                    _ => ScalarDType::F32,
                }
            }
            _ => match dt {
                ScalarDType::F64 | ScalarDType::C128 => ScalarDType::C128,
                _ => ScalarDType::C64,
            },
        };
        let out_shape = TensorShapeSpec::from_slice(&dims[..r])?;
        ctx.push_output(TensorMetaSpec::dense(
            out_shape,
            out_dt,
            LayoutContract::Contiguous,
        ))
    }

    /// 2D FNO spectral convolution: preserves `[B, C_out, H, W]` spatial grid in real precision.
    pub fn infer_fno_spectral_conv(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let w = *ctx.input(1)?;
        if x.shape.rank() != 4 || w.shape.rank() != 4 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 4,
                actual: x.shape.rank(),
            });
        }
        let out_shape = TensorShapeSpec::from_slice(&[
            x.shape.dims[0],
            w.shape.dims[1],
            x.shape.dims[2],
            x.shape.dims[3],
        ])?;
        ctx.push_output(TensorMetaSpec::new(out_shape, x.format, LayoutContract::Contiguous))
    }

    /// Audio spectral frontend (`STFT` / `MFCC_EXTRACT` / `GRIFFIN_LIM`): emits dense F32 output.
    pub fn infer_audio_spectral(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        ctx.push_output(TensorMetaSpec::dense(
            x.shape,
            ScalarDType::F32,
            LayoutContract::Contiguous,
        ))
    }
}

impl OpMeta for SpectralMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::FFT_ND;
    const FLAGS: OpFlags = OpFlags::PURE.union(OpFlags::LAYOUT_CONTIGUOUS);
    const LAYOUT: LayoutContract = LayoutContract::Contiguous;
    const ADJOINT: AdjointPolicy = AdjointPolicy::ElementwiseWirtinger;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::SPECTRAL_COMPLEX;
    const FEATURE_GATES: FeatureGateMask =
        FeatureGateMask::OPS_SPECTRAL.union(FeatureGateMask::DTYPE_COMPLEX);

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        Self::infer_fft(ctx)
    }
}
