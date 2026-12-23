//! Module `016`: Batched MatMul, ConvNd, GQA/Flex SDPA (0-copy GQA, `RegionId`, `ln` LSE),
//! Exact Linear Algebra Decompositions, Einsum, and Spectral Linalg.

use synop_dtype::ScalarDType;

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::handles::{RegionId, SymDim};
use crate::meta::{
    AdjointPolicy, LayoutContract, MetaInferenceContext, OpMeta, TensorMetaSpec, TensorShapeSpec,
};
use crate::policy::{FiveAxisNumericPolicy, SdpaBackendPref};

/// Domain 3 (`LINALG`: `0x0200..=0x02FF`) canonical opcodes.
pub mod opcodes {
    use crate::descriptor::OpCode;
    pub const MATMUL: OpCode = OpCode(0x0200);
    pub const BATCHED_MATMUL: OpCode = OpCode(0x0201);
    pub const CONV_ND: OpCode = OpCode(0x0202);
    pub const SDPA: OpCode = OpCode(0x0203);
    pub const DECOMP_EXACT: OpCode = OpCode(0x0204);
    pub const EINSUM: OpCode = OpCode(0x0205);
    pub const SPECTRAL_LINALG: OpCode = OpCode(0x0206);
    pub const MSA2_SPARSE_ATTN: OpCode = OpCode(0x0207);
    pub const BLOCK_DIFFUSION_ATTN: OpCode = OpCode(0x0208);
    pub const MHC_BRANCH_MIX: OpCode = OpCode(0x0209);
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MatMulAttrs {
    pub transpose_a: bool,
    pub transpose_b: bool,
    pub allow_tf32: bool,
    pub accum_dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub _pad: [u8; 3],
}
const _: () = assert!(core::mem::size_of::<MatMulAttrs>() == 8);

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ConvLayout {
    Nchw = 0,
    Nhwc = 1,
    Ncdhw = 2,
    Ndhwc = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConvNdAttrs {
    pub spatial_dims: u8,
    pub layout: ConvLayout,
    pub transposed: bool,
    pub _pad0: u8,
    pub groups: u32,
    pub stride: [u32; 3],
    pub padding: [u32; 3],
    pub dilation: [u32; 3],
    pub output_padding: [u32; 3],
    pub accum_dtype: ScalarDType,
    pub _pad1: [u8; 3],
}
const _: () = assert!(core::mem::size_of::<ConvNdAttrs>() == 60);

/// FlashAttention / FlexAttention / zero-copy GQA SDPA attributes (`ln` LSE base).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdpaAttrs {
    pub is_causal: bool,
    pub scale: Option<f32>,
    pub dropout_p: f32,
    pub sliding_window: Option<u32>,
    pub softcap: Option<f32>,
    pub score_mod_region: RegionId,
    pub backend_pref: SdpaBackendPref,
    pub emit_lse: bool,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ExactDecompOpKind {
    Cholesky = 0,
    Qr = 1,
    Lu = 2,
    Svd = 3,
    Symeig = 4,
    TriangularSolve = 5,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DecompAttrs {
    pub kind: ExactDecompOpKind,
    pub upper: bool,
    pub full_matrices: bool,
    pub compute_uv: bool,
    pub async_info: bool,
    pub _pad: [u8; 3],
}
const _: () = assert!(core::mem::size_of::<DecompAttrs>() == 8);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct EinsumSpec {
    pub equation: &'static str,
    pub num_inputs: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectralLinalgAttrs {
    pub max_iters: u32,
    pub tol: f32,
    pub largest: bool,
}

pub struct LinalgMetaRule;

impl LinalgMetaRule {
    /// Batched MatMul `[..., M, K] x [..., K, N] -> [..., M, N]` with optional transposes & batch broadcasting.
    pub fn infer_matmul(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let a = *ctx.input(0)?;
        let b = *ctx.input(1)?;
        let ta = ctx.attr_bool_or("transpose_a", false)?;
        let tb = ctx.attr_bool_or("transpose_b", false)?;

        let ra = a.shape.rank() as usize;
        let rb = b.shape.rank() as usize;
        if ra < 2 || rb < 2 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 2,
                actual: ra.min(rb) as u8,
            });
        }
        let (m, ka) = if ta {
            (a.shape.dims[ra - 1], a.shape.dims[ra - 2])
        } else {
            (a.shape.dims[ra - 2], a.shape.dims[ra - 1])
        };
        let (kb, n) = if tb {
            (b.shape.dims[rb - 1], b.shape.dims[rb - 2])
        } else {
            (b.shape.dims[rb - 2], b.shape.dims[rb - 1])
        };
        ctx.resolver
            .guard_equal(ka, kb)
            .map_err(|_| OpSchemaError::DimMismatch {
                axis: (ra - 1) as u8,
                lhs: ka,
                rhs: kb,
            })?;

        let ba = TensorShapeSpec::from_slice(&a.shape.dims[..ra - 2])?;
        let bb = TensorShapeSpec::from_slice(&b.shape.dims[..rb - 2])?;
        let batch = ba.broadcast_with(&bb, ctx.resolver)?;
        let br = batch.rank() as usize;
        if br + 2 > TensorShapeSpec::MAX_RANK as usize {
            return Err(OpSchemaError::RankExceeded {
                rank: br + 2,
                max_rank: TensorShapeSpec::MAX_RANK,
            });
        }
        let mut out_dims = [SymDim::ZERO; 8];
        for i in 0..br {
            out_dims[i] = batch.dims[i];
        }
        out_dims[br] = m;
        out_dims[br + 1] = n;
        let out_shape = TensorShapeSpec::from_slice(&out_dims[..br + 2])?;
        let out_fmt = if let Ok(dt) = ctx.attr_dtype("out_dtype") {
            synop_dtype::StorageFormat::Dense(dt)
        } else {
            a.format
        };
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            out_fmt,
            LayoutContract::Contiguous,
        ))
    }

    /// Conv1D/2D/3D (NCHW/NCDHW): `x[N, C_in, *spatial]`, `w[C_out, C_in/groups, *kernel]`.
    pub fn infer_conv_nd(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let x = *ctx.input(0)?;
        let w = *ctx.input(1)?;
        let r = x.shape.rank() as usize;
        if !(3..=5).contains(&r) || w.shape.rank() as usize != r {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: x.shape.rank(),
                actual: w.shape.rank(),
            });
        }
        let groups = ctx.attr_i64_or("groups", 1)?;
        if groups <= 0 {
            return Err(OpSchemaError::InvalidAttributeValue { name: "groups" });
        }
        let c_in_g = ctx.resolver.mul(w.shape.dims[1], SymDim::concrete(groups)?)?;
        ctx.resolver
            .guard_equal(x.shape.dims[1], c_in_g)
            .map_err(|_| OpSchemaError::DimMismatch {
                axis: 1,
                lhs: x.shape.dims[1],
                rhs: c_in_g,
            })?;

        let strides = ctx.attr_int_list("stride").unwrap_or(&[1, 1, 1]);
        let pads = ctx.attr_int_list("padding").unwrap_or(&[0, 0, 0]);
        let dils = ctx.attr_int_list("dilation").unwrap_or(&[1, 1, 1]);

        let spatial = r - 2;
        let mut out_dims = [SymDim::ZERO; 8];
        out_dims[0] = x.shape.dims[0];
        out_dims[1] = w.shape.dims[0];
        for s in 0..spatial {
            let h = x.shape.dims[2 + s];
            let k = w.shape.dims[2 + s];
            let st = *strides.get(s).unwrap_or(&1);
            let pad = *pads.get(s).unwrap_or(&0);
            let dil = *dils.get(s).unwrap_or(&1);
            if st <= 0 || pad < 0 || dil <= 0 {
                return Err(OpSchemaError::InvalidAttributeValue { name: "stride" });
            }
            // floor((H + 2*pad - dil*(K - 1) - 1) / stride) + 1
            let two_pad = SymDim::concrete(2 * pad)?;
            let h_pad = ctx.resolver.add(h, two_pad)?;
            let k_minus_1 = ctx.resolver.sub(k, SymDim::ONE)?;
            let eff_k = ctx.resolver.mul(SymDim::concrete(dil)?, k_minus_1)?;
            let num = ctx.resolver.sub(h_pad, eff_k)?;
            let num = ctx.resolver.sub(num, SymDim::ONE)?;
            let q = ctx.resolver.floor_div(num, SymDim::concrete(st)?)?;
            out_dims[2 + s] = ctx.resolver.add(q, SymDim::ONE)?;
        }
        let out_shape = TensorShapeSpec::from_slice(&out_dims[..r])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            x.format,
            LayoutContract::ChannelLast,
        ))
    }

    /// Zero-copy GQA SDPA: `Q[B, H_q, S_q, D_qk]`, `K[B, H_kv, S_kv, D_qk]`, `V[B, H_kv, S_kv, D_v]`.
    /// Outputs `O[B, H_q, S_q, D_v]` + optional FP32 `LSE[B, H_q, S_q]` (`ln` base).
    pub fn infer_sdpa(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let q = *ctx.input(0)?;
        let k = *ctx.input(1)?;
        let v = *ctx.input(2)?;
        if q.shape.rank() != 4 || k.shape.rank() != 4 || v.shape.rank() != 4 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 4,
                actual: q.shape.rank(),
            });
        }
        let b = ctx.resolver.guard_equal(q.shape.dims[0], k.shape.dims[0])?;
        let b = ctx.resolver.guard_equal(b, v.shape.dims[0])?;
        let h_q = q.shape.dims[1];
        let h_kv = ctx.resolver.guard_equal(k.shape.dims[1], v.shape.dims[1])?;
        if let (Some(hq), Some(hkv)) = (h_q.as_concrete(), h_kv.as_concrete()) {
            if hkv == 0 || hq % hkv != 0 {
                return Err(OpSchemaError::DimMismatch {
                    axis: 1,
                    lhs: h_q,
                    rhs: h_kv,
                });
            }
        }
        let _s_kv = ctx.resolver.guard_equal(k.shape.dims[2], v.shape.dims[2])?;
        let _d_qk = ctx.resolver.guard_equal(q.shape.dims[3], k.shape.dims[3])?;
        let s_q = q.shape.dims[2];
        let d_v = v.shape.dims[3];

        let out_shape = TensorShapeSpec::from_slice(&[b, h_q, s_q, d_v])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            q.format,
            LayoutContract::Contiguous,
        ))?;
        if ctx.attr_bool_or("emit_lse", true)? {
            let lse_shape = TensorShapeSpec::from_slice(&[b, h_q, s_q])?;
            ctx.push_output(TensorMetaSpec::dense(
                lse_shape,
                ScalarDType::F32,
                LayoutContract::Contiguous,
            ))?;
        }
        Ok(())
    }

    /// MSA2 Shared-KV Rotary-Free Value Sparse Attention:
    /// `q[B, H_q, S_q, d_h]`, `kv_shared[B, S_k, d_h]`, `topk_blocks[B, S_q, K]` -> `(out[B, H_q, S_q, d_v], lse[B, H_q, S_q])`.
    pub fn infer_msa2_sparse_attn(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let q = *ctx.input(0)?;
        let kv = *ctx.input(1)?;
        let topk = *ctx.input(2)?;
        if q.shape.rank() != 4 || kv.shape.rank() != 3 || topk.shape.rank() != 3 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 4,
                actual: q.shape.rank(),
            });
        }
        let b = ctx.resolver.guard_equal(q.shape.dims[0], kv.shape.dims[0])?;
        let b = ctx.resolver.guard_equal(b, topk.shape.dims[0])?;
        let s_q = ctx.resolver.guard_equal(q.shape.dims[2], topk.shape.dims[1])?;
        let d_h = ctx.resolver.guard_equal(q.shape.dims[3], kv.shape.dims[2])?;
        let d_r = ctx.attr_i64_or("rotary_dim", 0)?;
        let d_v = if d_r > 0 {
            ctx.resolver.sub(d_h, SymDim::concrete(d_r)?)?
        } else {
            d_h
        };
        let out_shape = TensorShapeSpec::from_slice(&[b, q.shape.dims[1], s_q, d_v])?;
        ctx.push_output(TensorMetaSpec::new(
            out_shape,
            q.format,
            LayoutContract::Contiguous,
        ))?;
        let lse_shape = TensorShapeSpec::from_slice(&[b, q.shape.dims[1], s_q])?;
        ctx.push_output(TensorMetaSpec::dense(
            lse_shape,
            ScalarDType::F32,
            LayoutContract::Contiguous,
        ))
    }

    /// Multi-Branch Manifold Hyper-Connection mixing:
    /// `streams[N, n_branches, D]`, `sublayer_out[N, D]`, `h[n_branches, n_branches]`, `beta[n_branches]` -> `streams_next[N, n_branches, D]`.
    pub fn infer_mhc_branch_mix(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        let streams = *ctx.input(0)?;
        let sub = *ctx.input(1)?;
        if streams.shape.rank() != 3 || sub.shape.rank() != 2 {
            return Err(OpSchemaError::ShapeRankMismatch {
                expected: 3,
                actual: streams.shape.rank(),
            });
        }
        let _n = ctx.resolver.guard_equal(streams.shape.dims[0], sub.shape.dims[0])?;
        let _d = ctx.resolver.guard_equal(streams.shape.dims[2], sub.shape.dims[1])?;
        ctx.push_output(TensorMetaSpec::new(
            streams.shape,
            streams.format,
            LayoutContract::Contiguous,
        ))
    }
}

impl OpMeta for LinalgMetaRule {
    type Precomputed = ();
    const OPCODE: OpCode = opcodes::MATMUL;
    const FLAGS: OpFlags = OpFlags::PURE.union(OpFlags::QUANT_FUSIBLE);
    const LAYOUT: LayoutContract = LayoutContract::Contiguous;
    const ADJOINT: AdjointPolicy = AdjointPolicy::AlgebraicVjp;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy = &FiveAxisNumericPolicy::STANDARD_MIXED;
    const FEATURE_GATES: FeatureGateMask = FeatureGateMask::OPS_LINALG;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        match ctx.opcode {
            opcodes::CONV_ND => Self::infer_conv_nd(ctx),
            opcodes::SDPA | opcodes::BLOCK_DIFFUSION_ATTN => Self::infer_sdpa(ctx),
            opcodes::MSA2_SPARSE_ATTN => Self::infer_msa2_sparse_attn(ctx),
            opcodes::MHC_BRANCH_MIX => Self::infer_mhc_branch_mix(ctx),
            _ => Self::infer_matmul(ctx),
        }
    }
}
