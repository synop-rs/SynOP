//! Module `012`: `SymDimResolver`, `ConcreteSymDimResolver`, `TensorShapeSpec` (`72B`),
//! `LayoutContract` (`8B`), `TensorMetaSpec` (`88B`), `AttrValueSpec<'a>` (`24B`),
//! `MetaInferenceContext<'a>`, `OpMeta`, `AdjointPolicy` (`8B`), `ReturnSpec` (`32B`), `ArgSpec`.

use core::hash::{Hash, Hasher};
use synop_dtype::{RoundingMode, ScalarDType, StorageFormat, SurrogateKind};

use crate::descriptor::{FeatureGateMask, OpCode, OpFlags, OpSchemaError};
use crate::handles::{SymDim, SymDimId};
use crate::policy::{ExecutionContext, FiveAxisNumericPolicy};

/// 1/10 — Dyn-compatible DIP trait decoupling `OpMeta` from any concrete symbolic expression engine.
pub trait SymDimResolver {
    fn try_eval_concrete(&self, dim: SymDim) -> Option<i64> {
        dim.as_concrete()
    }
    fn statically_equal(&self, a: SymDim, b: SymDim) -> Option<bool>;
    fn guard_equal(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError>;
    fn guard_ge(&mut self, dim: SymDim, min_inclusive: i64) -> Result<(), OpSchemaError>;
    fn broadcast_dim(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError>;
    fn add(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError>;
    fn sub(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError>;
    fn mul(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError>;
    fn floor_div(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError>;
    fn ceil_div(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError>;
    /// Allocates an unbacked dynamic symbol `u_k` for `DATA_DEP_SHAPE` ops (`nonzero`, `unique`, `box_nms`).
    fn fresh_unbacked(&mut self, min_inclusive: i64, max_inclusive: Option<i64>) -> SymDim;
}

/// Zero-allocation concrete-shape `SymDimResolver` for eager execution and `#![no_std]` validation.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConcreteSymDimResolver {
    next_unbacked: u32,
}

impl ConcreteSymDimResolver {
    pub const fn new() -> Self {
        Self { next_unbacked: 1 }
    }
    pub const fn allocated_unbacked_count(&self) -> u32 {
        self.next_unbacked.saturating_sub(1)
    }
}

impl SymDimResolver for ConcreteSymDimResolver {
    fn statically_equal(&self, a: SymDim, b: SymDim) -> Option<bool> {
        if a == b {
            return Some(true);
        }
        match (a.as_concrete(), b.as_concrete()) {
            (Some(x), Some(y)) => Some(x == y),
            _ => None,
        }
    }

    fn guard_equal(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError> {
        if a == b {
            return Ok(a);
        }
        match (a.as_concrete(), b.as_concrete()) {
            (Some(x), Some(y)) if x == y => Ok(a),
            (Some(_), Some(_)) => Err(OpSchemaError::DimMismatch {
                axis: 0,
                lhs: a,
                rhs: b,
            }),
            // Symbolic dim specialized to concrete dim
            (Some(_), None) => Ok(a),
            (None, Some(_)) => Ok(b),
            (None, None) => Ok(a),
        }
    }

    fn guard_ge(&mut self, dim: SymDim, min_inclusive: i64) -> Result<(), OpSchemaError> {
        if let Some(v) = dim.as_concrete() {
            if v < min_inclusive {
                return Err(OpSchemaError::DimMismatch {
                    axis: 0,
                    lhs: dim,
                    rhs: SymDim::concrete(min_inclusive.max(0))?,
                });
            }
        }
        Ok(())
    }

    fn broadcast_dim(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError> {
        if a == b {
            return Ok(a);
        }
        if a == SymDim::ONE {
            return Ok(b);
        }
        if b == SymDim::ONE {
            return Ok(a);
        }
        self.guard_equal(a, b)
    }

    fn add(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError> {
        match (a.as_concrete(), b.as_concrete()) {
            (Some(x), Some(y)) => x
                .checked_add(y)
                .ok_or(OpSchemaError::SymDimOverflow)
                .and_then(SymDim::concrete),
            _ => Ok(self.fresh_unbacked(0, None)),
        }
    }

    fn sub(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError> {
        match (a.as_concrete(), b.as_concrete()) {
            (Some(x), Some(y)) => x
                .checked_sub(y)
                .ok_or(OpSchemaError::SymDimOverflow)
                .and_then(SymDim::concrete),
            _ => Ok(self.fresh_unbacked(0, None)),
        }
    }

    fn mul(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError> {
        match (a.as_concrete(), b.as_concrete()) {
            (Some(x), Some(y)) => x
                .checked_mul(y)
                .ok_or(OpSchemaError::SymDimOverflow)
                .and_then(SymDim::concrete),
            _ => Ok(self.fresh_unbacked(0, None)),
        }
    }

    fn floor_div(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError> {
        match (a.as_concrete(), b.as_concrete()) {
            (Some(_), Some(0)) => Err(OpSchemaError::SymDimOverflow),
            (Some(x), Some(y)) => SymDim::concrete(x / y),
            _ => Ok(self.fresh_unbacked(0, None)),
        }
    }

    fn ceil_div(&mut self, a: SymDim, b: SymDim) -> Result<SymDim, OpSchemaError> {
        match (a.as_concrete(), b.as_concrete()) {
            (Some(_), Some(0)) => Err(OpSchemaError::SymDimOverflow),
            (Some(0), Some(_)) => Ok(SymDim::ZERO),
            (Some(x), Some(y)) => x
                .checked_add(y - 1)
                .ok_or(OpSchemaError::SymDimOverflow)
                .and_then(|num| SymDim::concrete(num / y)),
            _ => Ok(self.fresh_unbacked(0, None)),
        }
    }

    fn fresh_unbacked(&mut self, _min_inclusive: i64, _max_inclusive: Option<i64>) -> SymDim {
        let id = self.next_unbacked;
        self.next_unbacked = self.next_unbacked.saturating_add(1);
        SymDim::from_sym_id(SymDimId(id))
    }
}

/// 2/10 — Pure `no_std` inline shape (`<= 8D`, 0 heap). Unused tail slots canonicalized to `SymDim::ZERO`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TensorShapeSpec {
    pub dims: [SymDim; 8], // [0..64]
    pub rank: u8,          // [64..65]
    pub _pad: [u8; 7],     // [65..72]
}
const _: () = {
    assert!(core::mem::size_of::<TensorShapeSpec>() == 72);
    assert!(core::mem::align_of::<TensorShapeSpec>() == 8);
};

impl TensorShapeSpec {
    pub const MAX_RANK: u8 = 8;
    pub const SCALAR: Self = Self {
        dims: [SymDim::ZERO; 8],
        rank: 0,
        _pad: [0; 7],
    };

    pub fn from_slice(src: &[SymDim]) -> Result<Self, OpSchemaError> {
        if src.len() > Self::MAX_RANK as usize {
            return Err(OpSchemaError::RankExceeded {
                rank: src.len(),
                max_rank: Self::MAX_RANK,
            });
        }
        let mut dims = [SymDim::ZERO; 8];
        let mut i = 0;
        while i < src.len() {
            dims[i] = src[i];
            i += 1;
        }
        Ok(Self {
            dims,
            rank: src.len() as u8,
            _pad: [0; 7],
        })
    }

    pub fn from_concrete(src: &[i64]) -> Result<Self, OpSchemaError> {
        if src.len() > Self::MAX_RANK as usize {
            return Err(OpSchemaError::RankExceeded {
                rank: src.len(),
                max_rank: Self::MAX_RANK,
            });
        }
        let mut dims = [SymDim::ZERO; 8];
        let mut i = 0;
        while i < src.len() {
            dims[i] = SymDim::concrete(src[i])?;
            i += 1;
        }
        Ok(Self {
            dims,
            rank: src.len() as u8,
            _pad: [0; 7],
        })
    }

    pub const fn rank(&self) -> u8 {
        self.rank
    }
    pub fn as_slice(&self) -> &[SymDim] {
        &self.dims[..self.rank as usize]
    }
    pub fn dim(&self, axis: usize) -> Result<SymDim, OpSchemaError> {
        if axis < self.rank as usize {
            Ok(self.dims[axis])
        } else {
            Err(OpSchemaError::InvalidAxis {
                axis: axis as i32,
                rank: self.rank,
            })
        }
    }
    pub fn normalize_axis(&self, axis: i32) -> Result<usize, OpSchemaError> {
        let r = self.rank as i32;
        let idx = if axis < 0 { r + axis } else { axis };
        if idx < 0 || idx >= r {
            Err(OpSchemaError::InvalidAxis {
                axis,
                rank: self.rank,
            })
        } else {
            Ok(idx as usize)
        }
    }
    pub fn is_fully_concrete(&self) -> bool {
        self.as_slice().iter().all(|d| d.is_concrete())
    }
    pub fn checked_concrete_numel(&self) -> Option<u64> {
        let mut acc: u64 = 1;
        for &d in self.as_slice() {
            acc = acc.checked_mul(d.as_concrete()? as u64)?;
        }
        Some(acc)
    }
    /// Computes C-contiguous (row-major) strides for concrete shapes (`None` if any dim is symbolic).
    pub fn contiguous_strides(&self) -> Option<[i64; 8]> {
        let mut strides = [0i64; 8];
        let r = self.rank as usize;
        if r == 0 {
            return Some(strides);
        }
        let mut acc: i64 = 1;
        for i in (0..r).rev() {
            let d = self.dims[i].as_concrete()?;
            strides[i] = if d <= 1 { 0 } else { acc };
            acc = acc.checked_mul(d.max(1))?;
        }
        Some(strides)
    }
    pub fn broadcast_with(
        &self,
        other: &Self,
        r: &mut dyn SymDimResolver,
    ) -> Result<Self, OpSchemaError> {
        let out_rank = if self.rank >= other.rank {
            self.rank
        } else {
            other.rank
        };
        let mut out = [SymDim::ZERO; 8];
        for i in 0..(out_rank as usize) {
            let a = self
                .rank
                .checked_sub(1 + i as u8)
                .map(|idx| self.dims[idx as usize])
                .unwrap_or(SymDim::ONE);
            let b = other
                .rank
                .checked_sub(1 + i as u8)
                .map(|idx| other.dims[idx as usize])
                .unwrap_or(SymDim::ONE);
            let axis_pos = (out_rank as usize) - 1 - i;
            out[axis_pos] = r.broadcast_dim(a, b).map_err(|_| OpSchemaError::DimMismatch {
                axis: axis_pos as u8,
                lhs: a,
                rhs: b,
            })?;
        }
        Ok(Self {
            dims: out,
            rank: out_rank,
            _pad: [0; 7],
        })
    }
}

impl PartialEq for TensorShapeSpec {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}
impl Eq for TensorShapeSpec {}
impl Hash for TensorShapeSpec {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

/// 3/10 — Declarative memory layout contract propagated across IR passes (`8B`).
#[repr(C, u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum LayoutContract {
    AnyStrided = 0,
    Contiguous = 1,
    ColMajor = 2,
    ChannelLast = 3,
    BlockAligned(u32) = 4,
}
const _: () = {
    assert!(core::mem::size_of::<LayoutContract>() == 8);
    assert!(core::mem::align_of::<LayoutContract>() == 4);
};

impl LayoutContract {
    pub const fn is_strided_allowed(self) -> bool {
        matches!(self, Self::AnyStrided)
    }
    pub const fn block_align(self) -> Option<u32> {
        match self {
            Self::BlockAligned(n) => Some(n),
            _ => None,
        }
    }
    pub const fn is_satisfied_by(self, actual: Self) -> bool {
        match (self, actual) {
            (Self::AnyStrided, _) => true,
            (Self::BlockAligned(req), Self::BlockAligned(act)) => req != 0 && act % req == 0,
            (Self::Contiguous, Self::Contiguous)
            | (Self::ColMajor, Self::ColMajor)
            | (Self::ChannelLast, Self::ChannelLast) => true,
            _ => false,
        }
    }
}

/// 4/10 — Abstract tensor metadata for `OpMeta::infer_meta` (EXACT 88B, 0 padding, `Copy`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TensorMetaSpec {
    pub shape: TensorShapeSpec, // [0..72]
    pub format: StorageFormat,  // [72..80]
    pub layout: LayoutContract, // [80..88]
}
const _: () = {
    assert!(core::mem::size_of::<TensorMetaSpec>() == 88);
    assert!(core::mem::align_of::<TensorMetaSpec>() == 8);
};

impl TensorMetaSpec {
    pub const fn new(
        shape: TensorShapeSpec,
        format: StorageFormat,
        layout: LayoutContract,
    ) -> Self {
        Self {
            shape,
            format,
            layout,
        }
    }
    pub const fn dense(shape: TensorShapeSpec, dtype: ScalarDType, layout: LayoutContract) -> Self {
        Self {
            shape,
            format: StorageFormat::Dense(dtype),
            layout,
        }
    }
    pub const fn scalar(dtype: ScalarDType) -> Self {
        Self::dense(TensorShapeSpec::SCALAR, dtype, LayoutContract::Contiguous)
    }
    pub const fn as_dense_dtype(&self) -> Option<ScalarDType> {
        self.format.as_dense()
    }
}

/// 5/10 — `no_std` attribute value (`Copy`, 24B align 8; `Option<AttrValueSpec<'a>> == 24B`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AttrValueSpec<'a> {
    Bool(bool),
    I64(i64),
    F64(f64),
    DType(ScalarDType),
    StorageFormat(StorageFormat),
    SurrogateKind(SurrogateKind),
    RoundingMode(RoundingMode),
    IntList(&'a [i64]),
}
const _: () = {
    assert!(core::mem::size_of::<AttrValueSpec<'static>>() == 24);
    assert!(core::mem::align_of::<AttrValueSpec<'static>>() == 8);
    assert!(core::mem::size_of::<Option<AttrValueSpec<'static>>>() == 24);
};

/// 6/10 — Stack-backed, zero-alloc context passed into `OpMeta::infer_meta` (0 TLS).
pub struct MetaInferenceContext<'a> {
    pub opcode: OpCode,
    pub inputs: &'a [TensorMetaSpec],
    pub attrs: &'a [(&'static str, AttrValueSpec<'a>)],
    pub resolver: &'a mut dyn SymDimResolver,
    pub exec: ExecutionContext,
    pub outputs: &'a mut [TensorMetaSpec],
    pub output_count: usize,
}

impl<'a> MetaInferenceContext<'a> {
    pub fn input(&self, idx: usize) -> Result<&TensorMetaSpec, OpSchemaError> {
        self.inputs.get(idx).ok_or(OpSchemaError::ArityMismatch {
            opcode: self.opcode,
            expected: (idx + 1) as u8,
            actual: self.inputs.len() as u8,
        })
    }
    pub fn attr(&self, name: &str) -> Option<AttrValueSpec<'a>> {
        self.attrs.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
    }
    pub fn attr_i64(&self, name: &'static str) -> Result<i64, OpSchemaError> {
        match self.attr(name) {
            Some(AttrValueSpec::I64(v)) => Ok(v),
            Some(_) => Err(OpSchemaError::AttrTypeMismatch(name)),
            None => Err(OpSchemaError::MissingAttribute(name)),
        }
    }
    pub fn attr_i64_or(&self, name: &'static str, default: i64) -> Result<i64, OpSchemaError> {
        match self.attr(name) {
            Some(AttrValueSpec::I64(v)) => Ok(v),
            Some(_) => Err(OpSchemaError::AttrTypeMismatch(name)),
            None => Ok(default),
        }
    }
    pub fn attr_f64_or(&self, name: &'static str, default: f64) -> Result<f64, OpSchemaError> {
        match self.attr(name) {
            Some(AttrValueSpec::F64(v)) => Ok(v),
            Some(_) => Err(OpSchemaError::AttrTypeMismatch(name)),
            None => Ok(default),
        }
    }
    pub fn attr_bool(&self, name: &'static str) -> Result<bool, OpSchemaError> {
        match self.attr(name) {
            Some(AttrValueSpec::Bool(v)) => Ok(v),
            Some(_) => Err(OpSchemaError::AttrTypeMismatch(name)),
            None => Err(OpSchemaError::MissingAttribute(name)),
        }
    }
    pub fn attr_bool_or(&self, name: &'static str, default: bool) -> Result<bool, OpSchemaError> {
        match self.attr(name) {
            Some(AttrValueSpec::Bool(v)) => Ok(v),
            Some(_) => Err(OpSchemaError::AttrTypeMismatch(name)),
            None => Ok(default),
        }
    }
    pub fn attr_dtype(&self, name: &'static str) -> Result<ScalarDType, OpSchemaError> {
        match self.attr(name) {
            Some(AttrValueSpec::DType(v)) => Ok(v),
            Some(_) => Err(OpSchemaError::AttrTypeMismatch(name)),
            None => Err(OpSchemaError::MissingAttribute(name)),
        }
    }
    pub fn attr_storage_format(&self, name: &'static str) -> Result<StorageFormat, OpSchemaError> {
        match self.attr(name) {
            Some(AttrValueSpec::StorageFormat(v)) => Ok(v),
            Some(_) => Err(OpSchemaError::AttrTypeMismatch(name)),
            None => Err(OpSchemaError::MissingAttribute(name)),
        }
    }
    pub fn attr_int_list(&self, name: &'static str) -> Result<&'a [i64], OpSchemaError> {
        match self.attr(name) {
            Some(AttrValueSpec::IntList(v)) => Ok(v),
            Some(_) => Err(OpSchemaError::AttrTypeMismatch(name)),
            None => Err(OpSchemaError::MissingAttribute(name)),
        }
    }
    pub fn push_output(&mut self, meta: TensorMetaSpec) -> Result<(), OpSchemaError> {
        if self.output_count >= self.outputs.len() {
            return Err(OpSchemaError::OutputBufferTooSmall {
                required: self.output_count + 1,
                capacity: self.outputs.len(),
            });
        }
        self.outputs[self.output_count] = meta;
        self.output_count += 1;
        Ok(())
    }
    pub fn inferred_outputs(&self) -> &[TensorMetaSpec] {
        &self.outputs[..self.output_count]
    }
}

/// 7/10 — Compile-time operator metadata & shape/dtype inference contract.
pub trait OpMeta: 'static {
    type Precomputed: Copy + 'static;

    const OPCODE: OpCode;
    const FLAGS: OpFlags;
    const LAYOUT: LayoutContract;
    const ADJOINT: AdjointPolicy;
    const NUMERIC_POLICY: &'static FiveAxisNumericPolicy;
    const FEATURE_GATES: FeatureGateMask;

    fn infer_meta(ctx: &mut MetaInferenceContext<'_>) -> Result<Self::Precomputed, OpSchemaError>;

    /// Auto-monomorphized trampoline stored in `OpDescriptor::infer_meta_fn`.
    fn infer_meta_erased(ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        Self::infer_meta(ctx).map(|_| ())
    }
}

/// 8/10 — Declarative differentiation policy SSOT (`8B`).
#[repr(C, u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum AdjointPolicy {
    NonDifferentiable = 0,
    AlgebraicVjp = 1,
    ElementwiseWirtinger = 2,
    LinearSelf = 3,
    Surrogate(SurrogateKind) = 4,
    Custom = 5,
}
const _: () = {
    assert!(core::mem::size_of::<AdjointPolicy>() == 8);
    assert!(core::mem::align_of::<AdjointPolicy>() == 4);
};

impl AdjointPolicy {
    pub const fn is_differentiable(self) -> bool {
        !matches!(self, Self::NonDifferentiable)
    }
    pub const fn supports_auto_jvp(self) -> bool {
        matches!(self, Self::ElementwiseWirtinger | Self::LinearSelf)
    }
    pub const fn surrogate_kind(self) -> Option<SurrogateKind> {
        match self {
            Self::Surrogate(k) => Some(k),
            _ => None,
        }
    }
}

/// 9/10 — Named output specification in `.rodata OpColdMeta` (32B on 64-bit, `Copy`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReturnSpec {
    pub name: &'static str,
    pub aliasing: u8,
    pub alias_input_idx: u8,
    pub meta_rule: u8,
    pub is_aux: bool,
    pub layout: LayoutContract,
    pub _pad: [u8; 4],
}
#[cfg(target_pointer_width = "64")]
const _: () = assert!(core::mem::size_of::<ReturnSpec>() == 32);

impl ReturnSpec {
    pub const ALIAS_FRESH: u8 = 0;
    pub const ALIAS_VIEW_OF_INPUT: u8 = 1;
    pub const ALIAS_MAY_INPLACE: u8 = 2;

    pub const META_SAME_AS_INPUT: u8 = 0;
    pub const META_BROADCAST_INPUTS: u8 = 1;
    pub const META_REDUCE_AXES: u8 = 2;
    pub const META_CUSTOM_INFER: u8 = 3;
    pub const META_DATA_DEPENDENT: u8 = 4;
    pub const META_FIXED_SCALAR: u8 = 5;

    pub const fn fresh(name: &'static str, meta_rule: u8, layout: LayoutContract) -> Self {
        Self {
            name,
            aliasing: Self::ALIAS_FRESH,
            alias_input_idx: u8::MAX,
            meta_rule,
            is_aux: false,
            layout,
            _pad: [0; 4],
        }
    }
    pub const fn aux(name: &'static str, meta_rule: u8, layout: LayoutContract) -> Self {
        Self {
            name,
            aliasing: Self::ALIAS_FRESH,
            alias_input_idx: u8::MAX,
            meta_rule,
            is_aux: true,
            layout,
            _pad: [0; 4],
        }
    }
    pub const fn view_of(name: &'static str, input_idx: u8, layout: LayoutContract) -> Self {
        Self {
            name,
            aliasing: Self::ALIAS_VIEW_OF_INPUT,
            alias_input_idx: input_idx,
            meta_rule: Self::META_CUSTOM_INFER,
            is_aux: false,
            layout,
            _pad: [0; 4],
        }
    }
    pub const fn is_fresh(&self) -> bool {
        self.aliasing == Self::ALIAS_FRESH
    }
    pub const fn aliased_input(&self) -> Option<u8> {
        if self.aliasing == Self::ALIAS_FRESH || self.alias_input_idx == u8::MAX {
            None
        } else {
            Some(self.alias_input_idx)
        }
    }
}

/// 10/10 — Static `.rodata` input parameter specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArgSpec {
    Tensor {
        name: &'static str,
        layout: LayoutContract,
        fp32_coord_pinned: bool,
        may_alias_output: bool,
    },
    OptionalTensor {
        name: &'static str,
        layout: LayoutContract,
        fp32_coord_pinned: bool,
    },
    TensorList {
        name: &'static str,
        min_len: u8,
        max_len: u8,
        layout: LayoutContract,
    },
    Scalar {
        name: &'static str,
        default: Option<AttrValueSpec<'static>>,
    },
    Attr {
        name: &'static str,
        required: bool,
        default: Option<AttrValueSpec<'static>>,
    },
}

impl ArgSpec {
    pub const fn name(&self) -> &'static str {
        match *self {
            Self::Tensor { name, .. }
            | Self::OptionalTensor { name, .. }
            | Self::TensorList { name, .. }
            | Self::Scalar { name, .. }
            | Self::Attr { name, .. } => name,
        }
    }
    pub const fn is_fp32_coord_pinned(&self) -> bool {
        match *self {
            Self::Tensor {
                fp32_coord_pinned, ..
            }
            | Self::OptionalTensor {
                fp32_coord_pinned, ..
            } => fp32_coord_pinned,
            _ => false,
        }
    }
}
