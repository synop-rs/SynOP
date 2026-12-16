//! Classes `092`–`095` — Standalone `Tensor` Handle, `InlineShapeStrides` (<=5D) & 128B `TensorMeta`.
//! Zero neural-network (`synop-nn`) dependencies.

use core::fmt;

use synop_compute::{
    binary_broadcast, matmul_ex, permute_nd, BackendRegistry, BinaryBroadcastOp, ComputeContext,
    ComputeError, DenseTensor,
};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::DeviceHandle;

#[derive(Debug, Clone)]
pub enum TensorError {
    InvalidArgument(&'static str),
    InvalidArgumentDetail(String),
    ShapeMismatch(String),
    SingularMatrix(&'static str),
    NotPositiveDefinite(&'static str),
    ConvergenceFailed { iters: u32, residual: f64 },
    Compute(String),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(s) => write!(f, "TensorError::InvalidArgument: {s}"),
            Self::InvalidArgumentDetail(s) => write!(f, "TensorError::InvalidArgument: {s}"),
            Self::ShapeMismatch(s) => write!(f, "TensorError::ShapeMismatch: {s}"),
            Self::SingularMatrix(s) => write!(f, "TensorError::SingularMatrix: {s}"),
            Self::NotPositiveDefinite(s) => write!(f, "TensorError::NotPositiveDefinite: {s}"),
            Self::ConvergenceFailed { iters, residual } => {
                write!(f, "TensorError::ConvergenceFailed(iters={iters}, res={residual:e})")
            }
            Self::Compute(s) => write!(f, "TensorError::Compute: {s}"),
        }
    }
}

impl std::error::Error for TensorError {}

impl From<ComputeError> for TensorError {
    fn from(e: ComputeError) -> Self {
        Self::Compute(format!("{e:?}"))
    }
}

pub type TensorResult<T> = Result<T, TensorError>;

/// Inline <=5D shape and row-major strides (EXACT 80B, zero heap allocation for 0D..5D tensors).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InlineShapeStrides {
    pub dims: [i64; 5],
    pub strides: [i64; 5],
}

impl InlineShapeStrides {
    pub fn contiguous(shape: &[i64]) -> TensorResult<Self> {
        if shape.len() > 5 {
            return Err(TensorError::InvalidArgument("InlineShapeStrides supports rank <= 5"));
        }
        let mut dims = [1i64; 5];
        let mut strides = [0i64; 5];
        for (i, &d) in shape.iter().enumerate() {
            if d < 0 {
                return Err(TensorError::InvalidArgument("negative tensor dimension"));
            }
            dims[i] = d;
        }
        let mut acc = 1i64;
        for i in (0..shape.len()).rev() {
            strides[i] = acc;
            acc = acc.saturating_mul(dims[i].max(1));
        }
        Ok(Self { dims, strides })
    }
}

/// Class `092` `TensorMeta`: `#[repr(C)]`, **EXACT 128B (2x cache lines)**, `align(8)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorMeta {
    pub inline: InlineShapeStrides, // 80B (@0..80)
    pub numel: u64,                 // 8B  (@80..88)
    pub byte_offset: u64,           // 8B  (@88..96)
    pub byte_len: u64,              // 8B  (@96..104)
    pub device: DeviceHandle,       // 8B  (@104..112)
    pub storage_format: StorageFormat, // 8B (@112..120)
    pub rank: u8,                   // 1B  (@120)
    pub is_contiguous: bool,        // 1B  (@121)
    pub is_conjugated: bool,        // 1B  (@122)
    pub is_negated: bool,           // 1B  (@123)
    pub flags: u32,                 // 4B  (@124..128)
}

const _: () = {
    assert!(core::mem::size_of::<InlineShapeStrides>() == 80);
    assert!(core::mem::size_of::<TensorMeta>() == 128);
    assert!(core::mem::align_of::<TensorMeta>() == 8);
};

/// Standalone Layer 2 `Tensor` handle (Zero-NN-Dep) wrapping [`DenseTensor`] with 128B [`TensorMeta`].
#[derive(Clone)]
pub struct Tensor {
    inner: DenseTensor,
}

impl Tensor {
    pub fn from_dense(inner: DenseTensor) -> Self {
        Self { inner }
    }

    pub fn into_dense(self) -> DenseTensor {
        self.inner
    }

    pub fn as_dense(&self) -> &DenseTensor {
        &self.inner
    }

    pub fn from_f32(ctx: &ComputeContext, shape: &[i64], data: &[f32]) -> TensorResult<Self> {
        Ok(Self {
            inner: DenseTensor::from_f32_slice(ctx, shape, data)?,
        })
    }

    pub fn from_f64(ctx: &ComputeContext, shape: &[i64], data: &[f64]) -> TensorResult<Self> {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(Self {
            inner: DenseTensor::from_raw_bytes(ctx, shape, StorageFormat::Dense(ScalarDType::F64), &bytes)?,
        })
    }

    pub fn zeros(ctx: &ComputeContext, shape: &[i64], dtype: ScalarDType) -> TensorResult<Self> {
        let numel: usize = shape.iter().map(|&d| d as usize).product();
        let bytes = vec![0u8; numel * dtype.byte_size()];
        Ok(Self {
            inner: DenseTensor::from_raw_bytes(ctx, shape, StorageFormat::Dense(dtype), &bytes)?,
        })
    }

    pub fn eye(ctx: &ComputeContext, n: usize, dtype: ScalarDType) -> TensorResult<Self> {
        match dtype {
            ScalarDType::F32 => {
                let mut v = vec![0.0f32; n * n];
                for i in 0..n {
                    v[i * n + i] = 1.0;
                }
                Self::from_f32(ctx, &[n as i64, n as i64], &v)
            }
            ScalarDType::F64 => {
                let mut v = vec![0.0f64; n * n];
                for i in 0..n {
                    v[i * n + i] = 1.0;
                }
                Self::from_f64(ctx, &[n as i64, n as i64], &v)
            }
            _ => {
                let mut v = vec![0.0f32; n * n];
                for i in 0..n {
                    v[i * n + i] = 1.0;
                }
                let f32_t = DenseTensor::from_f32_slice(ctx, &[n as i64, n as i64], &v)?;
                let backend = BackendRegistry::global().get(ctx.device_kind())?;
                let casted = backend.cast_dense(ctx, &f32_t, dtype)?;
                Ok(Self { inner: casted })
            }
        }
    }

    pub fn shape(&self) -> Vec<usize> {
        self.inner.dims()[..self.inner.rank()].to_vec()
    }

    pub fn shape_i64(&self) -> Vec<i64> {
        self.inner.dims()[..self.inner.rank()]
            .iter()
            .map(|&d| d as i64)
            .collect()
    }

    pub fn rank(&self) -> usize {
        self.inner.rank()
    }

    pub fn numel(&self) -> usize {
        self.inner.numel()
    }

    pub fn dtype(&self) -> ScalarDType {
        self.inner.dtype()
    }

    pub fn storage_format(&self) -> StorageFormat {
        self.inner.storage_format()
    }

    pub fn device(&self) -> DeviceHandle {
        self.inner.device()
    }

    pub fn meta(&self) -> TensorResult<TensorMeta> {
        let shp = self.shape_i64();
        let inline = if shp.len() <= 5 {
            InlineShapeStrides::contiguous(&shp)?
        } else {
            InlineShapeStrides::contiguous(&shp[..5])?
        };
        Ok(TensorMeta {
            inline,
            numel: self.numel() as u64,
            byte_offset: 0,
            byte_len: self.inner.byte_len() as u64,
            device: self.device(),
            storage_format: self.storage_format(),
            rank: self.rank() as u8,
            is_contiguous: true,
            is_conjugated: false,
            is_negated: false,
            flags: 0,
        })
    }

    pub fn reshape(&self, dims: &[i64]) -> TensorResult<Self> {
        Ok(Self {
            inner: self.inner.reshape(dims)?,
        })
    }

    pub fn transpose(&self, ctx: &ComputeContext, dim0: usize, dim1: usize) -> TensorResult<Self> {
        let r = self.rank();
        if dim0 >= r || dim1 >= r {
            return Err(TensorError::InvalidArgument("transpose dim out of bounds"));
        }
        if dim0 == dim1 {
            return Ok(self.clone());
        }
        let mut perm: Vec<usize> = (0..r).collect();
        perm.swap(dim0, dim1);
        if self.inner.storage_format() == StorageFormat::Dense(ScalarDType::F32) {
            return Ok(Self {
                inner: permute_nd(ctx, &self.inner, &perm)?,
            });
        }
        // DType-exact generic transpose for F64/BF16/F16/I64/Complex/etc. (byte_size exact!)
        let dt = self.inner.dtype();
        let esz = dt.byte_size();
        let in_dims = self.shape();
        let out_dims: Vec<usize> = perm.iter().map(|&p| in_dims[p]).collect();
        let out_i64: Vec<i64> = out_dims.iter().map(|&d| d as i64).collect();
        let raw_in = self.inner.to_raw_bytes(ctx)?;
        let numel = self.numel();
        let mut raw_out = vec![0u8; numel * esz];
        let mut in_strides = vec![1usize; r];
        for i in (0..r.saturating_sub(1)).rev() {
            in_strides[i] = in_strides[i + 1] * in_dims[i + 1];
        }
        let mut out_strides = vec![1usize; r];
        for i in (0..r.saturating_sub(1)).rev() {
            out_strides[i] = out_strides[i + 1] * out_dims[i + 1];
        }
        for out_flat in 0..numel {
            let mut rem = out_flat;
            let mut in_flat = 0usize;
            for od in 0..r {
                let coord = rem / out_strides[od];
                rem %= out_strides[od];
                in_flat += coord * in_strides[perm[od]];
            }
            raw_out[out_flat * esz..(out_flat + 1) * esz]
                .copy_from_slice(&raw_in[in_flat * esz..(in_flat + 1) * esz]);
        }
        Ok(Self {
            inner: DenseTensor::from_raw_bytes(ctx, &out_i64, StorageFormat::Dense(dt), &raw_out)?,
        })
    }

    pub fn matmul(&self, ctx: &ComputeContext, rhs: &Self) -> TensorResult<Self> {
        if self.inner.storage_format() == StorageFormat::Dense(ScalarDType::F32)
            && rhs.inner.storage_format() == StorageFormat::Dense(ScalarDType::F32)
        {
            return Ok(Self {
                inner: matmul_ex(ctx, &self.inner, &rhs.inner, false, false)?,
            });
        }
        Ok(Self {
            inner: synop_compute::matmul_typed(ctx, &self.inner, &rhs.inner, false)?,
        })
    }

    pub fn add(&self, ctx: &ComputeContext, rhs: &Self) -> TensorResult<Self> {
        Ok(Self {
            inner: binary_broadcast(ctx, &self.inner, &rhs.inner, BinaryBroadcastOp::Add)?,
        })
    }

    pub fn sub(&self, ctx: &ComputeContext, rhs: &Self) -> TensorResult<Self> {
        Ok(Self {
            inner: binary_broadcast(ctx, &self.inner, &rhs.inner, BinaryBroadcastOp::Sub)?,
        })
    }

    pub fn mul(&self, ctx: &ComputeContext, rhs: &Self) -> TensorResult<Self> {
        Ok(Self {
            inner: binary_broadcast(ctx, &self.inner, &rhs.inner, BinaryBroadcastOp::Mul)?,
        })
    }

    pub fn to_f32_vec(&self, ctx: &ComputeContext) -> TensorResult<Vec<f32>> {
        Ok(self.inner.to_f32_vec(ctx)?)
    }

    pub fn to_f64_vec(&self, ctx: &ComputeContext) -> TensorResult<Vec<f64>> {
        let raw = self.inner.to_raw_bytes(ctx)?;
        match self.dtype() {
            ScalarDType::F64 => Ok(raw
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect()),
            ScalarDType::F32 => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
                .collect()),
            _ => {
                let f32v = self.inner.to_f32_vec(ctx)?;
                Ok(f32v.into_iter().map(|x| x as f64).collect())
            }
        }
    }
}
