//! Unified `Tensor` taxonomy: `TensorType`, `SparseLayout`, `MetaTensor`, and `UnifiedTensor`.
//!
//! Places dense tensors, sparse formats (`CSR`, `COO`, `CSC`, `BSR`), and zero-storage
//! `MetaTensor` descriptors under a single explicit classification model.

use synop_compute::DenseTensor;
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::DeviceHandle;

use crate::meta::{InlineShapeStrides, TensorMeta, TensorResult};
use crate::sparse_spatial::{BsrMatrix, CooMatrix, CscMatrix, CsrMatrix};

/// Sparse storage layout variants belonging to the `Tensor` family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SparseLayout {
    Csr,
    Coo,
    Csc,
    Bsr,
}

/// Explicit representation type of a tensor within the unified `Tensor` taxonomy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorType {
    Dense,
    Sparse(SparseLayout),
    Meta,
}

impl TensorType {
    pub const fn is_dense(self) -> bool {
        matches!(self, Self::Dense)
    }

    pub const fn is_sparse(self) -> bool {
        matches!(self, Self::Sparse(_))
    }

    pub const fn is_meta(self) -> bool {
        matches!(self, Self::Meta)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Sparse(SparseLayout::Csr) => "sparse_csr",
            Self::Sparse(SparseLayout::Coo) => "sparse_coo",
            Self::Sparse(SparseLayout::Csc) => "sparse_csc",
            Self::Sparse(SparseLayout::Bsr) => "sparse_bsr",
            Self::Meta => "meta",
        }
    }
}

/// Zero-storage metadata tensor carrying exact shape, strides, dtype, and device layout (`128 B`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetaTensor {
    meta: TensorMeta,
}

impl MetaTensor {
    /// Creates a contiguous `MetaTensor` without allocating any backing buffer.
    pub fn new(shape: &[i64], dtype: ScalarDType) -> TensorResult<Self> {
        let inline = InlineShapeStrides::contiguous(shape)?;
        let numel: u64 = shape.iter().map(|&d| d as u64).product();
        let byte_len = numel.saturating_mul(dtype.byte_size() as u64);
        let meta = TensorMeta {
            inline,
            numel,
            byte_offset: 0,
            byte_len,
            device: DeviceHandle::cpu(0),
            storage_format: StorageFormat::Dense(dtype),
            rank: shape.len() as u8,
            is_contiguous: true,
            is_conjugated: false,
            is_negated: false,
            flags: 0,
        };
        Ok(Self { meta })
    }

    /// Extracts a zero-storage `MetaTensor` descriptor from an existing [`DenseTensor`].
    pub fn from_dense(dense: &DenseTensor) -> TensorResult<Self> {
        let shape: Vec<i64> = (0..dense.rank()).map(|i| dense.dims()[i] as i64).collect();
        let mut mt = Self::new(&shape, dense.dtype())?;
        mt.meta.storage_format = dense.storage_format();
        Ok(mt)
    }

    pub const fn meta(&self) -> &TensorMeta {
        &self.meta
    }

    pub const fn tensor_type(&self) -> TensorType {
        TensorType::Meta
    }

    pub fn shape(&self) -> Vec<usize> {
        (0..self.meta.rank as usize)
            .map(|i| self.meta.inline.dims[i] as usize)
            .collect()
    }

    pub fn strides(&self) -> Vec<i64> {
        (0..self.meta.rank as usize)
            .map(|i| self.meta.inline.strides[i])
            .collect()
    }

    pub const fn numel(&self) -> u64 {
        self.meta.numel
    }

    pub const fn byte_len(&self) -> u64 {
        self.meta.byte_len
    }

    pub const fn storage_format(&self) -> StorageFormat {
        self.meta.storage_format
    }
}

/// Unified `Tensor` representation covering dense, sparse (`CSR`/`COO`/`CSC`/`BSR`), and `MetaTensor`.
#[derive(Clone)]
pub enum UnifiedTensor {
    Dense(DenseTensor),
    SparseCsr(CsrMatrix),
    SparseCoo(CooMatrix),
    SparseCsc(CscMatrix),
    SparseBsr(BsrMatrix),
    Meta(MetaTensor),
}

impl UnifiedTensor {
    pub const fn tensor_type(&self) -> TensorType {
        match self {
            Self::Dense(_) => TensorType::Dense,
            Self::SparseCsr(_) => TensorType::Sparse(SparseLayout::Csr),
            Self::SparseCoo(_) => TensorType::Sparse(SparseLayout::Coo),
            Self::SparseCsc(_) => TensorType::Sparse(SparseLayout::Csc),
            Self::SparseBsr(_) => TensorType::Sparse(SparseLayout::Bsr),
            Self::Meta(_) => TensorType::Meta,
        }
    }

    pub const fn is_dense(&self) -> bool {
        self.tensor_type().is_dense()
    }

    pub const fn is_sparse(&self) -> bool {
        self.tensor_type().is_sparse()
    }

    pub const fn is_meta(&self) -> bool {
        self.tensor_type().is_meta()
    }

    pub fn shape(&self) -> Vec<usize> {
        match self {
            Self::Dense(d) => (0..d.rank()).map(|i| d.dims()[i]).collect(),
            Self::SparseCsr(m) => vec![m.rows, m.cols],
            Self::SparseCoo(m) => vec![m.rows, m.cols],
            Self::SparseCsc(m) => vec![m.nrows, m.ncols],
            Self::SparseBsr(m) => vec![m.block_rows * m.block_r, m.block_cols * m.block_c],
            Self::Meta(m) => m.shape(),
        }
    }

    pub fn as_dense(&self) -> Option<&DenseTensor> {
        match self {
            Self::Dense(d) => Some(d),
            _ => None,
        }
    }

    pub fn as_meta(&self) -> Option<&MetaTensor> {
        match self {
            Self::Meta(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_csr(&self) -> Option<&CsrMatrix> {
        match self {
            Self::SparseCsr(m) => Some(m),
            _ => None,
        }
    }
}

impl From<DenseTensor> for UnifiedTensor {
    fn from(v: DenseTensor) -> Self {
        Self::Dense(v)
    }
}

impl From<CsrMatrix> for UnifiedTensor {
    fn from(v: CsrMatrix) -> Self {
        Self::SparseCsr(v)
    }
}

impl From<CooMatrix> for UnifiedTensor {
    fn from(v: CooMatrix) -> Self {
        Self::SparseCoo(v)
    }
}

impl From<CscMatrix> for UnifiedTensor {
    fn from(v: CscMatrix) -> Self {
        Self::SparseCsc(v)
    }
}

impl From<BsrMatrix> for UnifiedTensor {
    fn from(v: BsrMatrix) -> Self {
        Self::SparseBsr(v)
    }
}

impl From<MetaTensor> for UnifiedTensor {
    fn from(v: MetaTensor) -> Self {
        Self::Meta(v)
    }
}

#[cfg(test)]
mod tests {
    use synop_compute::ComputeContext;

    use super::*;

    #[test]
    fn unified_tensor_classifies_dense_sparse_and_meta() {
        let ctx = ComputeContext::cpu(2).expect("ctx");
        let d = DenseTensor::from_f32_slice(&ctx, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("dense");
        let meta = MetaTensor::from_dense(&d).expect("meta");
        assert_eq!(meta.tensor_type(), TensorType::Meta);
        assert_eq!(meta.shape(), vec![2, 3]);
        assert_eq!(meta.numel(), 6);

        let t2 = crate::meta::Tensor::from_f32(&ctx, &[2, 2], &[1.0, 0.0, 0.0, 2.0]).expect("t2");
        let csr = CsrMatrix::from_dense(&ctx, &t2, 1e-6).expect("csr");

        let u_dense = UnifiedTensor::from(d);
        let u_sparse = UnifiedTensor::from(csr);
        let u_meta = UnifiedTensor::from(meta);

        assert_eq!(u_dense.tensor_type(), TensorType::Dense);
        assert!(u_dense.is_dense());
        assert_eq!(u_sparse.tensor_type(), TensorType::Sparse(SparseLayout::Csr));
        assert!(u_sparse.is_sparse());
        assert_eq!(u_meta.tensor_type(), TensorType::Meta);
        assert!(u_meta.is_meta());
        assert_eq!(u_meta.shape(), vec![2, 3]);
    }
}
