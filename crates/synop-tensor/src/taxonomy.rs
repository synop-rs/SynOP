//! Simplified `Tensor` taxonomy & custom extension SPI:
//! - **`Tensor` (`UnifiedTensor`)**: top-level abstraction preventing cross-representation op conflicts.
//! - **`TensorType`**: concrete representation branch (`Dense`, `Sparse(SparseLayout)`, `Custom(u32)`).
//! - **`TensorDescriptor`**: extension SPI returning a standard 128B [`TensorMeta`] so developers can
//!   add new custom tensor types without modifying core ABI or runtime dispatch.

use synop_compute::DenseTensor;
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::DeviceHandle;

use crate::meta::{InlineShapeStrides, TensorMeta, TensorResult};
use crate::sparse_spatial::{BsrMatrix, CooMatrix, CscMatrix, CsrMatrix};

/// Sparse storage layout variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SparseLayout {
    Csr,
    Coo,
    Csc,
    Bsr,
}

/// Representation branch of a `Tensor`: `Dense`, `Sparse(SparseLayout)`, or `Custom(tag)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorType {
    Dense,
    Sparse(SparseLayout),
    /// User-defined extension tensor type identified by a custom numeric tag.
    Custom(u32),
}

impl TensorType {
    pub const fn is_dense(self) -> bool {
        matches!(self, Self::Dense)
    }

    pub const fn is_sparse(self) -> bool {
        matches!(self, Self::Sparse(_))
    }

    pub const fn is_custom(self) -> bool {
        matches!(self, Self::Custom(_))
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Sparse(SparseLayout::Csr) => "sparse_csr",
            Self::Sparse(SparseLayout::Coo) => "sparse_coo",
            Self::Sparse(SparseLayout::Csc) => "sparse_csc",
            Self::Sparse(SparseLayout::Bsr) => "sparse_bsr",
            Self::Custom(_) => "custom",
        }
    }
}

/// Extension SPI for implementing new custom `TensorType`s on top of SynOP's 128B [`TensorMeta`] ABI.
pub trait TensorDescriptor {
    fn tensor_type(&self) -> TensorType;
    fn tensor_meta(&self) -> TensorResult<TensorMeta>;
}

/// Helper to build a standard contiguous 128B [`TensorMeta`] from shape and dtype.
pub fn build_tensor_meta(shape: &[i64], dtype: ScalarDType) -> TensorResult<TensorMeta> {
    let inline = InlineShapeStrides::contiguous(shape)?;
    let numel: u64 = shape.iter().map(|&d| d as u64).product();
    let byte_len = numel.saturating_mul(dtype.byte_size() as u64);
    Ok(TensorMeta {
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
    })
}

impl TensorDescriptor for DenseTensor {
    fn tensor_type(&self) -> TensorType {
        TensorType::Dense
    }

    fn tensor_meta(&self) -> TensorResult<TensorMeta> {
        let shape: Vec<i64> = (0..self.rank()).map(|i| self.dims()[i] as i64).collect();
        let mut m = build_tensor_meta(&shape, self.dtype())?;
        m.storage_format = self.storage_format();
        Ok(m)
    }
}

impl TensorDescriptor for CsrMatrix {
    fn tensor_type(&self) -> TensorType {
        TensorType::Sparse(SparseLayout::Csr)
    }
    fn tensor_meta(&self) -> TensorResult<TensorMeta> {
        build_tensor_meta(&[self.rows as i64, self.cols as i64], ScalarDType::F32)
    }
}

impl TensorDescriptor for CooMatrix {
    fn tensor_type(&self) -> TensorType {
        TensorType::Sparse(SparseLayout::Coo)
    }
    fn tensor_meta(&self) -> TensorResult<TensorMeta> {
        build_tensor_meta(&[self.rows as i64, self.cols as i64], ScalarDType::F32)
    }
}

impl TensorDescriptor for CscMatrix {
    fn tensor_type(&self) -> TensorType {
        TensorType::Sparse(SparseLayout::Csc)
    }
    fn tensor_meta(&self) -> TensorResult<TensorMeta> {
        build_tensor_meta(&[self.nrows as i64, self.ncols as i64], ScalarDType::F32)
    }
}

impl TensorDescriptor for BsrMatrix {
    fn tensor_type(&self) -> TensorType {
        TensorType::Sparse(SparseLayout::Bsr)
    }
    fn tensor_meta(&self) -> TensorResult<TensorMeta> {
        build_tensor_meta(
            &[
                (self.block_rows * self.block_r) as i64,
                (self.block_cols * self.block_c) as i64,
            ],
            ScalarDType::F32,
        )
    }
}

/// Top-level `Tensor` abstraction mediating between concrete [`TensorType`] branches (`Dense` / `Sparse`)
/// to prevent cross-representation operation conflicts.
#[derive(Clone)]
pub enum UnifiedTensor {
    Dense(DenseTensor),
    SparseCsr(CsrMatrix),
    SparseCoo(CooMatrix),
    SparseCsc(CscMatrix),
    SparseBsr(BsrMatrix),
}

impl UnifiedTensor {
    pub const fn tensor_type(&self) -> TensorType {
        match self {
            Self::Dense(_) => TensorType::Dense,
            Self::SparseCsr(_) => TensorType::Sparse(SparseLayout::Csr),
            Self::SparseCoo(_) => TensorType::Sparse(SparseLayout::Coo),
            Self::SparseCsc(_) => TensorType::Sparse(SparseLayout::Csc),
            Self::SparseBsr(_) => TensorType::Sparse(SparseLayout::Bsr),
        }
    }

    pub const fn is_dense(&self) -> bool {
        self.tensor_type().is_dense()
    }

    pub const fn is_sparse(&self) -> bool {
        self.tensor_type().is_sparse()
    }

    pub fn shape(&self) -> Vec<usize> {
        match self {
            Self::Dense(d) => (0..d.rank()).map(|i| d.dims()[i]).collect(),
            Self::SparseCsr(m) => vec![m.rows, m.cols],
            Self::SparseCoo(m) => vec![m.rows, m.cols],
            Self::SparseCsc(m) => vec![m.nrows, m.ncols],
            Self::SparseBsr(m) => vec![m.block_rows * m.block_r, m.block_cols * m.block_c],
        }
    }

    pub fn as_dense(&self) -> Option<&DenseTensor> {
        match self {
            Self::Dense(d) => Some(d),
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

impl TensorDescriptor for UnifiedTensor {
    fn tensor_type(&self) -> TensorType {
        UnifiedTensor::tensor_type(self)
    }

    fn tensor_meta(&self) -> TensorResult<TensorMeta> {
        match self {
            Self::Dense(d) => d.tensor_meta(),
            Self::SparseCsr(m) => m.tensor_meta(),
            Self::SparseCoo(m) => m.tensor_meta(),
            Self::SparseCsc(m) => m.tensor_meta(),
            Self::SparseBsr(m) => m.tensor_meta(),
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

#[cfg(test)]
mod tests {
    use synop_compute::ComputeContext;

    use super::*;

    struct CustomRaggedTensor {
        rows: usize,
        cols: usize,
    }

    impl TensorDescriptor for CustomRaggedTensor {
        fn tensor_type(&self) -> TensorType {
            TensorType::Custom(1001)
        }
        fn tensor_meta(&self) -> TensorResult<TensorMeta> {
            build_tensor_meta(&[self.rows as i64, self.cols as i64], ScalarDType::F32)
        }
    }

    #[test]
    fn unified_tensor_and_custom_tensor_descriptor_spi() {
        let ctx = ComputeContext::cpu(2).expect("ctx");
        let d = DenseTensor::from_f32_slice(&ctx, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("dense");
        let u_dense = UnifiedTensor::from(d);
        assert_eq!(u_dense.tensor_type(), TensorType::Dense);
        assert_eq!(u_dense.tensor_meta().expect("meta").numel, 6);

        let t2 = crate::meta::Tensor::from_f32(&ctx, &[2, 2], &[1.0, 0.0, 0.0, 2.0]).expect("t2");
        let csr = CsrMatrix::from_dense(&ctx, &t2, 1e-6).expect("csr");
        let u_sparse = UnifiedTensor::from(csr);
        assert_eq!(u_sparse.tensor_type(), TensorType::Sparse(SparseLayout::Csr));
        assert_eq!(u_sparse.tensor_meta().expect("meta").numel, 4);

        let custom = CustomRaggedTensor { rows: 4, cols: 8 };
        assert_eq!(custom.tensor_type(), TensorType::Custom(1001));
        assert!(custom.tensor_type().is_custom());
        assert_eq!(custom.tensor_meta().expect("custom meta").numel, 32);
    }
}
