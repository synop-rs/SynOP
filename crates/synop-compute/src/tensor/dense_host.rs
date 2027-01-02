//! Typed host-slice I/O (`f32`/`bf16`/`u32`), finiteness guards, reshape, metadata,
//! and zero-copy host slice accessors for [`DenseTensor`].

use std::sync::Arc;

use synop_dtype::{
    validate_mask_safe_dense_bytes, validate_slice_f32, validate_storage_bytes, NonFiniteError,
    QuantScheme, ScalarDType, StorageFormat,
};
use synop_hal::{CopyEndpoint, DeviceBuffer, DeviceHandle, DeviceKind};
use synop_opschema::{LayoutContract, TensorMetaSpec, TensorShapeSpec};

use super::context::{
    f32_slice_to_ne_bytes, f32_vec_from_ne_bytes, u16_slice_to_ne_bytes, u16_vec_from_ne_bytes,
    u32_slice_to_ne_bytes, u32_vec_from_ne_bytes, ComputeContext, ComputeError, ComputeResult,
    FiniteGuardPolicy,
};
use super::dense::DenseTensor;

impl DenseTensor {
    pub fn from_f32_slice(ctx: &ComputeContext, dims: &[i64], data: &[f32]) -> ComputeResult<Self> {
        let t = Self::allocate(ctx, dims, ScalarDType::F32)?;
        if data.len() != t.numel {
            return Err(ComputeError::InvalidArgument(
                "host slice length does not match tensor numel",
            ));
        }
        let byte_len = data.len() * 4;
        if byte_len > 0 {
            let src_bytes = f32_slice_to_ne_bytes(data);
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_bytes, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    /// Constructs a dense `F32` tensor after verifying every element is finite (no `NaN` or `±Inf`).
    pub fn from_f32_slice_finite(
        ctx: &ComputeContext,
        dims: &[i64],
        data: &[f32],
    ) -> ComputeResult<Self> {
        validate_slice_f32(data).map_err(|(index, kind)| ComputeError::NonFinite {
            op: "DenseTensor::from_f32_slice_finite",
            index,
            kind,
        })?;
        Self::from_f32_slice(ctx, dims, data)
    }

    /// Constructs a dense tensor of ANY of the 33 [`ScalarDType`]s from little-endian bytes.
    pub fn from_le_bytes(
        ctx: &ComputeContext,
        dims: &[i64],
        dtype: ScalarDType,
        bytes: &[u8],
    ) -> ComputeResult<Self> {
        let t = Self::allocate(ctx, dims, dtype)?;
        if bytes.len() != t.byte_len() {
            return Err(ComputeError::InvalidArgument(
                "host byte slice length does not match tensor byte_len",
            ));
        }
        if !bytes.is_empty() {
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(bytes, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                bytes.len(),
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    /// Constructs a dense tensor of ANY of the 33 [`ScalarDType`]s after verifying every element
    /// is strictly finite (`!NaN && !±Inf`).
    pub fn from_le_bytes_finite(
        ctx: &ComputeContext,
        dims: &[i64],
        dtype: ScalarDType,
        bytes: &[u8],
    ) -> ComputeResult<Self> {
        let numel = dims.iter().try_fold(1usize, |acc, &d| {
            if d < 0 {
                None
            } else {
                acc.checked_mul(d as usize)
            }
        }).ok_or(ComputeError::InvalidArgument("invalid tensor shape"))?;
        synop_dtype::validate_dense_bytes(dtype, bytes, numel).map_err(|(index, kind)| {
            ComputeError::NonFinite {
                op: "DenseTensor::from_le_bytes_finite",
                index,
                kind,
            }
        })?;
        Self::from_le_bytes(ctx, dims, dtype, bytes)
    }

    /// Validates that EVERY host-accessible element (or quantized block scale/payload) of this
    /// tensor is finite (`!is_nan() && !is_infinite()`) across ALL 33 `ScalarDType`s and ALL 6
    /// `StorageFormat`s (including `BF16`, `F16`, `TF32`, `F32`, `F64`, `F128`, all 9 `FP8`s,
    /// `BC32`/`C32`/`C64`/`C128`/`C256`, `BlockQuantized`, `PackedSubByte`, and `CustomFloat`),
    /// including non-contiguous strided/offset views.
    pub fn assert_finite(&self, op: &'static str) -> ComputeResult<()> {
        if self.numel == 0 {
            return Ok(());
        }
        match self.format {
            StorageFormat::Dense(dt) => {
                if dt == ScalarDType::F32 {
                    if let Ok(vals) = self.as_host_f32() {
                        return validate_slice_f32(vals)
                            .map_err(|(index, kind)| ComputeError::NonFinite { op, index, kind });
                    }
                }
                if let Ok(bytes) = self.as_host_bytes() {
                    return synop_dtype::validate_dense_bytes(dt, bytes, self.numel)
                        .map_err(|(index, kind)| ComputeError::NonFinite { op, index, kind });
                }
                if let Some(bytes) = self.storage.as_host_slice() {
                    let bpe = dt.byte_size();
                    let rank = self.rank();
                    let dims = self.dims();
                    let off_i = self.storage_offset as isize;
                    for idx in 0..self.numel {
                        let mut rem = idx;
                        let mut src_off = off_i;
                        for i in (0..rank).rev() {
                            let c = rem % dims[i];
                            rem /= dims[i];
                            src_off += (c as isize) * (self.strides[i] as isize);
                        }
                        if src_off >= 0 {
                            let b = (src_off as usize) * bpe;
                            if b + bpe <= bytes.len() {
                                if let Some(kind) =
                                    NonFiniteError::classify_scalar_le_bytes(dt, &bytes[b..b + bpe])
                                {
                                    return Err(ComputeError::NonFinite {
                                        op,
                                        index: idx,
                                        kind,
                                    });
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            other => {
                if let Some(bytes) = self.storage.as_host_slice() {
                    validate_storage_bytes(other, bytes, self.numel)
                        .map_err(|(index, kind)| ComputeError::NonFinite { op, index, kind })?;
                }
                Ok(())
            }
        }
    }

    /// Validates that EVERY host-accessible element of this tensor has no `NaN` and no `+Inf`
    /// while permitting `-Inf` (for causal/padding attention masks) across ALL 33 `ScalarDType`s.
    pub fn assert_mask_safe(&self, op: &'static str) -> ComputeResult<()> {
        if self.numel == 0 {
            return Ok(());
        }
        match self.format {
            StorageFormat::Dense(dt) => {
                if let Ok(bytes) = self.as_host_bytes() {
                    return validate_mask_safe_dense_bytes(dt, bytes, self.numel)
                        .map_err(|(index, kind)| ComputeError::NonFinite { op, index, kind });
                }
                if let Some(bytes) = self.storage.as_host_slice() {
                    let bpe = dt.byte_size();
                    let rank = self.rank();
                    let dims = self.dims();
                    let off_i = self.storage_offset as isize;
                    for idx in 0..self.numel {
                        let mut rem = idx;
                        let mut src_off = off_i;
                        for i in (0..rank).rev() {
                            let c = rem % dims[i];
                            rem /= dims[i];
                            src_off += (c as isize) * (self.strides[i] as isize);
                        }
                        if src_off >= 0 {
                            let b = (src_off as usize) * bpe;
                            if b + bpe <= bytes.len() {
                                if let Some(kind) =
                                    NonFiniteError::classify_scalar_le_bytes(dt, &bytes[b..b + bpe])
                                {
                                    if kind != NonFiniteError::NegInfinity {
                                        return Err(ComputeError::NonFinite {
                                            op,
                                            index: idx,
                                            kind,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            _ => self.assert_finite(op),
        }
    }

    /// Context-aware all-dtype finiteness check: validates host memory directly on CPU, or
    /// dispatches `synop_check_finite_dense` on CUDA (8-byte fault readback) and records any
    /// non-finite fault into `ctx.numeric_status()`.
    pub fn assert_finite_on_ctx(
        &self,
        ctx: &ComputeContext,
        op: &'static str,
    ) -> ComputeResult<()> {
        if self.numel == 0 {
            return Ok(());
        }
        let res = if self.storage.as_host_slice().is_some() {
            self.assert_finite(op)
        } else if ctx.device_kind() == DeviceKind::CUDA {
            match self.format {
                StorageFormat::Dense(_) => {
                    if let Some((index, kind)) =
                        crate::kernels::cuda::cuda_check_finite_dense(ctx, self, false)?
                    {
                        Err(ComputeError::NonFinite { op, index, kind })
                    } else {
                        Ok(())
                    }
                }
                other => {
                    let mut host = vec![0u8; self.byte_len()];
                    let nbytes = host.len();
                    if nbytes > 0 {
                        ctx.device().copy_async(
                            ctx.stream().as_ref(),
                            CopyEndpoint::device_buf(self.storage.inner_buf(), 0),
                            CopyEndpoint::host_slice_mut(&mut host, false),
                            nbytes,
                        )?;
                        ctx.synchronize()?;
                    }
                    validate_storage_bytes(other, &host, self.numel)
                        .map_err(|(index, kind)| ComputeError::NonFinite { op, index, kind })
                }
            }
        } else {
            Ok(())
        };
        if let Err(err) = res {
            if let ComputeError::NonFinite { kind, .. } = err {
                ctx.numeric_status().record(0, kind);
            }
            return Err(err);
        }
        Ok(())
    }

    /// Context-aware all-dtype MaskSafe check (rejects `NaN` and `+Inf`, permits `-Inf`).
    pub fn assert_mask_safe_on_ctx(
        &self,
        ctx: &ComputeContext,
        op: &'static str,
    ) -> ComputeResult<()> {
        if self.numel == 0 {
            return Ok(());
        }
        let res = if self.storage.as_host_slice().is_some() {
            self.assert_mask_safe(op)
        } else if ctx.device_kind() == DeviceKind::CUDA {
            match self.format {
                StorageFormat::Dense(_) => {
                    if let Some((index, kind)) =
                        crate::kernels::cuda::cuda_check_finite_dense(ctx, self, true)?
                    {
                        Err(ComputeError::NonFinite { op, index, kind })
                    } else {
                        Ok(())
                    }
                }
                _ => self.assert_finite_on_ctx(ctx, op),
            }
        } else {
            Ok(())
        };
        if let Err(err) = res {
            if let ComputeError::NonFinite { kind, .. } = err {
                ctx.numeric_status().record(0, kind);
            }
            return Err(err);
        }
        Ok(())
    }

    /// Runs [`Self::assert_finite_on_ctx`] only when `ctx.finite_guard_policy() == FiniteGuardPolicy::StrictFinite`.
    #[inline]
    pub fn assert_finite_if_strict(&self, ctx: &ComputeContext, op: &'static str) -> ComputeResult<()> {
        if ctx.finite_guard_policy() == FiniteGuardPolicy::StrictFinite {
            self.assert_finite_on_ctx(ctx, op)?;
        }
        Ok(())
    }

    pub fn to_f32_vec(&self, ctx: &ComputeContext) -> ComputeResult<Vec<f32>> {
        if self.numel == 0 {
            return Ok(Vec::new());
        }
        if !self.is_contiguous() {
            return self.contiguous(ctx)?.to_f32_vec(ctx);
        }
        // Fast host-direct single-allocation path on CPU (avoids 3x copy + sync!)
        if ctx.device_kind() == DeviceKind::CPU {
            if self.dtype == ScalarDType::F32 {
                if let Ok(s) = self.as_host_f32() {
                    return Ok(s.to_vec());
                }
            } else if self.dtype == ScalarDType::BF16 {
                if let Ok(bytes) = self.as_host_bytes() {
                    let mut out = vec![0.0f32; self.numel];
                    crate::kernels::cpu_pool::cpu_parallel_slice_mut(&mut out, 16_384, |start, dc| {
                        let sc = &bytes[start * 2..(start + dc.len()) * 2];
                        for (b2, dst) in sc.chunks_exact(2).zip(dc.iter_mut()) {
                            *dst = synop_dtype::bf16_bits_to_f32_fast(u16::from_ne_bytes([b2[0], b2[1]]));
                        }
                    });
                    return Ok(out);
                }
            } else if self.dtype == ScalarDType::F16 {
                if let Ok(bytes) = self.as_host_bytes() {
                    let mut out = vec![0.0f32; self.numel];
                    crate::kernels::cpu_pool::cpu_parallel_slice_mut(&mut out, 16_384, |start, dc| {
                        let sc = &bytes[start * 2..(start + dc.len()) * 2];
                        for (b2, dst) in sc.chunks_exact(2).zip(dc.iter_mut()) {
                            *dst = synop_dtype::f16_bits_to_f32_fast(u16::from_ne_bytes([b2[0], b2[1]]));
                        }
                    });
                    return Ok(out);
                }
            }
        }
        if self.dtype != ScalarDType::F32 {
            if matches!(
                self.dtype,
                ScalarDType::BF16 | ScalarDType::F16 | ScalarDType::F64
            ) {
                return self.cast(ctx, ScalarDType::F32)?.to_f32_vec(ctx);
            }
            return Err(ComputeError::InvalidArgument("tensor is not ScalarDType::F32"));
        }
        let byte_len = self.numel * 4;
        let mut raw = vec![0u8; byte_len];
        ctx.device().copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::device_buf(self.storage.inner_buf(), 0),
            CopyEndpoint::host_slice_mut(&mut raw, false),
            byte_len,
        )?;
        ctx.synchronize()?;
        Ok(f32_vec_from_ne_bytes(&raw))
    }

    pub fn zeros_f32(ctx: &ComputeContext, dims: &[i64]) -> ComputeResult<Self> {
        let shape = TensorShapeSpec::from_concrete(dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("zeros numel overflow"))?
            as usize;
        let zeros = vec![0.0f32; numel];
        Self::from_f32_slice(ctx, dims, &zeros)
    }

    pub fn from_bf16_slice(ctx: &ComputeContext, dims: &[i64], data: &[u16]) -> ComputeResult<Self> {
        let t = Self::allocate(ctx, dims, ScalarDType::BF16)?;
        if data.len() != t.numel {
            return Err(ComputeError::InvalidArgument(
                "BF16 slice length does not match tensor numel",
            ));
        }
        let byte_len = data.len() * 2;
        if byte_len > 0 {
            let src_bytes = u16_slice_to_ne_bytes(data);
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_bytes, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    pub fn to_bf16_vec(&self, ctx: &ComputeContext) -> ComputeResult<Vec<u16>> {
        if self.dtype != ScalarDType::BF16 {
            return Err(ComputeError::InvalidArgument("tensor is not ScalarDType::BF16"));
        }
        if !self.is_contiguous() {
            return self.contiguous(ctx)?.to_bf16_vec(ctx);
        }
        let byte_len = self.numel * 2;
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; byte_len];
        ctx.device().copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::device_buf(self.storage.inner_buf(), 0),
            CopyEndpoint::host_slice_mut(&mut raw, false),
            byte_len,
        )?;
        ctx.synchronize()?;
        Ok(u16_vec_from_ne_bytes(&raw))
    }

    pub fn from_u32_slice(ctx: &ComputeContext, dims: &[i64], data: &[u32]) -> ComputeResult<Self> {
        let t = Self::allocate(ctx, dims, ScalarDType::U32)?;
        if data.len() != t.numel {
            return Err(ComputeError::InvalidArgument(
                "U32 slice length does not match tensor numel",
            ));
        }
        let byte_len = data.len() * 4;
        if byte_len > 0 {
            let src_bytes = u32_slice_to_ne_bytes(data);
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_bytes, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    pub fn to_u32_vec(&self, ctx: &ComputeContext) -> ComputeResult<Vec<u32>> {
        if self.dtype != ScalarDType::U32 {
            return Err(ComputeError::InvalidArgument("tensor is not ScalarDType::U32"));
        }
        if !self.is_contiguous() {
            return self.contiguous(ctx)?.to_u32_vec(ctx);
        }
        let byte_len = self.numel * 4;
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; byte_len];
        ctx.device().copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::device_buf(self.storage.inner_buf(), 0),
            CopyEndpoint::host_slice_mut(&mut raw, false),
            byte_len,
        )?;
        ctx.synchronize()?;
        Ok(u32_vec_from_ne_bytes(&raw))
    }

    /// Zero-copy view reshape sharing the exact underlying `Arc<PooledBuffer>`.
    pub fn reshape(&self, new_dims: &[i64]) -> ComputeResult<Self> {
        if !self.is_contiguous() {
            return Err(ComputeError::InvalidArgument(
                "reshape/view requires a contiguous tensor; call contiguous() first",
            ));
        }
        let shape = TensorShapeSpec::from_concrete(new_dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("reshape numel overflow"))?
            as usize;
        if numel != self.numel {
            return Err(ComputeError::InvalidArgument("reshape numel mismatch"));
        }
        let strides = shape
            .contiguous_strides()
            .ok_or(ComputeError::InvalidArgument("symbolic reshape"))?;
        Ok(Self {
            meta: TensorMetaSpec {
                shape,
                format: self.format,
                layout: LayoutContract::Contiguous,
            },
            strides,
            storage_offset: self.storage_offset,
            numel,
            dtype: self.dtype,
            format: self.format,
            byte_len: self.byte_len,
            storage: Arc::clone(&self.storage),
            quant_scales: self.quant_scales.clone(),
            quant_scale_count: self.quant_scale_count,
            quant_tensor_scale: self.quant_tensor_scale,
            immutable: self.immutable,
        })
    }

    /// Returns `true` if this tensor has zero storage offset and standard row-major contiguous strides.
    pub fn is_contiguous(&self) -> bool {
        if self.storage_offset != 0 {
            return false;
        }
        if self.numel <= 1 {
            return true;
        }
        let rank = self.rank();
        let dims = self.dims();
        let mut expected = 1i64;
        for d in (0..rank).rev() {
            let dim = dims[d];
            if dim > 1 {
                if self.strides[d] != expected {
                    return false;
                }
                expected *= dim as i64;
            }
        }
        true
    }

    pub const fn storage_offset(&self) -> usize {
        self.storage_offset
    }

    pub fn strides_slice(&self) -> &[i64] {
        &self.strides[..self.rank()]
    }

    /// Detects if this tensor is a zero-copy transpose of the last 2 dimensions of a contiguous tensor
    /// (`storage_offset == 0`, batch dims contiguous, `strides[rank-1] == dims[rank-2]`, `strides[rank-2] == 1`).
    /// Returns the underlying contiguous untransposed view in O(1) so `matmul` can pass `transpose_b = true` with 0 copy!
    pub fn as_contiguous_last2_transposed(&self) -> Option<Self> {
        let rank = self.rank();
        if rank < 2 || self.storage_offset != 0 || !self.is_dense() {
            return None;
        }
        let dims = self.dims();
        let m = dims[rank - 2];
        let n = dims[rank - 1];
        if m == 0 || n == 0 {
            return None;
        }
        if self.strides[rank - 2] != 1 || (n > 1 && self.strides[rank - 1] != m as i64) {
            return None;
        }
        let mut expected = (m * n) as i64;
        for d in (0..rank - 2).rev() {
            if dims[d] > 1 {
                if self.strides[d] != expected {
                    return None;
                }
                expected *= dims[d] as i64;
            }
        }
        let mut base_dims = Vec::with_capacity(rank);
        for &dim in &dims[..rank - 2] {
            base_dims.push(dim as i64);
        }
        base_dims.push(n as i64);
        base_dims.push(m as i64);
        let shape = TensorShapeSpec::from_concrete(&base_dims).ok()?;
        let strides = shape.contiguous_strides()?;
        Some(Self {
            meta: TensorMetaSpec {
                shape,
                format: self.format,
                layout: LayoutContract::Contiguous,
            },
            strides,
            storage_offset: 0,
            numel: self.numel,
            dtype: self.dtype,
            format: self.format,
            byte_len: self.byte_len,
            storage: Arc::clone(&self.storage),
            quant_scales: self.quant_scales.clone(),
            quant_scale_count: self.quant_scale_count,
            quant_tensor_scale: self.quant_tensor_scale,
            immutable: self.immutable,
        })
    }

    /// O(1) zero-copy strided transpose view swapping `dim0` and `dim1`.
    pub fn transpose_view(&self, dim0: usize, dim1: usize) -> ComputeResult<Self> {
        let rank = self.rank();
        if dim0 >= rank || dim1 >= rank {
            return Err(ComputeError::InvalidArgument("transpose_view: dim out of range"));
        }
        let mut perm: Vec<usize> = (0..rank).collect();
        perm.swap(dim0, dim1);
        self.permute_view(&perm)
    }

    /// O(1) zero-copy strided permutation view sharing the underlying `Arc<PooledBuffer>`.
    pub fn permute_view(&self, perm: &[usize]) -> ComputeResult<Self> {
        let rank = self.rank();
        if perm.len() != rank {
            return Err(ComputeError::InvalidArgument("permute_view: perm length mismatch"));
        }
        let mut seen = [false; 8];
        let dims = self.dims();
        let mut new_dims = Vec::with_capacity(rank);
        let mut new_strides = [0i64; 8];
        for (i, &p) in perm.iter().enumerate() {
            if p >= rank || seen[p] {
                return Err(ComputeError::InvalidArgument("permute_view: invalid permutation"));
            }
            seen[p] = true;
            new_dims.push(dims[p] as i64);
            new_strides[i] = self.strides[p];
        }
        let shape = TensorShapeSpec::from_concrete(&new_dims)?;
        let mut view = Self {
            meta: TensorMetaSpec {
                shape,
                format: self.format,
                layout: LayoutContract::AnyStrided,
            },
            strides: new_strides,
            storage_offset: self.storage_offset,
            numel: self.numel,
            dtype: self.dtype,
            format: self.format,
            byte_len: self.byte_len,
            storage: Arc::clone(&self.storage),
            quant_scales: self.quant_scales.clone(),
            quant_scale_count: self.quant_scale_count,
            quant_tensor_scale: self.quant_tensor_scale,
            immutable: self.immutable,
        };
        if view.is_contiguous() {
            view.meta.layout = LayoutContract::Contiguous;
        }
        Ok(view)
    }

    /// O(1) zero-copy strided slice view along `dim` with `[start, end)` and `step >= 1`.
    pub fn slice_view(&self, dim: usize, start: usize, end: usize, step: usize) -> ComputeResult<Self> {
        let rank = self.rank();
        if dim >= rank || step == 0 {
            return Err(ComputeError::InvalidArgument("slice_view: invalid dim or step=0"));
        }
        let dims = self.dims();
        let d_len = dims[dim];
        let s = start.min(d_len);
        let e = end.min(d_len);
        let new_len = if e > s { (e - s).div_ceil(step) } else { 0 };
        let mut new_dims: Vec<i64> = (0..rank).map(|i| dims[i] as i64).collect();
        new_dims[dim] = new_len as i64;
        let mut new_strides = self.strides;
        new_strides[dim] = self.strides[dim] * (step as i64);
        let new_offset = self.storage_offset + (s as i64 * self.strides[dim]) as usize;
        let shape = TensorShapeSpec::from_concrete(&new_dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("slice_view numel overflow"))? as usize;
        let byte_len = match self.format {
            StorageFormat::Dense(dt) => numel * dt.byte_size(),
            _ => self.byte_len,
        };
        let mut view = Self {
            meta: TensorMetaSpec {
                shape,
                format: self.format,
                layout: LayoutContract::AnyStrided,
            },
            strides: new_strides,
            storage_offset: new_offset,
            numel,
            dtype: self.dtype,
            format: self.format,
            byte_len,
            storage: Arc::clone(&self.storage),
            quant_scales: self.quant_scales.clone(),
            quant_scale_count: self.quant_scale_count,
            quant_tensor_scale: self.quant_tensor_scale,
            immutable: self.immutable,
        };
        if view.is_contiguous() {
            view.meta.layout = LayoutContract::Contiguous;
        }
        Ok(view)
    }

    /// O(1) zero-copy broadcast view (`expand`) setting stride=0 on broadcast dimensions!
    pub fn expand_view(&self, new_dims: &[i64]) -> ComputeResult<Self> {
        let old_rank = self.rank();
        let new_rank = new_dims.len();
        if new_rank < old_rank || new_rank > 8 {
            return Err(ComputeError::InvalidArgument("expand_view: invalid target rank"));
        }
        let old_dims = self.dims();
        let pad = new_rank - old_rank;
        let mut resolved_dims = Vec::with_capacity(new_rank);
        let mut new_strides = [0i64; 8];
        for i in 0..new_rank {
            let req = new_dims[i];
            if i < pad {
                if req < 0 {
                    return Err(ComputeError::InvalidArgument("expand_view: -1 invalid on new leading dim"));
                }
                resolved_dims.push(req);
                new_strides[i] = 0;
            } else {
                let od = old_dims[i - pad] as i64;
                let target = if req == -1 { od } else { req };
                if target == od {
                    resolved_dims.push(target);
                    new_strides[i] = self.strides[i - pad];
                } else if od == 1 {
                    resolved_dims.push(target);
                    new_strides[i] = 0;
                } else {
                    return Err(ComputeError::InvalidArgument(
                        "expand_view: can only expand singleton dimensions",
                    ));
                }
            }
        }
        let shape = TensorShapeSpec::from_concrete(&resolved_dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("expand_view numel overflow"))? as usize;
        let byte_len = match self.format {
            StorageFormat::Dense(dt) => numel * dt.byte_size(),
            _ => self.byte_len,
        };
        let mut view = Self {
            meta: TensorMetaSpec {
                shape,
                format: self.format,
                layout: LayoutContract::AnyStrided,
            },
            strides: new_strides,
            storage_offset: self.storage_offset,
            numel,
            dtype: self.dtype,
            format: self.format,
            byte_len,
            storage: Arc::clone(&self.storage),
            quant_scales: self.quant_scales.clone(),
            quant_scale_count: self.quant_scale_count,
            quant_tensor_scale: self.quant_tensor_scale,
            immutable: self.immutable,
        };
        if view.is_contiguous() {
            view.meta.layout = LayoutContract::Contiguous;
        }
        Ok(view)
    }

    /// Materializes a contiguous copy if non-contiguous; O(1) clone if already contiguous.
    pub fn contiguous(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }
        crate::tensor::make_contiguous(ctx, self)
    }

    /// Zero-allocation borrow if already contiguous (`storage_offset == 0` and row-major strides),
    /// or materializes a contiguous copy on `ctx` otherwise.
    #[inline]
    pub fn as_contiguous<'a>(
        &'a self,
        ctx: &ComputeContext,
    ) -> ComputeResult<std::borrow::Cow<'a, Self>> {
        if self.is_contiguous() {
            Ok(std::borrow::Cow::Borrowed(self))
        } else {
            Ok(std::borrow::Cow::Owned(crate::tensor::make_contiguous(ctx, self)?))
        }
    }

    pub const fn meta(&self) -> TensorMetaSpec {
        self.meta
    }

    pub const fn storage_format(&self) -> StorageFormat {
        self.format
    }

    pub const fn is_dense(&self) -> bool {
        self.format.as_dense().is_some()
    }

    pub const fn quant_scheme(&self) -> Option<QuantScheme> {
        self.format.as_quant_scheme()
    }

    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn quant_scales_buf(&self) -> Option<&dyn DeviceBuffer> {
        self.quant_scales.as_ref().map(|b| b.inner_buf())
    }

    pub const fn quant_scale_count(&self) -> usize {
        self.quant_scale_count
    }

    pub const fn quant_tensor_scale(&self) -> Option<f32> {
        self.quant_tensor_scale
    }

    pub fn as_host_bytes(&self) -> ComputeResult<&[u8]> {
        if !self.is_contiguous() {
            return Err(ComputeError::InvalidArgument(
                "as_host_bytes requires a contiguous tensor with zero storage offset",
            ));
        }
        let bytes = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?;
        Ok(&bytes[..self.byte_len])
    }

    pub(crate) fn as_host_bytes_mut(&mut self) -> ComputeResult<&mut [u8]> {
        if !self.is_contiguous() {
            return Err(ComputeError::InvalidArgument(
                "as_host_bytes_mut requires a contiguous tensor with zero storage offset",
            ));
        }
        if self.immutable {
            return Err(ComputeError::InvalidArgument(
                "cannot obtain mutable host bytes from immutable tensor",
            ));
        }
        let len = self.byte_len;
        let host_len = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?
            .len();
        if host_len < len {
            return Err(ComputeError::InvalidArgument(
                "host buffer shorter than tensor byte_len",
            ));
        }
        if len == 0 {
            return Ok(&mut []);
        }
        let ptr = self.storage.raw_ptr() as *mut u8;
        if ptr.is_null() {
            return Err(ComputeError::InvalidArgument(
                "host buffer returned null pointer for non-empty tensor",
            ));
        }
        // SAFETY: `self.storage.as_host_slice()` verified the underlying CPU/UMA buffer is valid
        // host memory of at least `len` bytes, `ptr` is non-null, and `as_host_bytes_mut` is
        // crate-internal to kernels holding exclusive `&mut DenseTensor` write access for the
        // lifetime of the returned borrow.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    pub const fn shape(&self) -> TensorShapeSpec {
        self.meta.shape
    }

    pub fn dims(&self) -> [usize; 8] {
        let mut d = [0usize; 8];
        for i in 0..(self.meta.shape.rank() as usize) {
            d[i] = self.meta.shape.dims[i].as_concrete().unwrap_or(0) as usize;
        }
        d
    }

    pub const fn rank(&self) -> usize {
        self.meta.shape.rank() as usize
    }

    pub const fn strides(&self) -> [i64; 8] {
        self.strides
    }

    pub const fn numel(&self) -> usize {
        self.numel
    }

    pub const fn dtype(&self) -> ScalarDType {
        self.dtype
    }

    pub fn device(&self) -> DeviceHandle {
        self.storage.device()
    }

    pub fn buffer(&self) -> &dyn DeviceBuffer {
        self.storage.inner_buf()
    }

    /// Marks this tensor's storage as used by an external stream (e.g., async NCCL or D2H offload),
    /// deferring allocator reuse until that stream completes.
    pub fn record_stream(&self, stream: &dyn synop_hal::ExecutionStream) -> ComputeResult<()> {
        self.storage.record_stream(stream)?;
        if let Some(scales) = &self.quant_scales {
            scales.record_stream(stream)?;
        }
        Ok(())
    }

    /// Direct zero-copy `&[f32]` host view when tensor resides on CPU/UMA and is contiguous.
    pub fn as_host_f32(&self) -> ComputeResult<&[f32]> {
        if !self.is_contiguous() {
            return Err(ComputeError::InvalidArgument(
                "as_host_f32 requires a contiguous tensor with zero storage offset",
            ));
        }
        if self.dtype != ScalarDType::F32 {
            return Err(ComputeError::InvalidArgument("expected F32 tensor"));
        }
        let bytes = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?;
        let expected_bytes = self
            .numel
            .checked_mul(core::mem::size_of::<f32>())
            .ok_or(ComputeError::InvalidArgument("f32 byte length overflow"))?;
        if bytes.len() < expected_bytes || bytes.len() % core::mem::size_of::<f32>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for f32 slice",
            ));
        }
        if self.numel == 0 {
            return Ok(&[]);
        }
        let ptr = bytes.as_ptr();
        if ptr.align_offset(core::mem::align_of::<f32>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer is not 4-byte aligned for f32 slice",
            ));
        }
        // SAFETY: `ptr` comes from a live `&[u8]` slice of at least `self.numel * 4` initialized
        // bytes, `ptr` is verified 4-byte aligned (`align_offset == 0`), `bytes.len() % 4 == 0`,
        // and all bit patterns are valid `f32` values.
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const f32, self.numel) })
    }

    /// Direct zero-copy `&mut [f32]` host view for CPU/UMA output/in-place tensors.
    pub(crate) fn as_host_f32_mut(&mut self) -> ComputeResult<&mut [f32]> {
        if !self.is_contiguous() {
            return Err(ComputeError::InvalidArgument(
                "as_host_f32_mut requires a contiguous tensor with zero storage offset",
            ));
        }
        if self.immutable {
            return Err(ComputeError::InvalidArgument(
                "cannot obtain mutable f32 slice from immutable tensor",
            ));
        }
        if self.dtype != ScalarDType::F32 {
            return Err(ComputeError::InvalidArgument("expected F32 tensor"));
        }
        let numel = self.numel;
        let expected_bytes = numel
            .checked_mul(core::mem::size_of::<f32>())
            .ok_or(ComputeError::InvalidArgument("f32 byte length overflow"))?;
        let host_len = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?
            .len();
        if host_len < expected_bytes || host_len % core::mem::size_of::<f32>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for mutable f32 slice",
            ));
        }
        if numel == 0 {
            return Ok(&mut []);
        }
        let ptr = self.storage.raw_ptr() as *mut u8;
        if ptr.is_null() || ptr.align_offset(core::mem::align_of::<f32>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer pointer is null or not 4-byte aligned for mutable f32 slice",
            ));
        }
        // SAFETY: `self.storage.as_host_slice()` verified valid host memory of at least
        // `numel * 4` bytes with `host_len % 4 == 0`, `ptr` is non-null and 4-byte aligned,
        // every bit pattern is valid `f32`, and crate-internal callers hold `&mut DenseTensor`
        // without concurrent readers during the kernel execution.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, numel) })
    }

    pub fn as_host_u16(&self) -> ComputeResult<&[u16]> {
        if !self.is_contiguous() {
            return Err(ComputeError::InvalidArgument(
                "as_host_u16 requires a contiguous tensor with zero storage offset",
            ));
        }
        if self.dtype != ScalarDType::BF16 {
            return Err(ComputeError::InvalidArgument("expected BF16 tensor"));
        }
        let bytes = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?;
        let expected_bytes = self
            .numel
            .checked_mul(core::mem::size_of::<u16>())
            .ok_or(ComputeError::InvalidArgument("u16 byte length overflow"))?;
        if bytes.len() < expected_bytes || bytes.len() % core::mem::size_of::<u16>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for u16 slice",
            ));
        }
        if self.numel == 0 {
            return Ok(&[]);
        }
        let ptr = bytes.as_ptr();
        if ptr.align_offset(core::mem::align_of::<u16>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer is not 2-byte aligned for u16 slice",
            ));
        }
        // SAFETY: `ptr` comes from a live `&[u8]` slice of at least `self.numel * 2` initialized
        // bytes, `ptr` is verified 2-byte aligned (`align_offset == 0`), `bytes.len() % 2 == 0`,
        // and all bit patterns are valid `u16` values.
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const u16, self.numel) })
    }

    pub(crate) fn as_host_u16_mut(&mut self) -> ComputeResult<&mut [u16]> {
        if !self.is_contiguous() {
            return Err(ComputeError::InvalidArgument(
                "as_host_u16_mut requires a contiguous tensor with zero storage offset",
            ));
        }
        if self.immutable {
            return Err(ComputeError::InvalidArgument(
                "cannot obtain mutable u16 slice from immutable tensor",
            ));
        }
        if self.dtype != ScalarDType::BF16 {
            return Err(ComputeError::InvalidArgument("expected BF16 tensor"));
        }
        let numel = self.numel;
        let expected_bytes = numel
            .checked_mul(core::mem::size_of::<u16>())
            .ok_or(ComputeError::InvalidArgument("u16 byte length overflow"))?;
        let host_len = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?
            .len();
        if host_len < expected_bytes || host_len % core::mem::size_of::<u16>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for mutable u16 slice",
            ));
        }
        if numel == 0 {
            return Ok(&mut []);
        }
        let ptr = self.storage.raw_ptr() as *mut u8;
        if ptr.is_null() || ptr.align_offset(core::mem::align_of::<u16>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer pointer is null or not 2-byte aligned for mutable u16 slice",
            ));
        }
        // SAFETY: `self.storage.as_host_slice()` verified valid host memory of at least
        // `numel * 2` bytes with `host_len % 2 == 0`, `ptr` is non-null and 2-byte aligned,
        // every bit pattern is valid `u16`, and crate-internal callers hold `&mut DenseTensor`
        // without concurrent readers during the kernel execution.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr as *mut u16, numel) })
    }

    pub fn as_host_u32(&self) -> ComputeResult<&[u32]> {
        if !self.is_contiguous() {
            return Err(ComputeError::InvalidArgument(
                "as_host_u32 requires a contiguous tensor with zero storage offset",
            ));
        }
        if self.dtype != ScalarDType::U32 {
            return Err(ComputeError::InvalidArgument("expected U32 tensor"));
        }
        let bytes = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?;
        let expected_bytes = self
            .numel
            .checked_mul(core::mem::size_of::<u32>())
            .ok_or(ComputeError::InvalidArgument("u32 byte length overflow"))?;
        if bytes.len() < expected_bytes || bytes.len() % core::mem::size_of::<u32>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for u32 slice",
            ));
        }
        if self.numel == 0 {
            return Ok(&[]);
        }
        let ptr = bytes.as_ptr();
        if ptr.align_offset(core::mem::align_of::<u32>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer is not 4-byte aligned for u32 slice",
            ));
        }
        // SAFETY: `ptr` comes from a live `&[u8]` slice of at least `self.numel * 4` initialized
        // bytes, `ptr` is verified 4-byte aligned (`align_offset == 0`), `bytes.len() % 4 == 0`,
        // and all bit patterns are valid `u32` values.
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const u32, self.numel) })
    }

    pub(crate) fn as_host_u32_mut(&mut self) -> ComputeResult<&mut [u32]> {
        if !self.is_contiguous() {
            return Err(ComputeError::InvalidArgument(
                "as_host_u32_mut requires a contiguous tensor with zero storage offset",
            ));
        }
        if self.immutable {
            return Err(ComputeError::InvalidArgument(
                "cannot obtain mutable u32 slice from immutable tensor",
            ));
        }
        if self.dtype != ScalarDType::U32 {
            return Err(ComputeError::InvalidArgument("expected U32 tensor"));
        }
        let numel = self.numel;
        let expected_bytes = numel
            .checked_mul(core::mem::size_of::<u32>())
            .ok_or(ComputeError::InvalidArgument("u32 byte length overflow"))?;
        let host_len = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?
            .len();
        if host_len < expected_bytes || host_len % core::mem::size_of::<u32>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for mutable u32 slice",
            ));
        }
        if numel == 0 {
            return Ok(&mut []);
        }
        let ptr = self.storage.raw_ptr() as *mut u8;
        if ptr.is_null() || ptr.align_offset(core::mem::align_of::<u32>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer pointer is null or not 4-byte aligned for mutable u32 slice",
            ));
        }
        // SAFETY: `self.storage.as_host_slice()` verified valid host memory of at least
        // `numel * 4` bytes with `host_len % 4 == 0`, `ptr` is non-null and 4-byte aligned,
        // every bit pattern is valid `u32`, and crate-internal callers hold `&mut DenseTensor`
        // without concurrent readers during the kernel execution.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr as *mut u32, numel) })
    }
}
