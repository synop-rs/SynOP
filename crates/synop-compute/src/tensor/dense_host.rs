//! Typed host-slice I/O (`f32`/`bf16`/`u32`), finiteness guards, reshape, metadata,
//! and zero-copy host slice accessors for [`DenseTensor`].

use std::sync::Arc;

use synop_dtype::{
    validate_slice_f32, validate_slice_f64, QuantScheme, ScalarDType, StorageFormat,
};
use synop_hal::{CopyEndpoint, DeviceBuffer, DeviceHandle, DeviceKind};
use synop_opschema::{TensorMetaSpec, TensorShapeSpec};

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

    /// Validates that all host-accessible `F32` / `F64` elements of this tensor are finite
    /// (`!is_nan() && !is_infinite()`), returning `Err(ComputeError::NonFinite { op, index, kind })`
    /// on the first offending element.
    pub fn assert_finite(&self, op: &'static str) -> ComputeResult<()> {
        match self.format {
            StorageFormat::Dense(ScalarDType::F32) => {
                if let Ok(vals) = self.as_host_f32() {
                    validate_slice_f32(vals)
                        .map_err(|(index, kind)| ComputeError::NonFinite { op, index, kind })?;
                }
            }
            StorageFormat::Dense(ScalarDType::F64) => {
                if let Ok(bytes) = self.as_host_bytes() {
                    let mut vals = Vec::with_capacity(self.numel);
                    for c in bytes.chunks_exact(8) {
                        vals.push(f64::from_ne_bytes([
                            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                        ]));
                    }
                    validate_slice_f64(&vals)
                        .map_err(|(index, kind)| ComputeError::NonFinite { op, index, kind })?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Runs [`Self::assert_finite`] only when `ctx.finite_guard_policy() == FiniteGuardPolicy::StrictFinite`.
    #[inline]
    pub fn assert_finite_if_strict(&self, ctx: &ComputeContext, op: &'static str) -> ComputeResult<()> {
        if ctx.finite_guard_policy() == FiniteGuardPolicy::StrictFinite {
            if let Err(err) = self.assert_finite(op) {
                if let ComputeError::NonFinite { kind, .. } = err {
                    ctx.numeric_status().record(0, kind);
                }
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn to_f32_vec(&self, ctx: &ComputeContext) -> ComputeResult<Vec<f32>> {
        if self.dtype != ScalarDType::F32 {
            return Err(ComputeError::InvalidArgument("tensor is not ScalarDType::F32"));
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
                layout: self.meta.layout,
            },
            strides,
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
        let bytes = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?;
        Ok(&bytes[..self.byte_len])
    }

    pub(crate) fn as_host_bytes_mut(&mut self) -> ComputeResult<&mut [u8]> {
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

    /// Direct zero-copy `&[f32]` host view when tensor resides on CPU/UMA.
    pub fn as_host_f32(&self) -> ComputeResult<&[f32]> {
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
