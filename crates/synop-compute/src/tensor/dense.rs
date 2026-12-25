//! `DenseTensor` allocation, device transfer, casting, quantization/dequantization,
//! and `QuantizedTensorQ4_0`.

use std::sync::Arc;

use synop_dtype::{
    cast_dense_bytes, decode_fp4_e2m1_x2, encode_fp4_e2m1_x2, CustomQuantId, CustomQuantRegistry,
    QuantBlockRegistry, QuantScheme, RoundingMode, ScalarDType, ScalarElement, StorageFormat,
};
use synop_hal::{CopyEndpoint, DeviceBuffer, DeviceKind};
use synop_opschema::{LayoutContract, TensorMetaSpec, TensorShapeSpec};

use crate::allocator::PooledBuffer;

use super::context::{
    f32_slice_to_ne_bytes, f32_vec_from_ne_bytes, ComputeContext, ComputeError, ComputeResult,
};

/// Unified multi-DType & `StorageFormat` tensor residing on ANY [`HardwareDevice`] via `PooledBuffer`.
/// Supports all 33 dense [`ScalarDType`]s, all 26 LLM [`QuantScheme`]s (inline & split-scale),
/// `PackedSubByte` (`FP4_E2M1_X2`), and `BitPacked1`.
#[derive(Clone)]
pub struct DenseTensor {
    pub(super) meta: TensorMetaSpec,
    pub(super) strides: [i64; 8],
    pub(super) storage_offset: usize,
    pub(super) numel: usize,
    pub(super) dtype: ScalarDType,
    pub(super) format: StorageFormat,
    pub(super) byte_len: usize,
    pub(super) storage: Arc<PooledBuffer>,
    /// Optional device-resident split scale buffer (`f32` per block or 2×`f32` for HQQ/two-level)
    /// for `BlockQuantized` formats (`NVFP4`, `MXFP4`, `MXFP6`, `MXFP8`, `NF4`, `BnbFp4`, `HQQ`, `AWQ`, `GPTQ`, `BitNet158`).
    pub(super) quant_scales: Option<Arc<PooledBuffer>>,
    pub(super) quant_scale_count: usize,
    pub(super) quant_tensor_scale: Option<f32>,
    /// When `true`, this tensor is locked as an immutable constant (`tf.constant` semantics) and
    /// every mutable/in-place operation is rejected immediately.
    pub(super) immutable: bool,
}

impl DenseTensor {
    pub fn allocate(
        ctx: &ComputeContext,
        dims: &[i64],
        dtype: ScalarDType,
    ) -> ComputeResult<Self> {
        let shape = TensorShapeSpec::from_concrete(dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("shape numel overflow"))? as usize;
        let strides = shape
            .contiguous_strides()
            .ok_or(ComputeError::InvalidArgument("symbolic shape unsupported in eager alloc"))?;
        let elem_bytes = dtype.byte_size();
        let byte_len = numel
            .checked_mul(elem_bytes)
            .ok_or(ComputeError::InvalidArgument("byte_len overflow"))?;
        let storage = ctx.allocator().allocate(byte_len, 256)?;
        Ok(Self {
            meta: TensorMetaSpec::dense(shape, dtype, LayoutContract::Contiguous),
            strides,
            storage_offset: 0,
            numel,
            dtype,
            format: StorageFormat::Dense(dtype),
            byte_len,
            storage,
            quant_scales: None,
            quant_scale_count: 0,
            quant_tensor_scale: None,
            immutable: false,
        })
    }

    /// Zero-copy wraps an externally-owned contiguous [`DeviceBuffer`] (such as a DLPack GPU/CPU
    /// tensor from PyTorch or NumPy) without copying device memory.
    pub fn from_external_buffer(
        ctx: &ComputeContext,
        buf: Box<dyn DeviceBuffer>,
        dims: &[i64],
        dtype: ScalarDType,
    ) -> ComputeResult<Self> {
        let shape = TensorShapeSpec::from_concrete(dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("shape numel overflow"))? as usize;
        let strides = shape
            .contiguous_strides()
            .ok_or(ComputeError::InvalidArgument("symbolic shape unsupported"))?;
        let byte_len = numel
            .checked_mul(dtype.byte_size())
            .ok_or(ComputeError::InvalidArgument("byte_len overflow"))?;
        if buf.byte_len() < byte_len {
            return Err(ComputeError::InvalidArgument(
                "external buffer byte_len smaller than tensor shape * dtype",
            ));
        }
        let storage = PooledBuffer::from_external(ctx.allocator().clone(), buf, byte_len);
        Ok(Self {
            meta: TensorMetaSpec::dense(shape, dtype, LayoutContract::Contiguous),
            strides,
            storage_offset: 0,
            numel,
            dtype,
            format: StorageFormat::Dense(dtype),
            byte_len,
            storage,
            quant_scales: None,
            quant_scale_count: 0,
            quant_tensor_scale: None,
            immutable: false,
        })
    }

    /// Allocates a tensor for ANY [`StorageFormat`] (`Dense`, `BlockQuantized`, `PackedSubByte`, `BitPacked1`, `CustomFloat`).
    pub fn allocate_format(
        ctx: &ComputeContext,
        dims: &[i64],
        format: StorageFormat,
    ) -> ComputeResult<Self> {
        if let Some(dt) = format.as_dense() {
            return Self::allocate(ctx, dims, dt);
        }
        let shape = TensorShapeSpec::from_concrete(dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("shape numel overflow"))? as usize;
        let strides = shape
            .contiguous_strides()
            .ok_or(ComputeError::InvalidArgument("symbolic shape unsupported"))?;
        let byte_len = format
            .checked_byte_size_runtime(numel as u64)
            .map_err(|_| ComputeError::InvalidArgument("unaligned or overflowing StorageFormat byte size"))?
            as usize;
        let storage = ctx.allocator().allocate(byte_len, 256)?;
        Ok(Self {
            meta: TensorMetaSpec {
                shape,
                format,
                layout: LayoutContract::Contiguous,
            },
            strides,
            storage_offset: 0,
            numel,
            dtype: ScalarDType::U8,
            format,
            byte_len,
            storage,
            quant_scales: None,
            quant_scale_count: 0,
            quant_tensor_scale: None,
            immutable: false,
        })
    }

    /// Polymorphic zero-FP32-hardcoding constructor accepting ANY of the 33 [`ScalarElement`] types.
    pub fn from_slice<T: ScalarElement>(
        ctx: &ComputeContext,
        dims: &[i64],
        data: &[T],
    ) -> ComputeResult<Self> {
        let dt = T::DTYPE;
        let t = Self::allocate(ctx, dims, dt)?;
        if data.len() != t.numel {
            return Err(ComputeError::InvalidArgument(
                "host slice length does not match tensor numel",
            ));
        }
        let bsz = dt.byte_size();
        let byte_len = data.len() * bsz;
        if byte_len > 0 {
            let mut raw = vec![0u8; byte_len];
            for (i, &val) in data.iter().enumerate() {
                val.encode_le_bytes(&mut raw[i * bsz..(i + 1) * bsz]);
            }
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&raw, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    /// Polymorphic download to host `Vec<T>` for ANY of the 33 [`ScalarElement`] types.
    pub fn to_vec<T: ScalarElement>(&self, ctx: &ComputeContext) -> ComputeResult<Vec<T>> {
        if self.format != StorageFormat::Dense(T::DTYPE) {
            return Err(ComputeError::InvalidArgument(
                "tensor StorageFormat does not match requested ScalarElement type",
            ));
        }
        let raw = self.to_raw_bytes(ctx)?;
        let bsz = T::DTYPE.byte_size();
        let mut out = Vec::with_capacity(self.numel);
        for i in 0..self.numel {
            out.push(T::decode_le_bytes(&raw[i * bsz..(i + 1) * bsz]));
        }
        Ok(out)
    }

    /// Allocates a zero-initialized dense tensor of ANY of the 33 [`ScalarDType`]s.
    pub fn zeros(ctx: &ComputeContext, dims: &[i64], dtype: ScalarDType) -> ComputeResult<Self> {
        let t = Self::allocate(ctx, dims, dtype)?;
        if t.byte_len > 0 {
            let z = vec![0u8; t.byte_len];
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&z, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                t.byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    /// Allocates a constant-filled dense tensor for ANY [`ScalarElement`] type.
    pub fn full<T: ScalarElement>(
        ctx: &ComputeContext,
        dims: &[i64],
        val: T,
    ) -> ComputeResult<Self> {
        let shape = TensorShapeSpec::from_concrete(dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("full numel overflow"))? as usize;
        let data = vec![val; numel];
        Self::from_slice(ctx, dims, &data)
    }

    /// Uploads raw little-endian bytes for ANY [`StorageFormat`].
    pub fn from_raw_bytes(
        ctx: &ComputeContext,
        dims: &[i64],
        format: StorageFormat,
        bytes: &[u8],
    ) -> ComputeResult<Self> {
        let t = Self::allocate_format(ctx, dims, format)?;
        if bytes.len() != t.byte_len {
            return Err(ComputeError::InvalidArgument(
                "raw byte slice length does not match StorageFormat byte_len",
            ));
        }
        if t.byte_len > 0 {
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(bytes, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                t.byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    /// Uploads raw little-endian bytes plus optional split quantization scales & global tensor scale
    /// for ANY [`StorageFormat`] (`Dense`, `BlockQuantized`, `CustomQuant`, `PackedSubByte`, `BitPacked1`).
    pub fn from_raw_bytes_with_scales(
        ctx: &ComputeContext,
        dims: &[i64],
        format: StorageFormat,
        bytes: &[u8],
        scales: &[f32],
        tensor_scale: Option<f32>,
    ) -> ComputeResult<Self> {
        let mut t = Self::from_raw_bytes(ctx, dims, format, bytes)?;
        if !scales.is_empty() {
            let src_b = f32_slice_to_ne_bytes(scales);
            let sbytes_len = src_b.len();
            let sbuf = ctx.allocator().allocate(sbytes_len, 256)?;
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_b, false),
                CopyEndpoint::device_buf(sbuf.inner_buf(), 0),
                sbytes_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
            t.quant_scales = Some(sbuf);
            t.quant_scale_count = scales.len();
        }
        t.quant_tensor_scale = tensor_scale;
        Ok(t)
    }

    /// Downloads raw payload bytes of this tensor from its device to host (strided-view safe).
    pub fn to_raw_bytes(&self, ctx: &ComputeContext) -> ComputeResult<Vec<u8>> {
        if !self.is_contiguous() {
            return self.contiguous(ctx)?.to_raw_bytes(ctx);
        }
        let mut out = vec![0u8; self.byte_len];
        if self.byte_len > 0 {
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::device_buf(self.storage.inner_buf(), 0),
                CopyEndpoint::host_slice_mut(&mut out, false),
                self.byte_len,
            )?;
            ctx.synchronize()?;
        }
        Ok(out)
    }

    /// Downloads split quantization scales (if any) to host `Vec<f32>`.
    pub fn quant_scales_to_vec(&self, ctx: &ComputeContext) -> ComputeResult<Vec<f32>> {
        let Some(ref sbuf) = self.quant_scales else {
            return Ok(Vec::new());
        };
        let byte_len = self.quant_scale_count * 4;
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; byte_len];
        ctx.device().copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::device_buf(sbuf.inner_buf(), 0),
            CopyEndpoint::host_slice_mut(&mut raw, false),
            byte_len,
        )?;
        ctx.synchronize()?;
        Ok(f32_vec_from_ne_bytes(&raw))
    }

    /// Transfers this tensor (any [`StorageFormat`], including split quant scales) across ANY two devices.
    pub fn to_device(&self, src_ctx: &ComputeContext, dst_ctx: &ComputeContext) -> ComputeResult<Self> {
        let raw = self.to_raw_bytes(src_ctx)?;
        let dims_v: Vec<i64> = self.dims()[..self.rank()].iter().map(|&d| d as i64).collect();
        let mut dst = Self::from_raw_bytes(dst_ctx, &dims_v, self.format, &raw)?;
        if self.quant_scales.is_some() && self.quant_scale_count > 0 {
            let scales = self.quant_scales_to_vec(src_ctx)?;
            let src_b = f32_slice_to_ne_bytes(&scales);
            let sbytes_len = src_b.len();
            let sbuf = dst_ctx.allocator().allocate(sbytes_len, 256)?;
            dst_ctx.device().copy_async(
                dst_ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_b, false),
                CopyEndpoint::device_buf(sbuf.inner_buf(), 0),
                sbytes_len,
            )?;
            if dst_ctx.device_kind() != DeviceKind::CPU {
                dst_ctx.synchronize()?;
            }
            dst.quant_scales = Some(sbuf);
            dst.quant_scale_count = self.quant_scale_count;
            dst.quant_tensor_scale = self.quant_tensor_scale;
        }
        Ok(dst)
    }

    /// Locks this tensor as an immutable constant (rejecting any subsequent in-place mutation).
    #[inline]
    pub fn freeze(&mut self) -> &mut Self {
        self.immutable = true;
        self
    }

    /// Consumes and returns this tensor locked as an immutable constant.
    #[inline]
    pub fn into_immutable(mut self) -> Self {
        self.immutable = true;
        self
    }

    /// Returns `true` if this tensor is locked as immutable.
    #[inline]
    pub const fn is_immutable(&self) -> bool {
        self.immutable
    }

    /// Wraps this tensor in a compile-time [`synop_dtype::Access<DenseTensor, Immutable>`] handle.
    /// If `self.is_immutable()`, the returned wrapper is permanently locked (`Access::constant`).
    #[inline]
    pub fn into_access(self) -> synop_dtype::Access<Self, synop_dtype::Immutable> {
        if self.immutable {
            synop_dtype::Access::constant(self)
        } else {
            synop_dtype::Access::new(self)
        }
    }

    /// Executes `f` inside an authorized mutable compute region (`synop_dtype::MutKey`),
    /// enforcing immutability and Copy-on-Write isolation on entry and returning `self` to its
    /// immutable state automatically on exit.
    pub fn with_mut<R>(
        &mut self,
        ctx: &ComputeContext,
        f: impl FnOnce(&synop_dtype::MutKey, &mut Self) -> ComputeResult<R>,
    ) -> ComputeResult<R> {
        self.ensure_mutable(ctx)?;
        synop_dtype::MutKey::enter_region(|key| f(key, self))
    }

    /// Returns the number of live [`DenseTensor`] handles sharing this underlying device buffer.
    #[inline]
    pub fn storage_ref_count(&self) -> usize {
        Arc::strong_count(&self.storage)
    }

    /// Unified mutable-region gate enforcing both immutability and Copy-on-Write isolation.
    ///
    /// 1. Rejects any mutation if `self.is_immutable()` is `true`.
    /// 2. If uniquely owned (`Arc::strong_count == 1`), zero-cost no-op (true in-place).
    /// 3. If shared (`strong_count > 1`, e.g. with a `Tape`), detaches via device Copy-on-Write.
    pub fn ensure_mutable(&mut self, ctx: &ComputeContext) -> ComputeResult<()> {
        if self.immutable {
            return Err(ComputeError::InvalidArgument(
                "DenseTensor::ensure_mutable: cannot mutate immutable tensor in-place",
            ));
        }
        self.ensure_unique_storage(ctx)
    }

    /// Copy-on-Write guard detaching shared or non-contiguous storage into a fresh contiguous buffer.
    pub fn ensure_unique_storage(&mut self, ctx: &ComputeContext) -> ComputeResult<()> {
        if !self.is_contiguous() {
            let c = self.contiguous(ctx)?;
            *self = c;
            return Ok(());
        }
        if Arc::strong_count(&self.storage) <= 1 {
            return Ok(());
        }
        let fresh = ctx.allocator().allocate(self.byte_len, 256)?;
        if self.byte_len > 0 {
            // Device-to-device copy on the same execution stream is FIFO-ordered with subsequent
            // kernels, so no host `ctx.synchronize()` stall is required!
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::device_buf(self.storage.inner_buf(), 0),
                CopyEndpoint::device_buf(fresh.inner_buf(), 0),
                self.byte_len,
            )?;
        }
        self.storage = fresh;
        Ok(())
    }

    /// Casts a dense tensor to ANY of the 33 [`ScalarDType`]s via `BackendRegistry` (native GPU cast or exact 33×33 bridge).
    pub fn cast(&self, ctx: &ComputeContext, target: ScalarDType) -> ComputeResult<Self> {
        if !self.is_contiguous() {
            return self.contiguous(ctx)?.cast(ctx, target);
        }
        if let StorageFormat::Dense(src_dt) = self.format {
            if src_dt == target {
                return Ok(self.clone());
            }
            return crate::backend::BackendRegistry::global()
                .get(ctx.device_kind())?
                .cast_dense(ctx, self, target);
        }
        self.dequantize(ctx, target)
    }

    /// Quantizes any dense tensor into ANY of the 26 LLM [`QuantScheme`]s (`NVFP4`, `MXFP4`, `MXFP6`, `MXFP8`, `NF4`, `BnbFp4`, `HQQ4/2`, `AWQ`, `GPTQ`, `BitNet158`, all 13 GGUF formats).
    pub fn quantize(&self, ctx: &ComputeContext, scheme: QuantScheme) -> ComputeResult<Self> {
        let f32_vals = self.to_f32_lossy_vec(ctx)?;
        let codec = QuantBlockRegistry::codec(scheme);
        let q_len = codec
            .required_dst_bytes(self.numel)
            .map_err(|_| ComputeError::InvalidArgument("tensor numel not aligned to QuantScheme block_elements"))?;
        let s_len = codec
            .required_scale_f32s(self.numel)
            .map_err(|_| ComputeError::InvalidArgument("scale count error"))?;
        let mut qbuf = vec![0u8; q_len];
        let mut sbuf_host = vec![0.0f32; s_len];
        codec
            .encode_from_f32(&f32_vals, &mut qbuf, &mut sbuf_host, RoundingMode::NearestEven)
            .map_err(|_| ComputeError::InvalidArgument("quantization encode failed"))?;
        let dims_v: Vec<i64> = self.dims()[..self.rank()].iter().map(|&d| d as i64).collect();
        let mut out = Self::from_raw_bytes(ctx, &dims_v, StorageFormat::BlockQuantized(scheme), &qbuf)?;
        if s_len > 0 {
            let src_b = f32_slice_to_ne_bytes(&sbuf_host);
            let sbytes_len = src_b.len();
            let dev_s = ctx.allocator().allocate(sbytes_len, 256)?;
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_b, false),
                CopyEndpoint::device_buf(dev_s.inner_buf(), 0),
                sbytes_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
            out.quant_scales = Some(dev_s);
            out.quant_scale_count = s_len;
            if scheme == QuantScheme::Nvfp4E2M1 {
                let amax = f32_vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                out.quant_tensor_scale = Some(if amax > 0.0 { amax / 6.0 } else { 1.0 });
            }
        }
        Ok(out)
    }

    /// Packs a dense tensor into PyTorch 2.6+ `float4_e2m1fn_x2` (`StorageFormat::fp4_e2m1_x2()`).
    pub fn quantize_fp4_e2m1_x2(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let f32_vals = self.to_f32_lossy_vec(ctx)?;
        if f32_vals.len() % 2 != 0 {
            return Err(ComputeError::InvalidArgument("FP4_E2M1_X2 requires even numel"));
        }
        let mut packed = vec![0u8; f32_vals.len() / 2];
        encode_fp4_e2m1_x2(&f32_vals, &mut packed, RoundingMode::NearestEven)
            .map_err(|_| ComputeError::InvalidArgument("FP4_E2M1_X2 encode failed"))?;
        let dims_v: Vec<i64> = self.dims()[..self.rank()].iter().map(|&d| d as i64).collect();
        Self::from_raw_bytes(ctx, &dims_v, StorageFormat::fp4_e2m1_x2(), &packed)
    }

    /// Quantizes any dense tensor into an externally registered OOT [`CustomQuantId`] format
    /// via Layer 0 [`CustomQuantRegistry`] (zero modifications to core crates required!).
    pub fn quantize_custom(&self, ctx: &ComputeContext, id: CustomQuantId) -> ComputeResult<Self> {
        let entry = CustomQuantRegistry::lookup(id)
            .ok_or(ComputeError::InvalidArgument("unregistered CustomQuantId"))?;
        let f32_vals = self.to_f32_lossy_vec(ctx)?;
        let codec = &entry.codec;
        let q_len = codec
            .required_dst_bytes(self.numel)
            .map_err(|_| ComputeError::InvalidArgument("tensor numel not aligned to CustomQuant block_elements"))?;
        let s_len = codec
            .required_scale_f32s(self.numel)
            .map_err(|_| ComputeError::InvalidArgument("custom quant scale count error"))?;
        let mut qbuf = vec![0u8; q_len];
        let mut sbuf_host = vec![0.0f32; s_len];
        codec
            .encode_from_f32(&f32_vals, &mut qbuf, &mut sbuf_host, RoundingMode::NearestEven)
            .map_err(|_| ComputeError::InvalidArgument("custom quantization encode failed"))?;
        let dims_v: Vec<i64> = self.dims()[..self.rank()].iter().map(|&d| d as i64).collect();
        let mut out = Self::from_raw_bytes(ctx, &dims_v, StorageFormat::CustomQuant(id), &qbuf)?;
        if s_len > 0 {
            let src_b = f32_slice_to_ne_bytes(&sbuf_host);
            let sbytes_len = src_b.len();
            let dev_s = ctx.allocator().allocate(sbytes_len, 256)?;
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_b, false),
                CopyEndpoint::device_buf(dev_s.inner_buf(), 0),
                sbytes_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
            out.quant_scales = Some(dev_s);
            out.quant_scale_count = s_len;
        }
        Ok(out)
    }

    /// Dequantizes ANY `BlockQuantized(QuantScheme)`, `CustomQuant(CustomQuantId)`, or `PackedSubByte(FP4_E2M1)` tensor to ANY dense `ScalarDType`.
    pub fn dequantize(&self, ctx: &ComputeContext, out_dtype: ScalarDType) -> ComputeResult<Self> {
        let dims_v: Vec<i64> = self.dims()[..self.rank()].iter().map(|&d| d as i64).collect();
        let f32_vals = match self.format {
            StorageFormat::Dense(_) => return self.cast(ctx, out_dtype),
            StorageFormat::BlockQuantized(scheme) => {
                let raw = self.to_raw_bytes(ctx)?;
                let scales = self.quant_scales_to_vec(ctx)?;
                let codec = QuantBlockRegistry::codec(scheme);
                let mut dec = vec![0.0f32; self.numel];
                codec
                    .decode_to_f32(&raw, &scales, &mut dec)
                    .map_err(|_| ComputeError::InvalidArgument("quantization decode failed"))?;
                dec
            }
            StorageFormat::CustomQuant(id) => {
                let raw = self.to_raw_bytes(ctx)?;
                let scales = self.quant_scales_to_vec(ctx)?;
                let mut dec = vec![0.0f32; self.numel];
                CustomQuantRegistry::decode_to_f32(id, &raw, &scales, &mut dec)
                    .map_err(|_| ComputeError::InvalidArgument("custom quantization decode failed"))?;
                dec
            }
            StorageFormat::PackedSubByte(_) => {
                let raw = self.to_raw_bytes(ctx)?;
                let mut dec = vec![0.0f32; self.numel];
                decode_fp4_e2m1_x2(&raw, &mut dec)
                    .map_err(|_| ComputeError::InvalidArgument("FP4_E2M1_X2 decode failed"))?;
                dec
            }
            _ => return Err(ComputeError::InvalidArgument("unsupported StorageFormat for dequantize")),
        };
        let f32_t = Self::from_f32_slice(ctx, &dims_v, &f32_vals)?;
        if out_dtype == ScalarDType::F32 {
            Ok(f32_t)
        } else {
            f32_t.cast(ctx, out_dtype)
        }
    }

    /// Downloads ANY dense or quantized tensor as host `Vec<f32>` (converting via `cast_dense_bytes` if non-F32).
    pub fn to_f32_lossy_vec(&self, ctx: &ComputeContext) -> ComputeResult<Vec<f32>> {
        match self.format {
            StorageFormat::Dense(ScalarDType::F32) => self.to_f32_vec(ctx),
            StorageFormat::Dense(src_dt) => {
                let raw = self.to_raw_bytes(ctx)?;
                let mut dst_bytes = vec![0u8; self.numel * 4];
                cast_dense_bytes(&raw, src_dt, ScalarDType::F32, &mut dst_bytes)
                    .map_err(|_| ComputeError::InvalidArgument("cast_dense_bytes to F32 failed"))?;
                let mut out = Vec::with_capacity(self.numel);
                for c in dst_bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(out)
            }
            _ => self.dequantize(ctx, ScalarDType::F32)?.to_f32_vec(ctx),
        }
    }
}

/// Device-resident Weight-Only GGUF `Q4_0` Quantized 2D Matrix (`[out_features, in_features]`),
/// stored as packed 18-byte blocks (32 elements per block) directly in `CachingAllocator` RAM/VRAM.
#[derive(Clone)]
pub struct QuantizedTensorQ4_0 {
    out_features: usize,
    in_features: usize,
    byte_len: usize,
    storage: Arc<PooledBuffer>,
}

impl QuantizedTensorQ4_0 {
    /// Uploads pre-packed GGUF `Q4_0` block bytes onto `ctx`'s device (CPU or CUDA GPU).
    pub fn from_q4_0_bytes(
        ctx: &ComputeContext,
        out_features: usize,
        in_features: usize,
        raw_bytes: &[u8],
    ) -> ComputeResult<Self> {
        if in_features == 0 || in_features % 32 != 0 {
            return Err(ComputeError::InvalidArgument(
                "Q4_0 requires in_features to be a non-zero multiple of 32",
            ));
        }
        let expected_bytes = out_features * (in_features / 32) * 18;
        if raw_bytes.len() != expected_bytes {
            return Err(ComputeError::InvalidArgument(
                "Q4_0 raw byte slice length does not match [out_features, in_features]",
            ));
        }
        let storage = ctx.allocator().allocate(expected_bytes, 256)?;
        if expected_bytes > 0 {
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(raw_bytes, false),
                CopyEndpoint::device_buf(storage.inner_buf(), 0),
                expected_bytes,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(Self {
            out_features,
            in_features,
            byte_len: expected_bytes,
            storage,
        })
    }

    /// Quantizes row-major FP32 weights `[out_features, in_features]` into GGUF `Q4_0` blocks
    /// using `synop_dtype::GgufQ4_0Block` and uploads them onto `ctx`'s device.
    pub fn quantize_from_f32(
        ctx: &ComputeContext,
        out_features: usize,
        in_features: usize,
        weights: &[f32],
    ) -> ComputeResult<Self> {
        use synop_dtype::{GgufBlockCodec, GgufQ4_0Block, RoundingMode};
        if in_features == 0 || in_features % 32 != 0 || weights.len() != out_features * in_features {
            return Err(ComputeError::InvalidArgument(
                "Q4_0 quantize_from_f32 invalid shape or length",
            ));
        }
        let blocks_per_row = in_features / 32;
        let mut raw = Vec::with_capacity(out_features * blocks_per_row * 18);
        for (bi, chunk) in weights.chunks_exact(32).enumerate() {
            let blk = GgufQ4_0Block::encode_block(chunk, RoundingMode::NearestEven, bi as u64)
                .map_err(|_| ComputeError::InvalidArgument("Q4_0 block encode failed"))?;
            raw.extend_from_slice(blk.as_bytes());
        }
        Self::from_q4_0_bytes(ctx, out_features, in_features, &raw)
    }

    pub const fn out_features(&self) -> usize {
        self.out_features
    }

    pub const fn in_features(&self) -> usize {
        self.in_features
    }

    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn buffer(&self) -> &dyn DeviceBuffer {
        self.storage.inner_buf()
    }

    pub fn as_host_bytes(&self) -> ComputeResult<&[u8]> {
        let bytes = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("Q4_0 tensor is not host-accessible"))?;
        Ok(&bytes[..self.byte_len])
    }
}
