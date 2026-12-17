using System;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Core
{
    /// <summary>
    /// Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopTensorHandle`.
    /// Zero-GC ingress/egress via `ReadOnlySpan&lt;T&gt;` / `Span&lt;T&gt;` for Unity frame loops.
    /// </summary>
    public sealed class Tensor : IDisposable
    {
        private IntPtr _handle;

        internal Tensor(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;

        internal IntPtr RawHandle => _handle;

        internal IntPtr ReleaseRawHandle()
        {
            IntPtr h = _handle;
            _handle = IntPtr.Zero;
            GC.SuppressFinalize(this);
            return h;
        }

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~Tensor()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = System.Threading.Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsCore.synop_tensor_free(h);
            }
        }

        public static unsafe SynopResult<Tensor> FromF32(ReadOnlySpan<float> data, ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (float* dp = data)
            fixed (long* shp = dims)
            {
                uint st = NativeMethodsCore.synop_tensor_from_f32(dp, (nuint)data.Length, shp, (nuint)dims.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> FromF32Finite(ReadOnlySpan<float> data, ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (float* dp = data)
            fixed (long* shp = dims)
            {
                uint st = NativeMethodsCore.synop_tensor_from_f32_finite(dp, (nuint)data.Length, shp, (nuint)dims.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> FromF32MaskSafe(ReadOnlySpan<float> data, ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (float* dp = data)
            fixed (long* shp = dims)
            {
                uint st = NativeMethodsCore.synop_tensor_from_f32_mask_safe(dp, (nuint)data.Length, shp, (nuint)dims.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> FromF64(ReadOnlySpan<double> data, ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (double* dp = data)
            fixed (long* shp = dims)
            {
                uint st = NativeMethodsCore.synop_tensor_from_f64(dp, (nuint)data.Length, shp, (nuint)dims.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> FromI64(ReadOnlySpan<long> data, ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (long* dp = data)
            fixed (long* shp = dims)
            {
                uint st = NativeMethodsCore.synop_tensor_from_i64(dp, (nuint)data.Length, shp, (nuint)dims.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> CausalMaskF32(nuint seqLen)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCore.synop_tensor_causal_mask_f32(seqLen, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Zeros(ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (long* shp = dims)
            {
                uint st = NativeMethodsCore.synop_tensor_zeros_f32(shp, (nuint)dims.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> Ones(ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (long* shp = dims)
            {
                uint st = NativeMethodsCore.synop_tensor_ones_f32(shp, (nuint)dims.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor> Clone()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCore.synop_tensor_clone(_handle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Rank()
        {
            nuint r = 0;
            uint st = NativeMethodsCore.synop_tensor_rank(_handle, &r);
            return st == 0u ? SynopResult<nuint>.Ok(r) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Numel()
        {
            nuint n = 0;
            uint st = NativeMethodsCore.synop_tensor_numel(_handle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> DTypeTag()
        {
            uint tag = 0;
            uint st = NativeMethodsCore.synop_tensor_dtype_tag(_handle, &tag);
            return st == 0u ? SynopResult<uint>.Ok(tag) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<long[]> Shape()
        {
            SynopResult<nuint> rankRes = Rank();
            if (rankRes.IsErr) return SynopResult<long[]>.Err(rankRes.Error);
            int rank = checked((int)rankRes.Value);
            long[] dims = new long[rank];
            nuint outRank = 0;
            fixed (long* p = dims)
            {
                uint st = NativeMethodsCore.synop_tensor_shape(_handle, p, (nuint)rank, &outRank);
                return st == 0u ? SynopResult<long[]>.Ok(dims) : SynopResult<long[]>.FromLastError(st);
            }
        }

        /// <summary>Zero-GC copy into caller-supplied span (Unity frame-loop friendly).</summary>
        public unsafe SynopUnitResult CopyF32To(Span<float> destination)
        {
            fixed (float* p = destination)
            {
                uint st = NativeMethodsCore.synop_tensor_copy_f32(_handle, p, (nuint)destination.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult CopyF64To(Span<double> destination)
        {
            fixed (double* p = destination)
            {
                uint st = NativeMethodsCore.synop_tensor_copy_f64(_handle, p, (nuint)destination.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult CopyI64To(Span<long> destination)
        {
            fixed (long* p = destination)
            {
                uint st = NativeMethodsCore.synop_tensor_copy_i64(_handle, p, (nuint)destination.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public SynopResult<float[]> ToF32Array()
        {
            SynopResult<nuint> n = Numel();
            if (n.IsErr) return SynopResult<float[]>.Err(n.Error);
            float[] buf = new float[checked((int)n.Value)];
            SynopUnitResult copy = CopyF32To(buf);
            return copy.IsOk ? SynopResult<float[]>.Ok(buf) : SynopResult<float[]>.Err(copy.Error);
        }

        public SynopResult<double[]> ToF64Array()
        {
            SynopResult<nuint> n = Numel();
            if (n.IsErr) return SynopResult<double[]>.Err(n.Error);
            double[] buf = new double[checked((int)n.Value)];
            SynopUnitResult copy = CopyF64To(buf);
            return copy.IsOk ? SynopResult<double[]>.Ok(buf) : SynopResult<double[]>.Err(copy.Error);
        }

        public SynopResult<long[]> ToI64Array()
        {
            SynopResult<nuint> n = Numel();
            if (n.IsErr) return SynopResult<long[]>.Err(n.Error);
            long[] buf = new long[checked((int)n.Value)];
            SynopUnitResult copy = CopyI64To(buf);
            return copy.IsOk ? SynopResult<long[]>.Ok(buf) : SynopResult<long[]>.Err(copy.Error);
        }

        public SynopUnitResult AssertFinite()
        {
            uint st = NativeMethodsCore.synop_tensor_assert_finite(_handle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AssertMaskSafe()
        {
            uint st = NativeMethodsCore.synop_tensor_assert_mask_safe(_handle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Add(Tensor other)
        {
            if (other == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "other is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCore.synop_tensor_add(_handle, other._handle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> AddFinite(Tensor other)
        {
            if (other == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "other is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCore.synop_tensor_add_finite(_handle, other._handle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Sub(Tensor other)
        {
            if (other == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "other is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCore.synop_tensor_sub(_handle, other._handle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Mul(Tensor other)
        {
            if (other == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "other is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCore.synop_tensor_mul(_handle, other._handle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> MatMul(Tensor other, bool transposeB = false)
        {
            if (other == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "other is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCore.synop_tensor_matmul(_handle, other._handle, transposeB, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Softmax()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCore.synop_tensor_softmax(_handle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> SoftmaxMaskSafe()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCore.synop_tensor_softmax_mask_safe(_handle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> ApplyAdditiveMask(Tensor mask)
        {
            if (mask == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "mask is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCore.synop_tensor_apply_additive_mask(_handle, mask._handle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> LogSoftmaxMaskSafe()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCore.synop_tensor_log_softmax_mask_safe(_handle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        /// <summary>Zero-extra-pass fused gradient L2 clipping + finite verification.</summary>
        public static unsafe SynopResult<float> ClipAndVerifyGrads(ReadOnlySpan<Tensor> grads, PositiveF32 maxNorm)
        {
            int count = grads.Length;
            Span<IntPtr> buf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                buf[i] = grads[i] != null ? grads[i]._handle : IntPtr.Zero;
            }
            float totalNorm = 0f;
            fixed (IntPtr* pBuf = buf)
            {
                uint st = NativeMethodsCore.synop_clip_and_verify_grads(pBuf, (nuint)count, maxNorm.Value, &totalNorm);
                return st == 0u ? SynopResult<float>.Ok(totalNorm) : SynopResult<float>.FromLastError(st);
            }
        }
    }
}
