using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    /// <summary>Exact 12-byte C99 POD matching SynopNumericStatusInfo (SYNOP_STATIC_ASSERT == 12).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopNumericStatusInfoNative
    {
        public uint RawBits;
        public uint FirstOpTag;
        public byte IsClean;
        public byte HasNan;
        public byte HasPosInf;
        public byte HasNegInf;
    }

    /// <summary>Exact 40-byte C99 POD matching SynopGrpoLossResult (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopGrpoLossResultNative
    {
        public double TotalLoss;
        public double PolicyLoss;
        public double KlLoss;
        public double ClipFraction;
        public double ApproxKl;
    }

    /// <summary>
    /// Stage 0 Core P/Invoke declarations over Pure C99 `synop_c.h` (`libsynop_ffi`).
    /// Strictly blittable signatures so Unity Mono, Unity IL2CPP AOT, and .NET 8+ marshal with zero GC allocation.
    /// </summary>
    internal static unsafe class NativeMethodsCore
    {
        static NativeMethodsCore()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // Thread-local PanicFirewall error inspection
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern byte* synop_last_error_utf8(nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_last_error_code();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_clear_last_error();

        // Metadata & SSOT ABI introspection
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern byte* synop_version_utf8();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_abi_version();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_core_op_count();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern nuint synop_target_backends_count();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_target_backend_at(nuint index, byte* outBuf, nuint bufCap, nuint* outLen);

        // Step 1-3 Rust safety primitives
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_validate_f32_slice(float* data, nuint len, nuint* outBadIndex);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_validate_f64_slice(double* data, nuint len, nuint* outBadIndex);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_validate_finite_f32(float v, float* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_validate_finite_f64(double v, double* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_validate_positive_f32(float v, float* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_validate_non_negative_f32(float v, float* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_validate_unit_interval_f32(float v, float* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_validate_log_prob_f32(float v, float* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.I1)]
        internal static extern bool synop_is_valid_device_addr(ulong addr);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_numeric_status_snapshot(SynopNumericStatusInfoNative* outInfo);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_numeric_status_clear();

        // Tensor lifecycle & core ops
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_from_f32(float* data, nuint dataLen, long* dims, nuint rank, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_from_f32_finite(float* data, nuint dataLen, long* dims, nuint rank, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_from_f32_mask_safe(float* data, nuint dataLen, long* dims, nuint rank, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_from_f64(double* data, nuint dataLen, long* dims, nuint rank, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_from_i64(long* data, nuint dataLen, long* dims, nuint rank, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_causal_mask_f32(nuint seqLen, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_zeros_f32(long* dims, nuint rank, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_ones_f32(long* dims, nuint rank, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_clone(IntPtr handle, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_tensor_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_rank(IntPtr handle, nuint* outRank);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_numel(IntPtr handle, nuint* outNumel);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_dtype_tag(IntPtr handle, uint* outDtypeTag);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_shape(IntPtr handle, long* outDims, nuint cap, nuint* outRank);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_copy_f32(IntPtr handle, float* outData, nuint cap);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_copy_f64(IntPtr handle, double* outData, nuint cap);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_copy_i64(IntPtr handle, long* outData, nuint cap);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_assert_finite(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_assert_mask_safe(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_add(IntPtr a, IntPtr b, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_add_finite(IntPtr a, IntPtr b, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_sub(IntPtr a, IntPtr b, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_mul(IntPtr a, IntPtr b, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_matmul(
            IntPtr a,
            IntPtr b,
            [MarshalAs(UnmanagedType.I1)] bool transposeB,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_softmax(IntPtr x, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_softmax_mask_safe(IntPtr logits, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_apply_additive_mask(IntPtr scores, IntPtr mask, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_log_softmax_mask_safe(IntPtr logits, IntPtr* outHandle);

        // Verified gradients & Stage 0 RL smoke
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_clip_and_verify_grads(IntPtr* grads, nuint count, float maxNorm, float* outTotalNorm);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_grpo_loss(
            float* policyLogProbs,
            float* oldLogProbs,
            float* refLogProbs,
            float* advantages,
            nuint len,
            double clipLow,
            double clipHigh,
            double klBeta,
            SynopGrpoLossResultNative* outResult
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_opd_divergence_loss(
            float* studentLogProbs,
            float* teacherLogProbs,
            nuint len,
            uint mode,
            double* outLoss
        );
    }
}
