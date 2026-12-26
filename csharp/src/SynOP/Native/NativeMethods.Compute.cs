using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 1 Compute: `synop-compute` POD Structs (exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 136-byte C99 POD matching SynopFlashAttnReceipt (SYNOP_STATIC_ASSERT == 136).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopFlashAttnReceiptNative
    {
        public uint SmArch;
        public byte UsedExternalPort;
        public fixed byte Pad0[3];
        public fixed byte BackendName[48];
        public fixed byte Version[48];
        public fixed byte ArchFamily[32];
    }

    /// <summary>Exact 48-byte C99 POD matching SynopAelifParams (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopAelifParamsNative
    {
        public float CMem;
        public float GLeak;
        public float ELeak;
        public float VThresh;
        public float DeltaT;
        public float VPeak;
        public float VReset;
        public float TauW;
        public float ASubthresh;
        public float BSpikeAdapt;
        public float Dt;
        public float ExpClamp;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopComplex64 (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopComplex64Native
    {
        public double Re;
        public double Im;
    }

    /// <summary>Exact 48-byte C99 POD matching SynopComputeKernelCatalog (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopComputeKernelCatalogNative
    {
        public uint PubUseSymbolCount;
        public uint FlashAttnCudaSrcBytes;
        public uint AudioVision3dCudaSrcBytes;
        public uint DenseTensorBytes;
        public uint QuantizedQ4_0Bytes;
        public uint GeneratorBytes;
        public uint GeneratorStateBytes;
        public uint BroadcastPlanBytes;
        public uint NumericStatusBytes;
        public uint TypedTensorFiniteBytes;
        public uint TypedTensorMaskSafeBytes;
        public uint CachingAllocatorBytes;
    }

    /// <summary>Exact 40-byte C99 POD matching SynopSubCubicConfig (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopSubCubicConfig
    {
        public int RecursionMode;
        public uint PrecisionMode;
        public ulong CubicCutoffMinDim;
        public ulong Sw2MinDim;
        public ulong Seed;
        public byte EnablePermutation;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 32-byte C99 POD matching SynopSubCubicPlanResult (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopSubCubicPlanResult
    {
        public double TheoreticalFlopRatio;
        public uint RecursionMode;
        public uint SubGemmCount;
        public uint K1KernelCount;
        public uint K4KernelCount;
        public uint PrecisionMode;
        public byte PreservesBf16Output;
        public fixed byte Pad0[3];
    }

    /// <summary>
    /// Stage 2 Layer 1 Compute P/Invoke declarations over Pure C99 `synop_c_compute.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop-compute` (138 functions) with strictly blittable signatures for
    /// Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsCompute
    {
        static NativeMethodsCompute()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. Integer Tensor Ingress / Readback Helpers (`U32` & `I32`)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_tensor_from_u32(
            uint* data,
            nuint dataLen,
            long* dims,
            nuint rank,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_tensor_from_i32(
            int* data,
            nuint dataLen,
            long* dims,
            nuint rank,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_tensor_copy_u32(
            IntPtr handle,
            uint* outData,
            nuint cap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_tensor_copy_i32(
            IntPtr handle,
            int* outData,
            nuint cap
        );

        // ============================================================================
        // 2. Philox `SynopGeneratorHandle`
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_generator_new(ulong seed, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_generator_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_generator_seed(IntPtr handle, ulong* outSeed);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_generator_reseed(IntPtr handle, ulong seed);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_generator_fork(IntPtr handle, ulong tag, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_generator_uniform_f32(
            IntPtr handle,
            long* dims,
            nuint rank,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_generator_randn_f32(
            IntPtr handle,
            long* dims,
            nuint rank,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_generator_bernoulli_f32(
            IntPtr handle,
            IntPtr probs,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_generator_multinomial_rows(
            IntPtr handle,
            float* probs2d,
            nuint probsLen,
            nuint rows,
            nuint cols,
            nuint numSamples,
            [MarshalAs(UnmanagedType.I1)] bool replacement,
            uint* outIndices,
            nuint outCap
        );

        // ============================================================================
        // 3. Dtype Promotion & FlashAttention Dispatch
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_promote_dtypes(
            byte* dtypeA,
            byte* dtypeB,
            byte* outBuf,
            nuint bufCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_resolve_flash_attn_version(
            uint smMajor,
            uint smMinor,
            byte* requestedCstr,
            byte* outBuf,
            nuint bufCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_dispatch_flash_attn(
            IntPtr q,
            IntPtr k,
            IntPtr v,
            [MarshalAs(UnmanagedType.I1)] bool isCausal,
            float scale,
            nuint slidingWindow,
            float logitSoftcap,
            [MarshalAs(UnmanagedType.I1)] bool hasSoftcap,
            byte* requestedVerCstr,
            IntPtr* outO,
            IntPtr* outLse,
            SynopFlashAttnReceiptNative* outReceipt
        );

        // ============================================================================
        // 4. Core Tensor Ops, Broadcast, Cmp, Activations, Unary Math & MaskSafe Ops
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_binary_broadcast(
            IntPtr a,
            IntPtr b,
            uint op,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_cmp_broadcast(
            IntPtr a,
            IntPtr b,
            uint op,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_masked_fill(
            IntPtr x,
            IntPtr mask,
            float value,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_activation(
            IntPtr x,
            uint op,
            float param1,
            float param2,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_unary_math(
            IntPtr x,
            uint op,
            float param1,
            float param2,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_swiglu(
            IntPtr gate,
            IntPtr up,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_geglu(
            IntPtr gate,
            IntPtr up,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_prelu(
            IntPtr x,
            IntPtr weight,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_embedding(
            IntPtr table,
            IntPtr ids,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_add_bias(
            IntPtr x,
            IntPtr bias,
            nuint axis,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_dropout(
            IntPtr x,
            float p,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_apply_additive_mask(
            IntPtr scores,
            IntPtr mask,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_log_softmax_mask_safe(
            IntPtr logits,
            IntPtr* outHandle
        );

        // ============================================================================
        // 5. Normalization Ops
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_rmsnorm(
            IntPtr x,
            IntPtr weight,
            float eps,
            IntPtr* outY,
            IntPtr* outRstd
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_layernorm(
            IntPtr x,
            IntPtr gamma,
            IntPtr beta,
            float eps,
            IntPtr* outY,
            IntPtr* outMean,
            IntPtr* outRstd
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_groupnorm(
            IntPtr x,
            IntPtr gamma,
            IntPtr beta,
            nuint numGroups,
            float eps,
            IntPtr* outY,
            IntPtr* outMean,
            IntPtr* outRstd
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_batchnorm2d(
            IntPtr x,
            IntPtr gamma,
            IntPtr beta,
            IntPtr runningMean,
            IntPtr runningVar,
            [MarshalAs(UnmanagedType.I1)] bool isTrain,
            float momentum,
            float eps,
            IntPtr* outY,
            IntPtr* outSavedMean,
            IntPtr* outSavedRstd,
            IntPtr* outNewRunningMean,
            IntPtr* outNewRunningVar
        );

        // ============================================================================
        // 6. Reductions & Shape / Index Ops
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_sum_dim(
            IntPtr x,
            nuint dim,
            [MarshalAs(UnmanagedType.I1)] bool keepdim,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_mean_dim(
            IntPtr x,
            nuint dim,
            [MarshalAs(UnmanagedType.I1)] bool keepdim,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_var_dim(
            IntPtr x,
            nuint dim,
            [MarshalAs(UnmanagedType.I1)] bool unbiased,
            [MarshalAs(UnmanagedType.I1)] bool keepdim,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_logsumexp_dim(
            IntPtr x,
            nuint dim,
            [MarshalAs(UnmanagedType.I1)] bool keepdim,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_argmax_dim(
            IntPtr x,
            nuint dim,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_cumsum_dim(
            IntPtr x,
            nuint dim,
            [MarshalAs(UnmanagedType.I1)] bool reverse,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_topk_dim(
            IntPtr x,
            nuint k,
            nuint dim,
            [MarshalAs(UnmanagedType.I1)] bool largest,
            IntPtr* outValues,
            IntPtr* outIndices
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_cat_dim(
            IntPtr* tensors,
            nuint count,
            nuint dim,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_stack_dim(
            IntPtr* tensors,
            nuint count,
            nuint dim,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_slice_dim(
            IntPtr x,
            nuint dim,
            nuint start,
            nuint end,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_permute_nd(
            IntPtr x,
            nuint* perm,
            nuint permLen,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_index_select(
            IntPtr x,
            nuint dim,
            IntPtr indices,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_where_select(
            IntPtr mask,
            IntPtr x,
            IntPtr y,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_tril_triu(
            IntPtr x,
            int diagonal,
            [MarshalAs(UnmanagedType.I1)] bool upper,
            IntPtr* outHandle
        );

        // ============================================================================
        // 7. Conv / Pool / Vision Ops
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_conv1d(
            IntPtr x,
            IntPtr w,
            IntPtr bias,
            nuint stride,
            nuint padding,
            nuint dilation,
            nuint groups,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_conv2d(
            IntPtr x,
            IntPtr w,
            IntPtr bias,
            nuint strideH,
            nuint strideW,
            nuint padH,
            nuint padW,
            nuint dilH,
            nuint dilW,
            nuint groups,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_max_pool2d(
            IntPtr x,
            nuint kernelH,
            nuint kernelW,
            nuint strideH,
            nuint strideW,
            nuint padH,
            nuint padW,
            IntPtr* outY,
            IntPtr* outArgmax
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_avg_pool2d(
            IntPtr x,
            nuint kernelH,
            nuint kernelW,
            nuint strideH,
            nuint strideW,
            nuint padH,
            nuint padW,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_adaptive_avg_pool2d(
            IntPtr x,
            nuint outH,
            nuint outW,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_interpolate_2d(
            IntPtr x,
            nuint outH,
            nuint outW,
            uint mode,
            [MarshalAs(UnmanagedType.I1)] bool alignCorners,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_pad_2d(
            IntPtr x,
            nuint padLeft,
            nuint padRight,
            nuint padTop,
            nuint padBottom,
            uint mode,
            IntPtr* outHandle
        );

        // ============================================================================
        // 8. Attention / RoPE / SSM / Quant / MoE / SNN / Spectral
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_sdpa(
            IntPtr q,
            IntPtr k,
            IntPtr v,
            [MarshalAs(UnmanagedType.I1)] bool isCausal,
            IntPtr* outO,
            IntPtr* outLse
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_rope(
            IntPtr x,
            float theta,
            nuint posOffset,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_ssm_scan(
            IntPtr x,
            IntPtr a,
            IntPtr bIn,
            IntPtr cOut,
            IntPtr* outY,
            IntPtr* outH
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_quantized_linear_q4_0(
            IntPtr x,
            float* weightsF32,
            nuint weightsLen,
            nuint outFeatures,
            nuint inFeatures,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_lif_step(
            IntPtr x,
            IntPtr vPrev,
            float beta,
            float threshold,
            IntPtr* outSpikes,
            IntPtr* outVNext,
            IntPtr* outVPre
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_aelif_params_default(SynopAelifParamsNative* outParams);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_aelif_step(
            IntPtr current,
            IntPtr vPrev,
            IntPtr wPrev,
            SynopAelifParamsNative* paramsPtr,
            IntPtr* outSpikes,
            IntPtr* outVNext,
            IntPtr* outWNext,
            IntPtr* outVPre
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_moe_topk_permute(
            IntPtr x,
            IntPtr srcTokens,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_moe_unpermute_combine(
            IntPtr expertOut,
            IntPtr srcTokens,
            IntPtr weights,
            nuint numTokens,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_fft_1d(
            SynopComplex64Native* input,
            nuint len,
            [MarshalAs(UnmanagedType.I1)] bool inverse,
            SynopComplex64Native* outData,
            nuint outCap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_ttt_linear_inner_step(
            IntPtr xk,
            IntPtr xv,
            IntPtr xq,
            IntPtr wFast,
            IntPtr bFast,
            float* eta,
            nuint etaLen,
            float eps,
            IntPtr* outY,
            IntPtr* outWNext,
            IntPtr* outBNext
        );

        // ============================================================================
        // 9. Loss Forward + Backward
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_cross_entropy_fwd_bwd(
            IntPtr logits,
            IntPtr targets,
            float* outLoss,
            IntPtr* outGrad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_mse_loss_fwd_bwd(
            IntPtr pred,
            IntPtr target,
            float* outLoss,
            IntPtr* outGrad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_l1_loss_fwd_bwd(
            IntPtr pred,
            IntPtr target,
            float* outLoss,
            IntPtr* outGrad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_huber_loss_fwd_bwd(
            IntPtr pred,
            IntPtr target,
            float delta,
            float* outLoss,
            IntPtr* outGrad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_bce_with_logits_fwd_bwd(
            IntPtr logits,
            IntPtr targets,
            float* outLoss,
            IntPtr* outGrad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_kl_div_fwd_bwd(
            IntPtr logProbs,
            IntPtr targetProbs,
            float* outLoss,
            IntPtr* outGrad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_smooth_l1_loss_fwd_bwd(
            IntPtr pred,
            IntPtr target,
            float beta,
            uint reduction,
            float* outLoss,
            IntPtr* outGrad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_nll_loss_fwd_bwd(
            IntPtr logProbs,
            IntPtr targets,
            long ignoreIndex,
            uint reduction,
            float* outLoss,
            IntPtr* outGrad
        );

        // ============================================================================
        // 10. Standalone Backward & Fused Optimizers
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_unary_math_bwd(
            IntPtr dy,
            IntPtr x,
            uint op,
            float param1,
            float param2,
            IntPtr* outDx
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_layernorm_bwd(
            IntPtr dy,
            IntPtr x,
            IntPtr gamma,
            IntPtr mean,
            IntPtr rstd,
            IntPtr* outDx,
            IntPtr* outDgamma,
            IntPtr* outDbeta
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_sdpa_bwd(
            IntPtr doT,
            IntPtr q,
            IntPtr k,
            IntPtr v,
            IntPtr o,
            IntPtr lse,
            [MarshalAs(UnmanagedType.I1)] bool isCausal,
            IntPtr* outDq,
            IntPtr* outDk,
            IntPtr* outDv
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_adamw_step(
            IntPtr param,
            IntPtr grad,
            IntPtr m,
            IntPtr v,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            uint step
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_adam_fused_step(
            IntPtr param,
            IntPtr grad,
            IntPtr m,
            IntPtr v,
            IntPtr vMax,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            [MarshalAs(UnmanagedType.I1)] bool decoupledWd,
            uint step
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_sgd_fused_step(
            IntPtr param,
            IntPtr grad,
            IntPtr vel,
            float lr,
            float momentum,
            float dampening,
            float weightDecay,
            [MarshalAs(UnmanagedType.I1)] bool nesterov,
            uint step
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_l2_norm_sq_f32(
            IntPtr x,
            double* outNormSq
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_scale_inplace_f32(
            IntPtr dst,
            float scale
        );

        // ============================================================================
        // 10b. Additional Fused Optimizers
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_rmsprop_fused_step(
            IntPtr param,
            IntPtr grad,
            IntPtr v,
            IntPtr buf,
            IntPtr gAvg,
            float lr,
            float alpha,
            float eps,
            float weightDecay,
            float momentum,
            [MarshalAs(UnmanagedType.I1)] bool centered
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_adagrad_fused_step(
            IntPtr param,
            IntPtr grad,
            IntPtr sumSq,
            float lr,
            float lrDecay,
            float weightDecay,
            float eps,
            uint step
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_adadelta_fused_step(
            IntPtr param,
            IntPtr grad,
            IntPtr sqAvg,
            IntPtr accDelta,
            float lr,
            float rho,
            float eps,
            float weightDecay
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_nadam_fused_step(
            IntPtr param,
            IntPtr grad,
            IntPtr m,
            IntPtr v,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            float muT,
            float muNext,
            float prodMuT,
            float prodMuNext,
            uint step
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_radam_fused_step(
            IntPtr param,
            IntPtr grad,
            IntPtr m,
            IntPtr v,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            uint step
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_lion_fused_step(
            IntPtr param,
            IntPtr grad,
            IntPtr m,
            float lr,
            float beta1,
            float beta2,
            float weightDecay
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_adafactor_step(
            IntPtr param,
            IntPtr grad,
            IntPtr vRow,
            IntPtr vCol,
            float lr,
            float beta2T,
            float eps1,
            float clipThreshold,
            float weightDecay
        );

        // ============================================================================
        // 10c. Additional Math / Shape / Reduction / Cast / FFT / Conv / Losses
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_gather_dim(
            IntPtr x,
            nuint dim,
            IntPtr indices,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_scatter_add_dim(
            long* outDims,
            nuint outRank,
            nuint dim,
            IntPtr indices,
            IntPtr src,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_max_min_dim(
            IntPtr x,
            nuint dim,
            [MarshalAs(UnmanagedType.I1)] bool isMax,
            [MarshalAs(UnmanagedType.I1)] bool keepdim,
            IntPtr* outValues,
            IntPtr* outIndices
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_transpose_12(
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_fft_2d(
            SynopComplex64Native* input,
            nuint inputLen,
            nuint rows,
            nuint cols,
            [MarshalAs(UnmanagedType.I1)] bool inverse,
            SynopComplex64Native* outData,
            nuint outCap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_cast_f32_to_bf16(
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_cast_bf16_to_f32(
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_log_softmax(
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_conv3d(
            IntPtr x,
            IntPtr w,
            IntPtr bias,
            nuint strideD,
            nuint strideH,
            nuint strideW,
            nuint padD,
            nuint padH,
            nuint padW,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_conv_transpose2d(
            IntPtr x,
            IntPtr w,
            IntPtr bias,
            nuint strideH,
            nuint strideW,
            nuint padH,
            nuint padW,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_ctc_loss_fwd_bwd(
            IntPtr logits,
            uint* targetsFlat,
            nuint targetsFlatLen,
            nuint* targetLengths,
            nuint batchSize,
            uint blank,
            float* outLoss,
            IntPtr* outGrad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_cosine_embedding_loss_fwd_bwd(
            IntPtr x1,
            IntPtr x2,
            IntPtr ySign,
            float margin,
            float eps,
            float* outLoss,
            IntPtr* outDx1,
            IntPtr* outDx2
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_margin_ranking_loss_fwd_bwd(
            IntPtr x1,
            IntPtr x2,
            IntPtr ySign,
            float margin,
            float* outLoss,
            IntPtr* outDx1,
            IntPtr* outDx2
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_triplet_margin_loss_fwd_bwd(
            IntPtr anchor,
            IntPtr positive,
            IntPtr negative,
            float margin,
            float eps,
            float* outLoss,
            IntPtr* outDAnchor,
            IntPtr* outDPositive,
            IntPtr* outDNegative
        );

        // ============================================================================
        // 10d. Additional Attention / Sequence / RNG Kernels
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_linear_attention_recurrence(
            IntPtr q,
            IntPtr k,
            IntPtr kErase,
            IntPtr v,
            IntPtr alpha,
            IntPtr beta,
            IntPtr initState,
            uint mode,
            IntPtr* outY,
            IntPtr* outFinalState
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_flash_attn_varlen(
            IntPtr q,
            IntPtr k,
            IntPtr v,
            IntPtr cuSeqlensQ,
            IntPtr cuSeqlensK,
            float scale,
            [MarshalAs(UnmanagedType.I1)] bool isCausal,
            nuint slidingWindow,
            float logitSoftcap,
            [MarshalAs(UnmanagedType.I1)] bool hasSoftcap,
            IntPtr* outO,
            IntPtr* outLse
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_paged_attention_splitk(
            IntPtr q,
            IntPtr kCache,
            IntPtr vCache,
            IntPtr kScales,
            IntPtr vScales,
            IntPtr blockTables,
            IntPtr contextLens,
            float scale,
            nuint numSplits,
            uint kvMode,
            nuint slidingWindow,
            float logitSoftcap,
            [MarshalAs(UnmanagedType.I1)] bool hasSoftcap,
            IntPtr* outO,
            IntPtr* outLse
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_parallel_associative_scan(
            IntPtr a,
            IntPtr b,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_rand_tensor(
            IntPtr gen,
            ulong defaultSeed,
            long* dims,
            nuint rank,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_randn_tensor(
            IntPtr gen,
            ulong defaultSeed,
            long* dims,
            nuint rank,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_bernoulli_tensor(
            IntPtr gen,
            ulong defaultSeed,
            IntPtr probs,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_multinomial_rows(
            IntPtr gen,
            ulong defaultSeed,
            float* probs2d,
            nuint probsLen,
            nuint rows,
            nuint cols,
            nuint numSamples,
            [MarshalAs(UnmanagedType.I1)] bool replacement,
            uint* outIndices,
            nuint outCap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_sample_gumbel_max_logits(
            float* logits,
            nuint logitsLen,
            float temperature,
            [MarshalAs(UnmanagedType.I1)] bool hasForbidden,
            uint forbiddenToken,
            ulong seed,
            uint* outToken,
            float* outProb
        );

        // ============================================================================
        // 10e. Core Backward Kernels
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_activation_bwd(
            IntPtr dy,
            IntPtr x,
            uint op,
            float param1,
            float param2,
            IntPtr* outDx
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_binary_broadcast_bwd(
            IntPtr dy,
            IntPtr a,
            IntPtr b,
            uint op,
            IntPtr* outDa,
            IntPtr* outDb
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_conv1d_bwd(
            IntPtr dy,
            IntPtr x,
            IntPtr w,
            [MarshalAs(UnmanagedType.I1)] bool hasBias,
            nuint stride,
            nuint padding,
            nuint dilation,
            nuint groups,
            IntPtr* outDx,
            IntPtr* outDw,
            IntPtr* outDb
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_conv2d_bwd(
            IntPtr dy,
            IntPtr x,
            IntPtr w,
            [MarshalAs(UnmanagedType.I1)] bool hasBias,
            nuint strideH,
            nuint strideW,
            nuint padH,
            nuint padW,
            nuint dilH,
            nuint dilW,
            nuint groups,
            IntPtr* outDx,
            IntPtr* outDw,
            IntPtr* outDb
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_embedding_bwd(
            IntPtr dout,
            IntPtr ids,
            nuint vocab,
            IntPtr* outDtable
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_rmsnorm_bwd(
            IntPtr dy,
            IntPtr x,
            IntPtr weight,
            IntPtr rstd,
            IntPtr* outDx,
            IntPtr* outDweight
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_groupnorm_bwd(
            IntPtr dy,
            IntPtr x,
            IntPtr gamma,
            IntPtr mean,
            IntPtr rstd,
            nuint numGroups,
            IntPtr* outDx,
            IntPtr* outDgamma,
            IntPtr* outDbeta
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_softmax_bwd(
            IntPtr dy,
            IntPtr y,
            IntPtr* outDx
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_log_softmax_bwd(
            IntPtr dy,
            IntPtr y,
            IntPtr* outDx
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_rope_bwd(
            IntPtr dy,
            float theta,
            nuint posOffset,
            IntPtr* outDx
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_swiglu_bwd(
            IntPtr dy,
            IntPtr gate,
            IntPtr up,
            IntPtr* outDgate,
            IntPtr* outDup
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_geglu_bwd(
            IntPtr dy,
            IntPtr gate,
            IntPtr up,
            IntPtr* outDgate,
            IntPtr* outDup
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_ssm_scan_bwd(
            IntPtr dy,
            IntPtr x,
            IntPtr a,
            IntPtr bIn,
            IntPtr cOut,
            IntPtr hStates,
            IntPtr* outDx,
            IntPtr* outDa,
            IntPtr* outDb,
            IntPtr* outDc
        );

        // ============================================================================
        // 10f. FP8 Quantization/Linear, Fused Decode Micro-Ops & GGUF / Group-INT4
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_quantize_fp8_e4m3(
            IntPtr w,
            [MarshalAs(UnmanagedType.I1)] bool perChannel,
            IntPtr* outWFp8,
            IntPtr* outScale
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_fp8_scaled_linear(
            IntPtr x,
            IntPtr wFp8,
            IntPtr wScale,
            [MarshalAs(UnmanagedType.I1)] bool isE5m2,
            IntPtr bias,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_fused_residual_rmsnorm(
            IntPtr residual,
            IntPtr delta,
            IntPtr weight,
            float eps,
            IntPtr* outResidual,
            IntPtr* outNormed
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_fused_silu_mul(
            IntPtr gate,
            IntPtr up,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_gguf_pack_q4_k(
            IntPtr w,
            IntPtr* outRaw
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_gguf_pack_q8_0(
            IntPtr w,
            IntPtr* outRaw
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_gguf_linear(
            IntPtr x,
            IntPtr rawBlocks,
            nuint outFeatures,
            nuint inFeatures,
            uint schemeTag,
            IntPtr bias,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_group_int4_pack(
            IntPtr w,
            nuint groupSize,
            [MarshalAs(UnmanagedType.I1)] bool symmetric,
            IntPtr* outQweight,
            IntPtr* outScales,
            IntPtr* outQzeros
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_group_int4_linear(
            IntPtr x,
            IntPtr qweight,
            IntPtr scales,
            IntPtr qzeros,
            nuint groupSize,
            IntPtr bias,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_gguf_dequantize(
            IntPtr rawBlocks,
            nuint outFeatures,
            nuint inFeatures,
            uint schemeTag,
            IntPtr* outF32
        );

        // ============================================================================
        // 10g. Householder Gated DeltaProduct (GDP), AdaLN-RMSNorm & Adaptive-Delta
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_gated_deltaproduct_recurrence(
            IntPtr q,
            IntPtr k,
            IntPtr v,
            IntPtr a,
            IntPtr b,
            IntPtr aLog,
            IntPtr dtBias,
            byte allowNegEigval,
            IntPtr stateInout,
            IntPtr* outTensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_adaln_rmsnorm(
            IntPtr x,
            IntPtr weight,
            IntPtr scale,
            IntPtr shift,
            float eps,
            IntPtr* outTensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_adaptive_delta_state_update(
            IntPtr state,
            IntPtr proposal,
            IntPtr gateLogits,
            IntPtr baseAlphaRaw,
            IntPtr* outTensor
        );

        // ============================================================================
        // 10h. Multimodal Frontier Ops: Radial Attention, SVG2, SageAttention,
        //      TDT Transducer Loss/Decode & FAST DCT Action Codec
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_radial_spatiotemporal_attn(
            IntPtr q,
            IntPtr k,
            IntPtr v,
            nuint frames,
            nuint spatialTokens,
            nuint baseBandWidth,
            byte causalTemporal,
            IntPtr* outTensor,
            float* outDensityOrNull
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_svg2_semantic_block_sparse_attn(
            IntPtr q,
            IntPtr k,
            IntPtr v,
            nuint numClusters,
            nuint topKClusters,
            nuint kmeansIters,
            byte causal,
            IntPtr* outTensor,
            float* outDensityOrNull
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sage_smooth_quant_attn(
            IntPtr q,
            IntPtr k,
            IntPtr v,
            nuint blockSize,
            byte causal,
            IntPtr* outTensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tdt_transducer_forward_loss(
            IntPtr tokenLogits,
            IntPtr durationLogits,
            uint* targetsFlat,
            nuint targetsFlatLen,
            nuint* targetLengths,
            nuint* inputLengths,
            nuint batchSize,
            nuint* durations,
            nuint numDurations,
            uint blankId,
            float* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tdt_greedy_decode(
            IntPtr tokenLogits,
            IntPtr durationLogits,
            nuint* durations,
            nuint numDurations,
            uint blankId,
            nuint maxSymbolsPerStep,
            uint* outTokens,
            nuint* outTimestampsOrNull,
            nuint outCap,
            nuint* outLen,
            nuint* outFramesSkippedOrNull
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_fast_dct_action_encode(
            IntPtr actions,
            float scale,
            IntPtr* outTokensI32,
            IntPtr* outCoeffsF32OrNull
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_fast_dct_action_decode(
            IntPtr tokens,
            float scale,
            IntPtr* outActions
        );

        // ============================================================================
        // 10i. CuTe Swizzle, Composable EVT Matmul & SubCubic-LLM (arXiv:2612.40290)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_cute_swizzle_offset(
            uint bBits,
            uint mBase,
            uint sShift,
            nuint offset,
            nuint* outSwizzled
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_evt_matmul(
            IntPtr a,
            IntPtr b,
            byte transposeB,
            IntPtr biasOrNull,
            IntPtr residualOrNull,
            float alpha,
            float beta,
            uint activationKind,
            byte roundBf16,
            IntPtr* outTensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_subcubic_select_plan(
            nuint m,
            nuint n,
            nuint k,
            SynopSubCubicConfig* cfgOrNull,
            SynopSubCubicPlanResult* outPlan
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_subcubic_matmul(
            IntPtr a,
            IntPtr b,
            SynopSubCubicConfig* cfgOrNull,
            IntPtr* outTensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_subcubic_matmul_swiglu_fused(
            IntPtr x,
            IntPtr wUp,
            IntPtr wGate,
            SynopSubCubicConfig* cfgOrNull,
            IntPtr* outTensor
        );

        // ============================================================================
        // 11. Kernel Catalog & 331/331 Parity Witness
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_compute_kernel_catalog(SynopComputeKernelCatalogNative* outCatalog);
    }
}
