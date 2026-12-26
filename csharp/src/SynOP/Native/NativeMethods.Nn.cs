using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 3 Neural Networks: `synop-nn` POD Structs (exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 32-byte C99 POD matching SynopNnLlamaConfig (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopNnLlamaConfigNative
    {
        public uint VocabSize;
        public uint DModel;
        public uint NLayers;
        public uint NHeads;
        public uint NKvHeads;
        public uint DFf;
        public float RopeTheta;
        public float RmsEps;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopNnRaonProjectionMetrics (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopNnRaonProjectionMetricsNative
    {
        public double Rho;
        public double Gamma;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopNnMoeTelemetry (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopNnMoeTelemetryNative
    {
        public double TotalBalanceLoss;
        public double LoadCv;
        public uint NumTokens;
        public uint TopK;
        public uint TotalRoutedAssignments;
        public uint DroppedAssignments;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopNnMaskedDiffusionElbo (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopNnMaskedDiffusionElboNative
    {
        public double Loss;
        public uint MaskedCount;
        public uint Pad0;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopNnBitPackedStats (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopNnBitPackedStatsNative
    {
        public double Density;
        public uint ActiveEvents;
        public uint Pad0;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopNnDiffusionStepConfig (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopNnDiffusionStepConfigNative
    {
        public uint PredictionType;
        public uint VarianceType;
        public uint NumInferenceSteps;
        public float ClipSample;
        public float DynamicThresholdingRatio;
        public byte HasClipSample;
        public byte HasDynamicThresholding;
        public fixed byte Pad0[2];
        public float FlowSChurn;
        public float FlowSNoise;
    }

    /// <summary>Exact 64-byte C99 POD matching SynopNnCatalog (SYNOP_STATIC_ASSERT == 64).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopNnCatalogNative
    {
        public uint PubUseSymbolCount;
        public uint LinearBytes;
        public uint LlamaConfigBytes;
        public uint LlamaModelBytes;
        public uint KvCacheBytes;
        public uint UniversalAttnBytes;
        public uint LinearAttnBytes;
        public uint UniversalMoeBytes;
        public uint SparseAttnBytes;
        public uint EngramBlockBytes;
        public uint HNetBlockBytes;
        public uint NoiseFlowSchedulerBytes;
        public uint DiscreteDiffusionBytes;
        public uint SpikformerBlockBytes;
        public uint GraphBatchBytes;
        public uint ActionDynamicsBytes;
    }

    /// <summary>
    /// Stage 3 Layer 3 Neural Networks P/Invoke declarations over Pure C99 `synop_c_nn.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop-nn` (304 functions, 7 POD structs, 67 opaque handles) with strictly
    /// blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsNn
    {
        static NativeMethodsNn()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. Core Layers, UnaryModule Factories, Sequential, RunningNorm & PortFusion
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_linear_new(
            nuint inFeatures,
            nuint outFeatures,
            [MarshalAs(UnmanagedType.I1)] bool bias,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_linear_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_linear_dims(
            IntPtr handle,
            nuint* outInFeatures,
            nuint* outOutFeatures
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_linear_weight(IntPtr handle, IntPtr* outTensor);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_linear_bias(IntPtr handle, IntPtr* outTensor, byte* outHasBias);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_linear_set_weight(IntPtr handle, IntPtr weight);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_linear_set_bias(IntPtr handle, IntPtr bias);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_linear_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_linear_quantize_block(
            IntPtr handle,
            byte* schemeCstr,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_embedding_new(
            nuint vocabSize,
            nuint dModel,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_embedding_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_embedding_weight(IntPtr handle, IntPtr* outTensor);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_embedding_forward(
            IntPtr handle,
            uint* tokenIds,
            nuint len,
            IntPtr* outY
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_rmsnorm_new(nuint dModel, float eps, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_rmsnorm_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_rmsnorm_weight(IntPtr handle, IntPtr* outTensor);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_rmsnorm_eps(IntPtr handle, float* outEps);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_rmsnorm_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_unary_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_param_count(IntPtr handle, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_linear(
            nuint inFeatures,
            nuint outFeatures,
            [MarshalAs(UnmanagedType.I1)] bool bias,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_rmsnorm(nuint dModel, float eps, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_layernorm(nuint normalizedShape, float eps, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_groupnorm(
            nuint numGroups,
            nuint numChannels,
            float eps,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_batchnorm1d(
            nuint numFeatures,
            float momentum,
            float eps,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_batchnorm2d(
            nuint numFeatures,
            float momentum,
            float eps,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_instancenorm2d(nuint numFeatures, float eps, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_conv1d(
            nuint inChannels,
            nuint outChannels,
            nuint kernelSize,
            nuint stride,
            nuint padding,
            nuint dilation,
            nuint groups,
            [MarshalAs(UnmanagedType.I1)] bool bias,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_conv2d(
            nuint inChannels,
            nuint outChannels,
            nuint kH,
            nuint kW,
            nuint sH,
            nuint sW,
            nuint pH,
            nuint pW,
            nuint dH,
            nuint dW,
            nuint groups,
            [MarshalAs(UnmanagedType.I1)] bool bias,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_conv3d(
            nuint inChannels,
            nuint outChannels,
            nuint kD,
            nuint kH,
            nuint kW,
            nuint sD,
            nuint sH,
            nuint sW,
            nuint pD,
            nuint pH,
            nuint pW,
            [MarshalAs(UnmanagedType.I1)] bool bias,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_conv_transpose2d(
            nuint inChannels,
            nuint outChannels,
            nuint kH,
            nuint kW,
            nuint sH,
            nuint sW,
            nuint pH,
            nuint pW,
            [MarshalAs(UnmanagedType.I1)] bool bias,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_max_pool2d(
            nuint kH,
            nuint kW,
            nuint sH,
            nuint sW,
            nuint pH,
            nuint pW,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_avg_pool2d(
            nuint kH,
            nuint kW,
            nuint sH,
            nuint sW,
            nuint pH,
            nuint pW,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_adaptive_avg_pool2d(nuint outH, nuint outW, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_upsample2d(
            nuint outH,
            nuint outW,
            uint modeTag,
            [MarshalAs(UnmanagedType.I1)] bool alignCorners,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_pixel_shuffle(nuint upscaleFactor, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_pixel_unshuffle(nuint downscaleFactor, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_pad2d(
            nuint left,
            nuint right,
            nuint top,
            nuint bottom,
            uint modeTag,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_dropout(float p, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_dropout2d(float p, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_drop_path(float dropProb, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_prelu(nuint numParameters, float init, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_flatten(nuint startDim, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_activation(uint actTag, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_residual_block(nuint dim, ulong seed, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_ssm_block(
            nuint dModel,
            nuint dState,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_deform_conv2d(
            nuint inChannels,
            nuint outChannels,
            nuint kH,
            nuint kW,
            nuint sH,
            nuint sW,
            nuint pH,
            nuint pW,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_spectral_conv1d(
            nuint inChannels,
            nuint outChannels,
            nuint modes,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_sequential_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_sequential_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_sequential_push(IntPtr seq, IntPtr* layerInout);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_sequential_len(IntPtr seq, nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_sequential_param_count(IntPtr seq, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_sequential_forward(IntPtr seq, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_running_norm_stats_new(nuint numFeatures, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_running_norm_stats_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_running_norm_stats_tensors(
            IntPtr handle,
            IntPtr* outMean,
            IntPtr* outVar
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_port_fusion_new(
            nuint dHidden,
            nuint dCond,
            nuint dOut,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_port_fusion_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_port_fusion_forward(
            IntPtr handle,
            IntPtr hidden,
            IntPtr cond,
            IntPtr* outY
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_unary_port_adapter_apply(
            nuint inFeatures,
            nuint outFeatures,
            ulong seed,
            IntPtr x,
            IntPtr* outY
        );

        // ============================================================================
        // 2. Residual Highways & Birkhoff Polytope (Raon-Helmert / Sinkhorn / mHC / AttnRes)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_build_helmert_basis(nuint n, float* outBuf, nuint cap, nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_join_param_path(
            byte* prefixCstr,
            byte* nameCstr,
            byte* outBuf,
            nuint bufCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_raon_projector_new(nuint numBranches, float eta, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_raon_projector_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_raon_projector_param_len(IntPtr handle, nuint* outParamLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_raon_projector_project(
            IntPtr handle,
            float* zParams,
            nuint zLen,
            float* outMatrix,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_raon_projector_project_detailed(
            IntPtr handle,
            float* zParams,
            nuint zLen,
            float etaOverride,
            [MarshalAs(UnmanagedType.I1)] bool hasEtaOverride,
            float* outMatrix,
            nuint cap,
            nuint* outLen,
            SynopNnRaonProjectionMetricsNative* outMetrics
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_sinkhorn_projector_new(
            nuint numBranches,
            nuint iters,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_sinkhorn_projector_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_sinkhorn_projector_project(
            IntPtr handle,
            float* paramsVal,
            nuint len,
            float* outMatrix,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_residual_standard_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_residual_hyper_new(nuint numBranches, ulong seed, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_residual_gated_new(
            nuint dModel,
            nuint numBranches,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_residual_mhc_raon_new(
            nuint numBranches,
            float eta,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_residual_mhc_sinkhorn_new(
            nuint numBranches,
            nuint iters,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_residual_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_residual_name(
            IntPtr handle,
            byte* outBuf,
            nuint bufCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_residual_num_branches(IntPtr handle, nuint* outNumBranches);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_residual_apply_step(
            IntPtr handle,
            IntPtr x,
            IntPtr sublayerOut,
            IntPtr* outY
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_residual_mhc_mixing_matrix(
            IntPtr handle,
            float* outMatrix,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_attn_residual_full_new(nuint dModel, ulong seed, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_attn_residual_block_new(nuint dModel, ulong seed, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_attn_residual_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_attn_residual_attend(
            IntPtr handle,
            IntPtr* candidates,
            nuint count,
            IntPtr* outY,
            float* outWeights,
            nuint weightsCap,
            nuint* outWeightsLen
        );

        // ============================================================================
        // 3. Attention, Sparse Attention, KV Compressors, Linear / Hybrid / Looped
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_mha_new(nuint dModel, nuint nHeads, ulong seed, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_mha_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_mha_forward(
            IntPtr handle,
            IntPtr qIn,
            IntPtr kvIn,
            [MarshalAs(UnmanagedType.I1)] bool isCausal,
            IntPtr* outY
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_universal_attn_causal_gqa(
            nuint dModel,
            nuint nHeads,
            nuint nKvHeads,
            float ropeTheta,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_universal_attn_bidirectional(
            nuint dModel,
            nuint nHeads,
            [MarshalAs(UnmanagedType.I1)] bool qkNorm,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_universal_attn_causal_mla(
            nuint dModel,
            nuint nHeads,
            nuint qLoraRank,
            nuint kvLoraRank,
            nuint qkHeadDim,
            nuint vHeadDim,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_universal_attn_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_universal_attn_forward(IntPtr handle, IntPtr hidden, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_sparse_attn_gated_mla(
            nuint dModel,
            nuint numQHeads,
            nuint headDim,
            nuint rotaryDim,
            nuint blockTokens,
            nuint topKBlocks,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_sparse_attn_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_sparse_attn_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_kv_compressor_avg_pool(nuint window, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_kv_compressor_softmax_pool(
            nuint window,
            nuint dIdx,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_kv_compressor_fps_kmeans(
            nuint blockTokens,
            nuint centroidsPerBlock,
            nuint iters,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_kv_compressor_heavy(
            nuint window,
            float residualBlend,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_kv_compressor_identity(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_kv_compressor_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_kv_compressor_ratio(IntPtr handle, nuint* outRatio);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_kv_compressor_compress_keys(
            IntPtr handle,
            IntPtr keys,
            IntPtr* outCompressed
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_linear_attn_new(
            byte* variantCstr,
            nuint dModel,
            nuint nHeads,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_linear_attn_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_linear_attn_forward(
            IntPtr handle,
            IntPtr hidden,
            IntPtr initState,
            IntPtr* outY,
            IntPtr* outState
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_hybrid_block_new(
            nuint dModel,
            nuint nHeads,
            nuint dFf,
            byte* variantCstr,
            float normEps,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_hybrid_block_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_hybrid_block_mixer_kind(
            IntPtr handle,
            byte* outBuf,
            nuint bufCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_hybrid_block_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_looped_block_new(
            nuint dModel,
            nuint dFf,
            nuint numHeads,
            nuint minLoops,
            nuint maxLoops,
            float haltingThreshold,
            [MarshalAs(UnmanagedType.I1)] bool hasHalting,
            uint injectionModeTag,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_looped_block_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_looped_block_forward(
            IntPtr handle,
            IntPtr x,
            nuint overrideMaxLoops,
            IntPtr* outY,
            nuint* outLoopsExecuted
        );

        // ============================================================================
        // 4. Universal MoE, Router, Experts, Latent Projector & Aux-Loss-Free Bias
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_universal_moe_new(
            nuint dModel,
            nuint numRoutedExperts,
            nuint topK,
            nuint dFfnRouted,
            nuint numSharedExperts,
            nuint dFfnShared,
            nuint latentDim,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_universal_moe_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_universal_moe_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr* outY,
            SynopNnMoeTelemetryNative* outTelemetry,
            uint* outExpertLoads,
            nuint loadsCap,
            nuint* outLoadsLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_moe_router_new(
            nuint dModel,
            nuint numExperts,
            nuint topK,
            uint affinityTag,
            [MarshalAs(UnmanagedType.I1)] bool normTopkProb,
            float routedScalingFactor,
            float biasGamma,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_moe_router_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_moe_router_route(
            IntPtr handle,
            IntPtr x,
            nuint batchSize,
            SynopNnMoeTelemetryNative* outTelemetry,
            uint* outExpertLoads,
            nuint loadsCap,
            nuint* outLoadsLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_moe_layer_new(
            nuint dModel,
            nuint dFf,
            nuint numExperts,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_moe_layer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_moe_layer_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr* outY,
            IntPtr* outProbs
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_aux_bias_new(
            nuint numExperts,
            float updateRateGamma,
            float biasClamp,
            [MarshalAs(UnmanagedType.I1)] bool hasBiasClamp,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_aux_bias_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_aux_bias_update(IntPtr handle, uint* expertLoads, nuint len);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_aux_bias_copy(
            IntPtr handle,
            float* outBiases,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_latent_projector_new(
            nuint dModel,
            nuint dLatent,
            [MarshalAs(UnmanagedType.I1)] bool useLatentNorm,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_latent_projector_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_latent_projector_ratio(IntPtr handle, float* outRatio);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_latent_projector_compress(IntPtr handle, IntPtr x, IntPtr* outZ);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_latent_projector_expand(IntPtr handle, IntPtr z, IntPtr* outX);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_swiglu_expert_new(
            nuint dIo,
            nuint dFfn,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_swiglu_expert_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_swiglu_expert_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_shared_expert_new(
            nuint numShared,
            nuint dModel,
            nuint dFfnShared,
            [MarshalAs(UnmanagedType.I1)] bool withSigmoidGate,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_shared_expert_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_shared_expert_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        // ============================================================================
        // 5. LlamaForCausalLM, LlamaBlock, KvCache & Q4_0 Quantized Llama
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_kv_cache_new(
            nuint nLayers,
            nuint batchSize,
            nuint nKvHeads,
            nuint maxSeqLen,
            nuint headDim,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_kv_cache_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_kv_cache_info(
            IntPtr handle,
            nuint* outSeqLen,
            nuint* outMaxSeqLen,
            nuint* outNumLayers
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_kv_cache_reset(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_llama_block_new(
            SynopNnLlamaConfigNative* cfg,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_llama_block_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_llama_block_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_llama_block_num_params(IntPtr handle, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_llama_new(
            SynopNnLlamaConfigNative* cfg,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_llama_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_llama_forward(
            IntPtr handle,
            uint* tokenIds,
            nuint batch,
            nuint seqLen,
            IntPtr* outLogits
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_llama_prefill(
            IntPtr handle,
            uint* tokenIds,
            nuint batch,
            nuint seqLen,
            IntPtr cache,
            IntPtr* outLogits
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_llama_decode_step(
            IntPtr handle,
            uint* nextTokenIds,
            nuint batch,
            IntPtr cache,
            IntPtr* outLogits
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_llama_forward_backward_loss(
            IntPtr handle,
            uint* tokenIds,
            uint* targets,
            nuint batch,
            nuint seqLen,
            double* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_llama_save_safetensors(IntPtr handle, byte* pathCstr);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_llama_load_safetensors(IntPtr handle, byte* pathCstr);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_llama_export_gguf_q4_0(IntPtr handle, byte* pathCstr);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_quantized_linear_q4_0_from_f32(
            float* weights,
            nuint len,
            nuint outFeatures,
            nuint inFeatures,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_quantized_linear_q4_0_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_quantized_linear_q4_0_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_quantized_llama_load_gguf_mmap(byte* pathCstr, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_quantized_llama_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_quantized_llama_forward(
            IntPtr handle,
            IntPtr tokens,
            IntPtr* outLogits
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_quantized_llama_prefill(
            IntPtr handle,
            IntPtr prompt,
            IntPtr cache,
            IntPtr* outLogits
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_quantized_llama_decode_step(
            IntPtr handle,
            IntPtr nextTokens,
            IntPtr cache,
            IntPtr* outLogits
        );

        // ============================================================================
        // 6. Engram Memory, H-Net, Scientific, Equivariant, Sparse 3D & RNNs
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_engram_new(
            nuint dModel,
            nuint dMem,
            nuint vocabSize,
            uint* ngramOrders,
            nuint numOrders,
            nuint headsPerOrder,
            nuint baseBucketsPerHead,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_engram_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_engram_forward(
            IntPtr handle,
            IntPtr hidden,
            uint* tokenIds,
            nuint numTokens,
            IntPtr* outY
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_token_canon_identity(nuint vocabSize, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_token_canon_from_surfaces(
            byte** surfaces,
            nuint count,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_token_canon_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_token_canon_unique_count(IntPtr handle, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_token_canon_canonicalize(
            IntPtr handle,
            uint* rawIds,
            nuint len,
            uint* outIds,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_ngram_hasher_new(
            uint* ngramOrders,
            nuint numOrders,
            nuint headsPerOrder,
            nuint baseBuckets,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_ngram_hasher_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_ngram_hasher_info(
            IntPtr handle,
            nuint* outTotalHeads,
            nuint* outTotalEntries
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_ngram_hasher_hash_sequence(
            IntPtr handle,
            uint* canonicalIds,
            nuint len,
            int* outHashes,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_hnet_new(
            nuint dByte,
            nuint dMain,
            nuint nMainHeads,
            nuint nMainKvHeads,
            nuint dFfByte,
            nuint dFfMain,
            float boundaryThreshold,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_hnet_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_hnet_forward(
            IntPtr handle,
            IntPtr hidden,
            IntPtr* outY,
            float* outBoundaryProbs,
            nuint probsCap,
            nuint* outProbsLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_hnet_ragged_new(
            nuint dMain,
            nuint nHeads,
            nuint nKvHeads,
            nuint dFf,
            float normEps,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_hnet_ragged_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_hnet_ragged_forward(
            IntPtr handle,
            IntPtr packed,
            int* cuSeqlens,
            nuint numCu,
            IntPtr* outY
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_chunk_router_new(
            nuint dByte,
            float threshold,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_chunk_router_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_chunk_router_route(
            IntPtr handle,
            IntPtr hidden,
            float* outProbs,
            byte* outBoundaries,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_fno2d_new(
            nuint channels,
            nuint gridH,
            nuint gridW,
            nuint modesH,
            nuint modesW,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_fno2d_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_fno2d_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_spectral_conv2d_new(
            nuint cIn,
            nuint cOut,
            nuint modesH,
            nuint modesW,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_spectral_conv2d_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_spectral_conv2d_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_ttt_linear_new(
            nuint hiddenSize,
            nuint miniBatchSize,
            float baseLr,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_ttt_linear_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_ttt_linear_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr* outY,
            IntPtr* outW,
            IntPtr* outB
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_equivariant_tp_new(
            nuint inChannels,
            nuint outChannels,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_equivariant_tp_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_equivariant_tp_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr coords,
            IntPtr* outY
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_voxel_rulebook_build(
            int* coordsFlat4,
            nuint numVoxels,
            nuint kD,
            nuint kH,
            nuint kW,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_voxel_rulebook_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_voxel_rulebook_stats(
            IntPtr handle,
            nuint* outNActive,
            nuint* outTotalRules
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_sparse_conv3d_new(
            nuint inChannels,
            nuint outChannels,
            nuint kD,
            nuint kH,
            nuint kW,
            [MarshalAs(UnmanagedType.I1)] bool withBias,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_sparse_conv3d_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_sparse_conv3d_forward(
            IntPtr handle,
            IntPtr feats,
            IntPtr rulebook,
            IntPtr* outY
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_gru_cell_new(
            nuint inputSize,
            nuint hiddenSize,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_gru_cell_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_gru_cell_unroll(
            IntPtr handle,
            IntPtr* xs,
            nuint steps,
            IntPtr h0,
            IntPtr* outHn
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_lstm_cell_new(
            nuint inputSize,
            nuint hiddenSize,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_lstm_cell_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_lstm_cell_unroll(
            IntPtr handle,
            IntPtr* xs,
            nuint steps,
            IntPtr h0,
            IntPtr c0,
            IntPtr* outHn,
            IntPtr* outCn
        );

        // ============================================================================
        // 7. Diffusion / Flow / Discrete Diffusion & Speculative Drafters
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_noise_flow_rectified_flow(float shift, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_noise_flow_ddim_default(
            nuint numTrainSteps,
            float eta,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_noise_flow_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_noise_flow_timesteps(
            IntPtr handle,
            nuint numInferenceSteps,
            float* outTimesteps,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_noise_flow_add_noise(
            IntPtr handle,
            IntPtr cleanX0,
            IntPtr noise,
            float tNorm,
            IntPtr* outXt
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_noise_flow_step(
            IntPtr handle,
            IntPtr modelOutput,
            float tCurr,
            float tNext,
            IntPtr xT,
            SynopNnDiffusionStepConfigNative* optCfg,
            ulong seed,
            IntPtr* outPrev
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_noise_flow_sample_logit_normal(
            nuint batch,
            float mean,
            float stdDev,
            ulong seed,
            ulong stepIdx,
            float* outTimesteps,
            nuint cap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_noise_flow_sinusoidal_embedding(
            float* timesteps,
            nuint len,
            nuint dim,
            float maxPeriod,
            IntPtr* outEmb
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_dit_block_new(
            nuint dModel,
            nuint dCond,
            nuint nHeads,
            nuint dFf,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_dit_block_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_dit_block_forward(
            IntPtr handle,
            IntPtr hidden,
            IntPtr cond,
            IntPtr* outY
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_discrete_diffusion_llada(
            nuint vocabSize,
            uint maskTokenId,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_discrete_diffusion_gemma(
            nuint vocabSize,
            uint maskTokenId,
            nuint blockSize,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_discrete_diffusion_tidar(
            nuint vocabSize,
            uint maskTokenId,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_discrete_diffusion_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_discrete_diffusion_corrupt(
            IntPtr handle,
            uint* cleanIds,
            nuint len,
            nuint promptLen,
            float t,
            ulong seed,
            uint* outCorrupted,
            byte* outMaskFlags
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_discrete_diffusion_elbo_loss(
            IntPtr handle,
            IntPtr logits,
            uint* cleanIdsFlat,
            byte* maskFlagsFlat,
            nuint batch,
            nuint seqLen,
            float t,
            SynopNnMaskedDiffusionElboNative* outElbo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_drafter_mtp_chain_new(
            nuint vocabSize,
            nuint dModel,
            nuint depth,
            float lossWeight,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_drafter_dflash_new(
            nuint vocabSize,
            nuint dModel,
            nuint blockLen,
            nuint numInjectedLayers,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_drafter_dspark_new(
            nuint vocabSize,
            nuint dModel,
            nuint lowRank,
            nuint maxSteps,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_drafter_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_drafter_propose(
            IntPtr handle,
            IntPtr lastHidden,
            uint* anchorTokens,
            nuint batch,
            nuint draftLen,
            uint* outTokensFlat,
            float* outConfFlat,
            nuint cap,
            nuint* outTotalTokens,
            nuint* outForwardPasses
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_drafter_mtp_training_loss(
            IntPtr handle,
            IntPtr hSeq,
            uint* tokenIdsFlat,
            nuint batch,
            nuint seqLen,
            double* outTotalLoss,
            float* outDepthLosses,
            nuint depthCap,
            nuint* outDepthLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_mtp_depth_head_new(nuint dModel, ulong seed, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_mtp_depth_head_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_mtp_depth_head_step(
            IntPtr handle,
            IntPtr hPrev,
            IntPtr tokEmb,
            IntPtr* outH
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_verify_scheduler_new(
            nuint minLen,
            nuint maxLen,
            float survivalStopThreshold,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_verify_scheduler_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_verify_scheduler_should_stop(
            IntPtr handle,
            float* stepConfidences,
            nuint len,
            byte* outStop
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_verify_scheduler_choose_len(
            IntPtr handle,
            float* stepConfidences,
            nuint len,
            nuint* outLen
        );

        // ============================================================================
        // 8. Graph Neural Networks (GNN)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_batch_new(
            nuint numNodes,
            uint* edgeSrc,
            uint* edgeDst,
            nuint numEdges,
            uint* nodeGraphId,
            nuint numGraphs,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_graph_batch_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_batch_counts(
            IntPtr handle,
            nuint* outNumNodes,
            nuint* outNumEdges
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_batch_set_edge_attr(IntPtr handle, IntPtr edgeAttr);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_batch_set_edge_type(
            IntPtr handle,
            uint* edgeType,
            nuint numEdges
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_gcn_conv_new(
            nuint inFeatures,
            nuint outFeatures,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_gcn_conv_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_gcn_conv_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr edgeSrc,
            IntPtr edgeDst,
            IntPtr edgeWeight,
            IntPtr* outY
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_gatv2_new(
            nuint inDim,
            nuint outHeadDim,
            nuint numHeads,
            float negSlope,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_sage_new(
            nuint inDim,
            nuint outDim,
            uint aggTag,
            [MarshalAs(UnmanagedType.I1)] bool l2Normalize,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_gin_new(
            nuint inDim,
            nuint hiddenDim,
            nuint outDim,
            float initEps,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_mpnn_edge_new(
            nuint nodeDim,
            nuint edgeDim,
            nuint outDim,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_rgcn_new(
            nuint inDim,
            nuint outDim,
            nuint numRelations,
            nuint numBases,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_global_pool_new(uint opTag, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_gps_block_new(
            nuint hiddenSize,
            nuint numHeads,
            nuint ffnHidden,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_graph_layer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_graph_layer_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr graph,
            IntPtr* outY
        );

        // ============================================================================
        // 9. Neuromorphic SNN (LIF, PLIF, ALIF, AELIF, Izhikevich, Spikformer, BitPacked, e-prop, STDP)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_lif_new(
            float beta,
            float threshold,
            float surrogateAlpha,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_lif_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_lif_step(
            IntPtr handle,
            IntPtr x,
            IntPtr vPrev,
            IntPtr* outSpikes,
            IntPtr* outVNext
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_plif_new(
            nuint numNeurons,
            float initBeta,
            float threshold,
            uint surrogateTag,
            float surrogateAlpha,
            uint resetModeTag,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_plif_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_plif_step(
            IntPtr handle,
            IntPtr x,
            IntPtr vPrev,
            IntPtr* outSpikes,
            IntPtr* outVNext,
            IntPtr* outVPre
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_plif_effective_betas(
            IntPtr handle,
            float* outBetas,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_alif_new(
            float betaMem,
            float rhoAdapt,
            float baseThreshold,
            float betaAdapt,
            uint resetModeTag,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_alif_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_alif_step(
            IntPtr handle,
            IntPtr x,
            IntPtr vPrev,
            IntPtr aPrev,
            IntPtr* outSpikes,
            IntPtr* outVNext,
            IntPtr* outANext,
            IntPtr* outThresh
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_aelif_new(
            nuint numNeurons,
            uint presetTag,
            uint surrogateTag,
            float surrogateAlpha,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_aelif_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_aelif_step(
            IntPtr handle,
            IntPtr current,
            IntPtr vPrev,
            IntPtr wPrev,
            IntPtr* outSpikes,
            IntPtr* outVNext,
            IntPtr* outWNext,
            IntPtr* outVPre
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_aelif_block_new(
            nuint hiddenDim,
            nuint timeSteps,
            uint presetTag,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_aelif_block_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_aelif_block_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_izhikevich_new(uint presetTag, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_izhikevich_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_izhikevich_init_state(
            IntPtr handle,
            nuint n,
            float* outV,
            float* outU
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_izhikevich_step(
            IntPtr handle,
            float* iExt,
            nuint len,
            float* vInout,
            float* uInout,
            float* outSpikes
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_spikformer_new(
            nuint hiddenSize,
            nuint numHeads,
            nuint ffnHidden,
            nuint numTimesteps,
            float beta,
            float threshold,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_spikformer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_spikformer_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_bitpacked_linear_new(
            nuint inFeatures,
            nuint outFeatures,
            [MarshalAs(UnmanagedType.I1)] bool bias,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_bitpacked_linear_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_bitpacked_linear_forward(
            IntPtr handle,
            IntPtr spikes,
            IntPtr* outY,
            SynopNnBitPackedStatsNative* outStats
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_eprop_linear_new(
            nuint inFeatures,
            nuint outFeatures,
            float betaMem,
            float threshold,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_eprop_linear_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_eprop_linear_step(
            IntPtr handle,
            float* xPre,
            nuint inLen,
            float* learningSignal,
            nuint lsLen,
            float* outSpikes,
            nuint outCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_stdp_synapse_new(
            nuint inFeatures,
            nuint outFeatures,
            float initWeight,
            float decayPre,
            float decayPost,
            float aPlus,
            float aMinus,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_stdp_synapse_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_stdp_synapse_update(
            IntPtr handle,
            float* sPre,
            nuint preLen,
            float* sPost,
            nuint postLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_stdp_synapse_copy_weight(
            IntPtr handle,
            float* outWeight,
            nuint cap,
            nuint* outLen
        );

        // ============================================================================
        // 10. Embodied World Models & TensorDataset / DataLoader
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_action_dynamics_new(
            nuint dLatent,
            nuint dAction,
            nuint dCond,
            nuint nHeads,
            nuint dFf,
            [MarshalAs(UnmanagedType.I1)] bool withRewardHead,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_action_dynamics_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_action_dynamics_step(
            IntPtr handle,
            IntPtr latent,
            IntPtr action,
            IntPtr* outNextZ,
            IntPtr* outReward
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_action_head_new(
            nuint dCond,
            nuint dHidden,
            nuint horizon,
            nuint actionDim,
            uint modeTag,
            float limit,
            float maxDelta,
            [MarshalAs(UnmanagedType.I1)] bool hasMaxDelta,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_action_head_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_action_head_forward(IntPtr handle, IntPtr cond, IntPtr* outActions);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_tensor_dataset_new(
            float* features,
            nuint featLen,
            float* targets,
            nuint tgtLen,
            nuint featDim,
            nuint tgtDim,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_tensor_dataset_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_tensor_dataset_len(IntPtr handle, nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_tensor_dataset_get(
            IntPtr handle,
            nuint index,
            float* outFeatures,
            nuint featCap,
            nuint* outFeatLen,
            float* outTargets,
            nuint tgtCap,
            nuint* outTgtLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_data_loader_new(
            IntPtr dataset,
            nuint batchSize,
            uint samplerTag,
            ulong seed,
            double* weights,
            nuint weightsLen,
            nuint numSamples,
            [MarshalAs(UnmanagedType.I1)] bool dropLast,
            nuint prefetchFactor,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_data_loader_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_data_loader_count_batches(
            IntPtr handle,
            nuint epoch,
            nuint startBatchIdx,
            nuint* outNumBatches
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_data_loader_collect_batch(
            IntPtr handle,
            nuint epoch,
            nuint batchIdx,
            nuint* outBatchSize,
            float* outFeatures,
            nuint featCap,
            nuint* outFeatLen,
            float* outTargets,
            nuint tgtCap,
            nuint* outTgtLen
        );

        // ============================================================================
        // 11. Complete 188-Symbol Catalog
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_catalog(SynopNnCatalogNative* outVal);

        // ============================================================================
        // 12. Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_swin_window_attn_new(
            nuint dModel, nuint nHeads, nuint windowSize, nuint shiftSize, ulong seed, IntPtr* outHandle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_swin_window_attn_free(IntPtr handle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_swin_window_attn_forward(
            IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_axial_attn_new(
            nuint dModel, nuint nHeads, [MarshalAs(UnmanagedType.I1)] bool includeTimeAxis,
            [MarshalAs(UnmanagedType.I1)] bool causalTime, ulong seed, IntPtr* outHandle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_axial_attn_free(IntPtr handle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_axial_attn_forward_2d(IntPtr handle, IntPtr x, IntPtr* outY);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_axial_attn_forward_3d(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_mmdit_block_new(
            nuint dModel, nuint dCond, nuint nHeads, nuint dFf,
            [MarshalAs(UnmanagedType.I1)] bool qkNorm, ulong seed, IntPtr* outHandle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_mmdit_block_free(IntPtr handle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_mmdit_block_forward(
            IntPtr handle, IntPtr streamA, IntPtr streamB, IntPtr cond, IntPtr* outA, IntPtr* outB);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_audiovisual_sync_new(
            nuint dModel, nuint nHeads, float temporalSigma, ulong seed, IntPtr* outHandle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_audiovisual_sync_free(IntPtr handle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_audiovisual_sync_forward(
            IntPtr handle, IntPtr video, IntPtr audio, IntPtr* outVideo, IntPtr* outAudio);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_causal_conv3d_new(
            nuint inChannels, nuint outChannels, nuint kt, nuint kh, nuint kw,
            nuint st, nuint sh, nuint sw, nuint padH, nuint padW,
            [MarshalAs(UnmanagedType.I1)] bool withBias, ulong seed, IntPtr* outHandle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_causal_conv3d_free(IntPtr handle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_causal_conv3d_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_conv_transpose1d_new(
            nuint inChannels, nuint outChannels, nuint kernelSize, nuint stride,
            nuint padding, nuint outputPadding, [MarshalAs(UnmanagedType.I1)] bool withBias,
            ulong seed, IntPtr* outHandle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_conv_transpose1d_free(IntPtr handle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_conv_transpose1d_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_snake_activation_new(nuint channels, IntPtr* outHandle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_snake_activation_free(IntPtr handle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_snake_activation_forward(IntPtr handle, IntPtr x, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_triangle_attn_new(
            nuint cZ, nuint cHidden, nuint nHeads, [MarshalAs(UnmanagedType.I1)] bool endingNode,
            ulong seed, IntPtr* outHandle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_triangle_attn_free(IntPtr handle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_triangle_attn_forward(IntPtr handle, IntPtr z, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_triangle_mult_new(
            nuint cZ, nuint cHidden, [MarshalAs(UnmanagedType.I1)] bool incoming,
            ulong seed, IntPtr* outHandle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_triangle_mult_free(IntPtr handle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_triangle_mult_forward(IntPtr handle, IntPtr z, IntPtr* outY);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_ipa_new(
            nuint cS, nuint cZ, nuint cHidden, nuint nHeads, nuint nQkPoints, nuint nVPoints,
            ulong seed, IntPtr* outHandle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_nn_ipa_free(IntPtr handle);
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_ipa_forward(
            IntPtr handle, IntPtr s, IntPtr z, IntPtr quats, IntPtr trans, IntPtr* outY);

        // ============================================================================
        // 13. NAVER DLoop Confidence-Gated Speculative Drafting
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_nn_dloop_stage_confidence(
            float* probs,
            nuint count,
            uint metricTag,
            float* outScore
        );

        // ============================================================================
        // 14. Looped Diffusion & Real-Time Chunking (RTC) Stitching
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rtc_blend_prefix_inpaint(
            float* prevChunk,
            float* proposedChunk,
            nuint horizon,
            nuint actionDim,
            nuint committedPrefixLen,
            nuint delaySteps,
            float softMaskDecay,
            float* outBlended,
            nuint outCap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_latent_cycle_shift_frames(
            IntPtr videoLatent,
            nuint shiftOffset,
            byte inverse,
            IntPtr* outTensor
        );
    }
}
