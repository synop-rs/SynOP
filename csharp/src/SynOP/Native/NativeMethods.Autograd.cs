using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 3a: `synop-autograd` Reverse P/Invoke Callback Delegates (Unity IL2CPP AOT-Safe)
    // ============================================================================

    /// <summary>C99 callback `SynopDualFn` for forward-mode AD (`jvp`, `kth`, `pinn`, `hvp`).</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopDualFn(
        IntPtr dualIn,
        IntPtr userData,
        IntPtr* outDual
    );

    /// <summary>C99 callback `SynopLbfgsEvalFn` for L-BFGS line search closure evaluation.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopLbfgsEvalFn(
        double* x,
        nuint len,
        IntPtr userData,
        double* outLoss,
        double* outGrad
    );

    /// <summary>C99 callback `SynopTensorUnaryFn` for Implicit Function Theorem fixed-point map `g(z)`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopTensorUnaryFn(
        IntPtr z,
        IntPtr userData,
        IntPtr* outTensor
    );

    /// <summary>C99 callback `SynopOdeDynamicsFn` for Neural ODE dynamics `dz/dt = f(z, t)`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopOdeDynamicsFn(
        IntPtr z,
        float t,
        IntPtr userData,
        IntPtr* outDz
    );

    /// <summary>C99 callback `SynopOdeVjpFn` for Neural ODE adjoint vector-Jacobian products.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopOdeVjpFn(
        IntPtr z,
        IntPtr az,
        float t,
        IntPtr userData,
        IntPtr* outVjp
    );

    // ============================================================================
    // Layer 3a: `synop-autograd` POD Structs (17 structs, exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 16-byte C99 POD matching SynopTapeLossNode (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopTapeLossNodeNative
    {
        public double Loss;
        public uint NodeId;
        public uint Pad0;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopAdamWConfig (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopAdamWConfigNative
    {
        public float Lr;
        public float Beta1;
        public float Beta2;
        public float Eps;
        public float WeightDecay;
        public byte Amsgrad;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 24-byte C99 POD matching SynopAdamConfig (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopAdamConfigNative
    {
        public float Lr;
        public float Beta1;
        public float Beta2;
        public float Eps;
        public float WeightDecay;
        public byte Amsgrad;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 16-byte C99 POD matching SynopSgdConfig (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopSgdConfigNative
    {
        public float Lr;
        public float Momentum;
        public float WeightDecay;
        public byte Nesterov;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 24-byte C99 POD matching SynopRmspropConfig (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRmspropConfigNative
    {
        public float Lr;
        public float Alpha;
        public float Eps;
        public float WeightDecay;
        public float Momentum;
        public byte Centered;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 16-byte C99 POD matching SynopAdagradConfig (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopAdagradConfigNative
    {
        public float Lr;
        public float LrDecay;
        public float WeightDecay;
        public float Eps;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopAdadeltaConfig (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopAdadeltaConfigNative
    {
        public float Lr;
        public float Rho;
        public float Eps;
        public float WeightDecay;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopNAdamConfig (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopNAdamConfigNative
    {
        public float Lr;
        public float Beta1;
        public float Beta2;
        public float Eps;
        public float WeightDecay;
        public float MomentumDecay;
    }

    /// <summary>Exact 20-byte C99 POD matching SynopRAdamConfig (SYNOP_STATIC_ASSERT == 20).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRAdamConfigNative
    {
        public float Lr;
        public float Beta1;
        public float Beta2;
        public float Eps;
        public float WeightDecay;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopLionConfig (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopLionConfigNative
    {
        public float Lr;
        public float Beta1;
        public float Beta2;
        public float WeightDecay;
    }

    /// <summary>Exact 20-byte C99 POD matching SynopAdafactorConfig (SYNOP_STATIC_ASSERT == 20).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopAdafactorConfigNative
    {
        public float Lr;
        public float DecayRate;
        public float Eps1;
        public float ClipThreshold;
        public float WeightDecay;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopMuonConfig (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopMuonConfigNative
    {
        public float Lr;
        public float Momentum;
        public float WeightDecay;
        public float Eps;
        public uint NsSteps;
        public byte Nesterov;
        public byte MatchRmsScale;
        public fixed byte Pad0[2];
    }

    /// <summary>Exact 32-byte C99 POD matching SynopLbfgsConfig (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopLbfgsConfigNative
    {
        public double Lr;
        public double C1Armijo;
        public double TolGrad;
        public uint HistorySize;
        public uint MaxLineSearch;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopLbfgsStepResult (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopLbfgsStepResultNative
    {
        public double Loss;
        public double GradNorm;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopFixedPointInfo (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopFixedPointInfoNative
    {
        public double Residual;
        public uint Iterations;
        public uint Pad0;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopImplicitVjpInfo (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopImplicitVjpInfoNative
    {
        public double Residual;
        public uint GmresIters;
        public uint Pad0;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopAutogradRuntimeCatalog (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopAutogradRuntimeCatalogNative
    {
        public uint ExportedSymbolCount;
        public uint OptimizerCount;
        public uint SchedulerCount;
        public uint MaxForwardDualNesting;
        public uint ForwardDualGuardBytes;
        public uint DiffLevelIdBytes;
    }

    /// <summary>
    /// Stage 3 Layer 3a P/Invoke declarations over Pure C99 `synop_c_autograd.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop-autograd` (186 C99 functions, 15 opaque handles, 17 POD structs,
    /// 5 reverse P/Invoke callback delegates) with strictly blittable signatures for Unity Mono,
    /// Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsAutograd
    {
        static NativeMethodsAutograd()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. Reverse-Mode Autograd Tape, TrackedTensor & GradStore (56 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_tracked_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tracked_id(IntPtr handle, uint* outId);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tracked_requires_grad(IntPtr handle, byte* outReq);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tracked_tensor(IntPtr handle, IntPtr* outTensor);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_grad_store_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_store_get(
            IntPtr store,
            IntPtr tracked,
            IntPtr* outGrad,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_store_get_by_id(
            IntPtr store,
            uint nodeId,
            IntPtr* outGrad,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_tape_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_leaf(
            IntPtr tape,
            IntPtr tensor,
            [MarshalAs(UnmanagedType.I1)] bool requiresGrad,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_add(
            IntPtr tape,
            IntPtr a,
            IntPtr b,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_sub(
            IntPtr tape,
            IntPtr a,
            IntPtr b,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_mul(
            IntPtr tape,
            IntPtr a,
            IntPtr b,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_div(
            IntPtr tape,
            IntPtr a,
            IntPtr b,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_scale(
            IntPtr tape,
            IntPtr x,
            float factor,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_matmul(
            IntPtr tape,
            IntPtr a,
            IntPtr b,
            [MarshalAs(UnmanagedType.I1)] bool transposeB,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_add_bias(
            IntPtr tape,
            IntPtr x,
            IntPtr bias,
            nuint axis,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_reshape(
            IntPtr tape,
            IntPtr x,
            long* dims,
            nuint rank,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_permute(
            IntPtr tape,
            IntPtr x,
            nuint* perm,
            nuint rank,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_cat(
            IntPtr tape,
            IntPtr* tensors,
            nuint count,
            nuint dim,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_stack(
            IntPtr tape,
            IntPtr* tensors,
            nuint count,
            nuint dim,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_sum_dim(
            IntPtr tape,
            IntPtr x,
            nuint dim,
            [MarshalAs(UnmanagedType.I1)] bool keepdim,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_mean_dim(
            IntPtr tape,
            IntPtr x,
            nuint dim,
            [MarshalAs(UnmanagedType.I1)] bool keepdim,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_rmsnorm(
            IntPtr tape,
            IntPtr x,
            IntPtr w,
            float eps,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_layernorm(
            IntPtr tape,
            IntPtr x,
            IntPtr gamma,
            IntPtr beta,
            float eps,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_groupnorm(
            IntPtr tape,
            IntPtr x,
            IntPtr gamma,
            IntPtr beta,
            nuint numGroups,
            float eps,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_softmax(
            IntPtr tape,
            IntPtr x,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_log_softmax(
            IntPtr tape,
            IntPtr x,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_swiglu(
            IntPtr tape,
            IntPtr gate,
            IntPtr up,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_sdpa(
            IntPtr tape,
            IntPtr q,
            IntPtr k,
            IntPtr v,
            [MarshalAs(UnmanagedType.I1)] bool isCausal,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_conv1d(
            IntPtr tape,
            IntPtr x,
            IntPtr w,
            IntPtr bias,
            nuint stride,
            nuint padding,
            nuint dilation,
            nuint groups,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_conv2d(
            IntPtr tape,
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
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_max_pool2d(
            IntPtr tape,
            IntPtr x,
            nuint kernelH,
            nuint kernelW,
            nuint strideH,
            nuint strideW,
            nuint padH,
            nuint padW,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_avg_pool2d(
            IntPtr tape,
            IntPtr x,
            nuint kernelH,
            nuint kernelW,
            nuint strideH,
            nuint strideW,
            nuint padH,
            nuint padW,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_adaptive_avg_pool2d(
            IntPtr tape,
            IntPtr x,
            nuint outH,
            nuint outW,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_lif_step(
            IntPtr tape,
            IntPtr x,
            IntPtr vPrev,
            float beta,
            float threshold,
            float surrogateAlpha,
            IntPtr* outSpikes,
            IntPtr* outVNext
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_ssm_scan(
            IntPtr tape,
            IntPtr x,
            IntPtr a,
            IntPtr bIn,
            IntPtr cOut,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_dropout(
            IntPtr tape,
            IntPtr x,
            float p,
            ulong seed,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_relu(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_gelu(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_silu(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_sigmoid(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_tanh(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_exp(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_log(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_sqrt(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_abs(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_neg(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_sin(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_cos(IntPtr tape, IntPtr x, IntPtr* outTracked);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_pow_scalar(
            IntPtr tape,
            IntPtr x,
            float p,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_clamp(
            IntPtr tape,
            IntPtr x,
            float lo,
            float hi,
            IntPtr* outTracked
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_cross_entropy_loss(
            IntPtr tape,
            IntPtr logits,
            IntPtr targets,
            SynopTapeLossNodeNative* outNode
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_nll_loss(
            IntPtr tape,
            IntPtr logProbs,
            IntPtr targets,
            [MarshalAs(UnmanagedType.I1)] bool hasIgnoreIndex,
            uint ignoreIndex,
            uint reduction,
            SynopTapeLossNodeNative* outNode
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_mse_loss(
            IntPtr tape,
            IntPtr pred,
            IntPtr target,
            SynopTapeLossNodeNative* outNode
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_l1_loss(
            IntPtr tape,
            IntPtr pred,
            IntPtr target,
            SynopTapeLossNodeNative* outNode
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_huber_loss(
            IntPtr tape,
            IntPtr pred,
            IntPtr target,
            float delta,
            SynopTapeLossNodeNative* outNode
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_smooth_l1_loss(
            IntPtr tape,
            IntPtr pred,
            IntPtr target,
            float beta,
            uint reduction,
            SynopTapeLossNodeNative* outNode
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_bce_with_logits_loss(
            IntPtr tape,
            IntPtr logits,
            IntPtr targets,
            SynopTapeLossNodeNative* outNode
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_kl_div_loss(
            IntPtr tape,
            IntPtr logProbs,
            IntPtr targetProbs,
            SynopTapeLossNodeNative* outNode
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_backward(
            IntPtr tape,
            IntPtr root,
            IntPtr gradOut,
            IntPtr* outGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_tape_backward_from_loss(
            IntPtr tape,
            uint lossId,
            IntPtr* outGrads
        );

        // ============================================================================
        // 2. ParamGroup & OptimizerStateDict (13 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_param_group_new(
            nuint* paramIndices,
            nuint count,
            float lr,
            float weightDecay,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_param_group_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_param_group_lr(IntPtr handle, float* outLr);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_param_group_weight_decay(IntPtr handle, float* outWd);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_param_group_indices(
            IntPtr handle,
            nuint* outIndices,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_state_dict_new(
            byte* optimizerTypeCstr,
            uint stepCount,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_state_dict_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_state_dict_optimizer_type(
            IntPtr handle,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_state_dict_step_count(IntPtr handle, uint* outStepCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_state_dict_tensor_count(IntPtr handle, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_state_dict_tensor_key_at(
            IntPtr handle,
            nuint index,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_state_dict_insert_tensor(
            IntPtr handle,
            byte* keyCstr,
            long* dims,
            nuint rank,
            float* values,
            nuint valuesLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_state_dict_get_tensor(
            IntPtr handle,
            byte* keyCstr,
            long* outDims,
            nuint dimsCap,
            nuint* outRank,
            float* outValues,
            nuint valuesCap,
            nuint* outValuesLen
        );

        // ============================================================================
        // 3. Complete 12-Optimizer Suite (30 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_adamw_new(
            IntPtr* paramsPtr,
            nuint paramCount,
            SynopAdamWConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_adamw_with_param_groups(
            IntPtr* paramsPtr,
            nuint paramCount,
            IntPtr* groupsPtr,
            nuint groupCount,
            SynopAdamWConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_adam_new(
            IntPtr* paramsPtr,
            nuint paramCount,
            SynopAdamConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_sgd_new(
            IntPtr* paramsPtr,
            nuint paramCount,
            SynopSgdConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_rmsprop_new(
            IntPtr* paramsPtr,
            nuint paramCount,
            SynopRmspropConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_adagrad_new(
            IntPtr* paramsPtr,
            nuint paramCount,
            SynopAdagradConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_adadelta_new(
            IntPtr* paramsPtr,
            nuint paramCount,
            SynopAdadeltaConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_nadam_new(
            IntPtr* paramsPtr,
            nuint paramCount,
            SynopNAdamConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_radam_new(
            IntPtr* paramsPtr,
            nuint paramCount,
            SynopRAdamConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_lion_new(
            IntPtr* paramsPtr,
            nuint paramCount,
            SynopLionConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_adafactor_new(
            IntPtr* paramsPtr,
            nuint paramCount,
            SynopAdafactorConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_optimizer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_optimizer_lr(IntPtr handle, float* outLr);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_optimizer_set_lr(IntPtr handle, float lr);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_optimizer_set_group_lr(
            IntPtr handle,
            nuint groupIdx,
            float lr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_optimizer_step_count(IntPtr handle, uint* outStepCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_optimizer_state_numel(IntPtr handle, nuint* outNumel);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_optimizer_step(
            IntPtr handle,
            IntPtr* paramsPtr,
            IntPtr* gradsPtr,
            nuint count
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_optimizer_step_verified(
            IntPtr handle,
            IntPtr* paramsPtr,
            IntPtr* gradsPtr,
            nuint count,
            float clipMaxNorm,
            float* outTotalNorm
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_optimizer_state_dict(IntPtr handle, IntPtr* outState);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_optimizer_load_state_dict(IntPtr handle, IntPtr state);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_muon_newton_schulz_5(
            float* g,
            nuint rows,
            nuint cols,
            nuint steps,
            float eps,
            float* outOrtho,
            nuint outCap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_muon_new(SynopMuonConfigNative* cfg, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_muon_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_muon_step_count(IntPtr handle, ulong* outStepCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_muon_step(
            IntPtr handle,
            IntPtr* paramsPtr,
            IntPtr* gradsPtr,
            nuint count
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_lbfgs_new(SynopLbfgsConfigNative* cfg, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_lbfgs_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_lbfgs_reset(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_lbfgs_step_closure(
            IntPtr handle,
            double* x,
            nuint len,
            SynopLbfgsEvalFn evalFn,
            IntPtr userData,
            SynopLbfgsStepResultNative* outResult
        );

        // ============================================================================
        // 4. clip_grad_norm_, VerifiedGrads, GradScaler & GradAccumulator (14 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_clip_grad_norm(
            IntPtr* grads,
            nuint count,
            float maxNorm,
            float* outTotalNorm
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_verify_grads(
            IntPtr* grads,
            nuint count,
            float* outTotalNorm
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_scaler_new(
            float initScale,
            float growthFactor,
            float backoffFactor,
            nuint growthInterval,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_grad_scaler_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_scaler_scale(IntPtr handle, float* outScale);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_scaler_skipped_steps(IntPtr handle, nuint* outSkipped);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_scaler_scale_grads_inplace(
            IntPtr handle,
            IntPtr* grads,
            nuint count
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_scaler_step_and_update(
            IntPtr handle,
            IntPtr opt,
            IntPtr* paramsPtr,
            IntPtr* gradsPtr,
            nuint count,
            byte* outApplied
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_accumulator_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_grad_accumulator_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_accumulator_micro_steps(IntPtr handle, nuint* outSteps);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_accumulator_tensor_count(IntPtr handle, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_accumulator_add_micro_grads(
            IntPtr handle,
            IntPtr* grads,
            nuint count
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_grad_accumulator_finish_mean(
            IntPtr handle,
            IntPtr* outGrads,
            nuint cap,
            nuint* outCount
        );

        // ============================================================================
        // 5. Complete 9-Scheduler Suite (12 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_cosine_warmup_lr(
            float baseLr,
            float minLr,
            nuint warmupSteps,
            nuint totalSteps,
            nuint step,
            float* outLr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_step_lr(
            float baseLr,
            nuint stepSize,
            float gamma,
            nuint step,
            float* outLr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_multi_step_lr(
            float baseLr,
            nuint* milestones,
            nuint milestoneCount,
            float gamma,
            nuint step,
            float* outLr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_exponential_lr(
            float baseLr,
            float gamma,
            nuint step,
            float* outLr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_linear_lr(
            float baseLr,
            float startFactor,
            float endFactor,
            nuint totalIters,
            nuint step,
            float* outLr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_polynomial_lr(
            float baseLr,
            float endLr,
            nuint totalIters,
            float power,
            nuint step,
            float* outLr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_one_cycle_lr(
            float maxLr,
            nuint totalSteps,
            float pctStart,
            float divFactor,
            float finalDivFactor,
            nuint step,
            float* outLr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_cosine_warm_restarts_lr(
            float baseLr,
            nuint t0,
            nuint tMult,
            float etaMin,
            nuint step,
            float* outLr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_reduce_lr_on_plateau_new(
            float initialLr,
            float factor,
            nuint patience,
            float minLr,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_reduce_lr_on_plateau_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_reduce_lr_on_plateau_lr(IntPtr handle, float* outLr);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_reduce_lr_on_plateau_step_metric(
            IntPtr handle,
            float metric,
            float* outLr
        );

        // ============================================================================
        // 6. Forward-Mode AD (`ForwardDualGuard`, `DualTensor`, `jvp`, `kth`, `pinn`, `hvp`) (45 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_forward_dual_guard_max_depth();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_forward_dual_guard_current_level();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_forward_dual_guard_enter(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_forward_dual_guard_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_forward_dual_guard_level(IntPtr handle, uint* outLevel);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_forward_dual_guard_parent_level(IntPtr handle, uint* outParentLevel);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_forward_dual_guard_nesting_depth(IntPtr handle, uint* outDepth);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_forward_dual_guard_make_dual(
            IntPtr guard,
            IntPtr primal,
            IntPtr tangent,
            IntPtr* outDual
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_forward_dual_guard_unpack_tangent(
            IntPtr guard,
            IntPtr dual,
            IntPtr* outTangent,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_forward_dual_guard_verify_nested_enter(
            nuint depth,
            uint* outEntered
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_constant(IntPtr primal, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_new(
            IntPtr primal,
            IntPtr tangent,
            uint level,
            IntPtr* outDual
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_dual_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_nesting_order(IntPtr handle, uint* outOrder);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_primal(IntPtr handle, IntPtr* outPrimal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_tangent(
            IntPtr handle,
            uint level,
            IntPtr* outTangent,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_add(IntPtr lhs, IntPtr rhs, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_sub(IntPtr lhs, IntPtr rhs, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_mul(IntPtr lhs, IntPtr rhs, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_div(IntPtr lhs, IntPtr rhs, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_matmul(IntPtr lhs, IntPtr rhs, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_scale(IntPtr x, float s, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_add_scalar(IntPtr x, float c, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_recip(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_sin(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_cos(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_exp(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_log(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_sqrt(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_tanh(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_sigmoid(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_silu(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_gelu(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_relu(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_softmax_last(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_sum_axis(
            IntPtr x,
            nuint dim,
            [MarshalAs(UnmanagedType.I1)] bool keepdim,
            IntPtr* outDual
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_reshape(
            IntPtr x,
            long* dims,
            nuint rank,
            IntPtr* outDual
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_transpose(
            IntPtr x,
            nuint dim0,
            nuint dim1,
            IntPtr* outDual
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_pow_u32(IntPtr x, uint expVal, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_dual_sum_all(IntPtr x, IntPtr* outDual);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_jvp(
            SynopDualFn func,
            IntPtr userData,
            IntPtr primal,
            IntPtr tangent,
            IntPtr* outPrimal,
            IntPtr* outTangent
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_kth_directional_derivative(
            SynopDualFn func,
            IntPtr userData,
            IntPtr primal,
            IntPtr direction,
            nuint order,
            IntPtr* outDeriv
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_pinn_pde_derivatives(
            SynopDualFn func,
            IntPtr userData,
            IntPtr coords,
            IntPtr direction,
            IntPtr* outU,
            IntPtr* outD1,
            IntPtr* outD2
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_hvp(
            SynopDualFn gradFn,
            IntPtr userData,
            IntPtr point,
            IntPtr vector,
            IntPtr* outHv
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_hvp_quadratic(
            IntPtr hessianMatrix,
            IntPtr point,
            IntPtr vector,
            IntPtr* outHv
        );

        // ============================================================================
        // 7. Implicit Function Theorem & Neural ODE Adjoint (9 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_ift_solver_new(
            nuint maxFwdIters,
            double fwdTol,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_ift_solver_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_ift_solve_fixed_point(
            IntPtr solver,
            IntPtr z0,
            SynopTensorUnaryFn gFn,
            IntPtr userData,
            IntPtr* outZStar,
            SynopFixedPointInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_ift_implicit_vjp_linear(
            IntPtr solver,
            IntPtr zStar,
            IntPtr dlDz,
            IntPtr jacobianZT,
            IntPtr jacobianThetaT,
            IntPtr* outGradTheta,
            SynopImplicitVjpInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_ode_adjoint_new(nuint numSteps, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_autograd_ode_adjoint_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_ode_adjoint_num_steps(IntPtr handle, nuint* outSteps);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_ode_integrate_rk4(
            IntPtr ode,
            IntPtr z0,
            float t0,
            float t1,
            SynopOdeDynamicsFn fFn,
            IntPtr userData,
            IntPtr* outZ1
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_ode_backward_adjoint(
            IntPtr ode,
            IntPtr z1,
            IntPtr dlDz1,
            long* thetaDims,
            nuint thetaRank,
            float t0,
            float t1,
            SynopOdeDynamicsFn fFn,
            SynopOdeVjpFn vjpZFn,
            SynopOdeVjpFn vjpThetaFn,
            IntPtr userData,
            IntPtr* outZ0Reconstructed,
            IntPtr* outGradZ0,
            IntPtr* outGradTheta
        );

        // ============================================================================
        // 8. Live 55-Symbol Runtime Capability Catalog (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_autograd_runtime_catalog(SynopAutogradRuntimeCatalogNative* outCatalog);
    }
}
