using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 3b: `synop-inspect` Deep Diagnostics Reverse P/Invoke Callbacks (3)
    // ============================================================================

    /// <summary>C99 callback `SynopDiagScalarFn` for scalar objective `f: R^n -&gt; R`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopDiagScalarFn(
        double* x,
        nuint len,
        IntPtr userData,
        double* outVal
    );

    /// <summary>C99 callback `SynopDiagVecFn` for vector linear maps (`JVP`, `VJP`, `HVP`).</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopDiagVecFn(
        double* v,
        nuint inLen,
        IntPtr userData,
        double* outY,
        nuint outLen
    );

    /// <summary>C99 callback `SynopDiagDropFn` for optional user-data teardown.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public delegate void SynopDiagDropFn(IntPtr userData);

    // ============================================================================
    // Layer 3b: `synop-inspect` Deep Diagnostics POD Structs (5 structs, exact ABI)
    // ============================================================================

    /// <summary>Exact 80-byte C99 POD matching SynopJacobianSpectrumInfo (SYNOP_STATIC_ASSERT == 80).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopJacobianSpectrumInfoNative
    {
        public ulong InDim;
        public ulong OutDim;
        public double SigmaMax;
        public double SigmaMin;
        public double ConditionNumber;
        public double FrobeniusNormSq;
        public double FrobeniusNorm;
        public double MeanSquaredGainChi1;
        public double StableRank;
        public double EffectiveRank;
    }

    /// <summary>Exact 56-byte C99 POD matching SynopGradCheckInfo (SYNOP_STATIC_ASSERT == 56).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopGradCheckInfoNative
    {
        public ulong NumElements;
        public ulong WorstIndex;
        public ulong NonFiniteCount;
        public double MaxAbsErr;
        public double MaxRelErr;
        public double MeanAbsErr;
        public byte Passed;
        public byte Method;
        public fixed byte Pad0[6];
    }

    /// <summary>Exact 48-byte C99 POD matching SynopAdjointCheckInfo (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopAdjointCheckInfoNative
    {
        public ulong NumProbes;
        public ulong WorstProbe;
        public ulong NonFiniteCount;
        public double MaxAbsErr;
        public double MaxRelErr;
        public byte Passed;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 112-byte C99 POD matching SynopTensorNormInfo (SYNOP_STATIC_ASSERT == 112).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopTensorNormInfoNative
    {
        public ulong Numel;
        public ulong NanCount;
        public ulong PosInfCount;
        public ulong NegInfCount;
        public double L1Norm;
        public double L2Norm;
        public double LinfNorm;
        public double RmsNorm;
        public double CrestFactor;
        public double ZeroFraction;
        public double SubnormalFraction;
        public double Fp8E4m3HeadroomDb;
        public double SpectralNorm;
        public double StableRank;
    }

    /// <summary>Exact 64-byte C99 POD matching SynopLayerHealthInfo (SYNOP_STATIC_ASSERT == 64).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopLayerHealthInfoNative
    {
        public double WeightL2;
        public double GradL2;
        public double UpdateL2;
        public double UpdateToWeightRatio;
        public double GradToWeightRatio;
        public double GradNormZScore;
        public byte ClipSaturated;
        public byte HasCritical;
        public ushort FindingCount;
        public fixed byte Pad0[4];
        public uint PathId;
        public uint Pad1;
    }

    /// <summary>
    /// Stage 3 Layer 3b P/Invoke declarations over Pure C99 `synop_c_diagnostics.h` (`libsynop_ffi`).
    /// Covers 100.0% of the Deep Diagnostics Suite (16 C99 functions, 5 POD structs, 3 callback typedefs)
    /// with strictly blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsDiagnostics
    {
        static NativeMethodsDiagnostics()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. JacobianLens (3 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_jacobian_exact_matrix(
            double* jacRowMajor,
            nuint outDim,
            nuint inDim,
            SynopJacobianSpectrumInfoNative* outInfo,
            double* outSvs,
            nuint svCap,
            nuint* outSvLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_jacobian_matrix_free(
            nuint inDim,
            nuint outDim,
            nuint powerIters,
            nuint topK,
            nuint hutchinsonProbes,
            ulong seed,
            SynopDiagVecFn jvpFn,
            SynopDiagVecFn vjpFn,
            IntPtr userData,
            SynopJacobianSpectrumInfoNative* outInfo,
            double* outSvs,
            nuint svCap,
            nuint* outSvLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_jacobian_sensitivity(
            double* jacRowMajor,
            nuint outDim,
            nuint inDim,
            double* outInSens,
            double* outOutSens
        );

        // ============================================================================
        // 2. GradientChecker (3 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_grad_check_scalar(
            double* x,
            nuint len,
            double* analyticGrad,
            uint method,
            double eps,
            double rtol,
            double atol,
            SynopDiagScalarFn fFn,
            IntPtr userData,
            SynopGradCheckInfoNative* outInfo,
            double* outNumericGrad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_grad_check_adjoint(
            nuint inDim,
            nuint outDim,
            nuint numProbes,
            double rtol,
            double atol,
            ulong seed,
            SynopDiagVecFn jvpFn,
            SynopDiagVecFn vjpFn,
            IntPtr userData,
            SynopAdjointCheckInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_grad_check_hessian_symmetry(
            nuint dim,
            nuint numProbes,
            double rtol,
            double atol,
            ulong seed,
            SynopDiagVecFn hvpFn,
            IntPtr userData,
            SynopAdjointCheckInfoNative* outInfo
        );

        // ============================================================================
        // 3. NormChecker (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_tensor_norms(
            float* data,
            nuint len,
            nuint rows,
            nuint cols,
            nuint powerIters,
            SynopTensorNormInfoNative* outInfo
        );

        // ============================================================================
        // 4. DiagnosticsSuite Lifecycle, Observation, Recording & Export (9 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_suite_new(
            byte* modelName,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_diag_suite_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_suite_observe_layer(
            IntPtr handle,
            ulong step,
            uint pathId,
            byte* layerName,
            float* weights,
            nuint wLen,
            nuint rows,
            nuint cols,
            float* grads,
            nuint gLen,
            float* updates,
            nuint uLen,
            double clipThreshold,
            SynopLayerHealthInfoNative* outHealth
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_suite_record_jacobian(
            IntPtr handle,
            uint pathId,
            byte* layerName,
            SynopJacobianSpectrumInfoNative* spec
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_suite_record_grad_check(
            IntPtr handle,
            uint pathId,
            byte* name,
            SynopGradCheckInfoNative* gc,
            double rtol,
            double atol
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_suite_export_json(
            IntPtr handle,
            byte* outBuf,
            nuint bufCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_suite_export_markdown(
            IntPtr handle,
            byte* outBuf,
            nuint bufCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_suite_export_html(
            IntPtr handle,
            byte* outBuf,
            nuint bufCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_diag_suite_has_critical(
            IntPtr handle,
            byte* outHasCritical
        );
    }
}
