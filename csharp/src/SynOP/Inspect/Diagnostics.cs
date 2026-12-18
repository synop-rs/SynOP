using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Inspect
{
    // ========================================================================
    // 1. Enums, Managed Callbacks & Value DTOs for Deep Diagnostics Suite
    // ========================================================================

    /// <summary>Finite-difference stencil tags matching `SYNOP_FD_*` in `synop_c_diagnostics.h`.</summary>
    public enum FiniteDiffMethod : uint
    {
        Forward1st = 0u,
        Central2nd = 1u,
        Richardson4th = 2u,
    }

    /// <summary>Managed scalar objective callback `f: R^n -&gt; R` for `GradientChecker.CheckScalarGrad`.</summary>
    public delegate SynopStatus DiagScalarCallback(ReadOnlySpan<double> x, out double value);

    /// <summary>Managed vector linear-map callback (`JVP`, `VJP`, or `HVP`) for matrix-free diagnostics.</summary>
    public delegate SynopStatus DiagVecCallback(ReadOnlySpan<double> input, Span<double> output);

    /// <summary>Managed snapshot of `SynopJacobianSpectrumInfo` (80B C99 POD).</summary>
    public readonly struct JacobianSpectrumInfo
    {
        public readonly ulong InDim;
        public readonly ulong OutDim;
        public readonly double SigmaMax;
        public readonly double SigmaMin;
        public readonly double ConditionNumber;
        public readonly double FrobeniusNormSq;
        public readonly double FrobeniusNorm;
        public readonly double MeanSquaredGainChi1;
        public readonly double StableRank;
        public readonly double EffectiveRank;

        internal JacobianSpectrumInfo(SynopJacobianSpectrumInfoNative raw)
        {
            InDim = raw.InDim;
            OutDim = raw.OutDim;
            SigmaMax = raw.SigmaMax;
            SigmaMin = raw.SigmaMin;
            ConditionNumber = raw.ConditionNumber;
            FrobeniusNormSq = raw.FrobeniusNormSq;
            FrobeniusNorm = raw.FrobeniusNorm;
            MeanSquaredGainChi1 = raw.MeanSquaredGainChi1;
            StableRank = raw.StableRank;
            EffectiveRank = raw.EffectiveRank;
        }

        internal SynopJacobianSpectrumInfoNative ToNative()
        {
            return new SynopJacobianSpectrumInfoNative
            {
                InDim = InDim,
                OutDim = OutDim,
                SigmaMax = SigmaMax,
                SigmaMin = SigmaMin,
                ConditionNumber = ConditionNumber,
                FrobeniusNormSq = FrobeniusNormSq,
                FrobeniusNorm = FrobeniusNorm,
                MeanSquaredGainChi1 = MeanSquaredGainChi1,
                StableRank = StableRank,
                EffectiveRank = EffectiveRank,
            };
        }
    }

    /// <summary>Composite spectral report returned by `JacobianLens`.</summary>
    public readonly struct JacobianSpectrumResult
    {
        public readonly JacobianSpectrumInfo Info;
        public readonly double[] SingularValues;

        internal JacobianSpectrumResult(JacobianSpectrumInfo info, double[] singularValues)
        {
            Info = info;
            SingularValues = singularValues;
        }
    }

    /// <summary>Per-input column L2 and per-output row L2 sensitivities returned by `JacobianLens.Sensitivity`.</summary>
    public readonly struct JacobianSensitivityResult
    {
        public readonly double[] InputSensitivities;
        public readonly double[] OutputSensitivities;

        internal JacobianSensitivityResult(double[] inputSensitivities, double[] outputSensitivities)
        {
            InputSensitivities = inputSensitivities;
            OutputSensitivities = outputSensitivities;
        }
    }

    /// <summary>Managed snapshot of `SynopGradCheckInfo` (56B C99 POD).</summary>
    public readonly struct GradCheckInfo
    {
        public readonly ulong NumElements;
        public readonly ulong WorstIndex;
        public readonly ulong NonFiniteCount;
        public readonly double MaxAbsErr;
        public readonly double MaxRelErr;
        public readonly double MeanAbsErr;
        public readonly bool Passed;
        public readonly FiniteDiffMethod Method;

        internal GradCheckInfo(SynopGradCheckInfoNative raw)
        {
            NumElements = raw.NumElements;
            WorstIndex = raw.WorstIndex;
            NonFiniteCount = raw.NonFiniteCount;
            MaxAbsErr = raw.MaxAbsErr;
            MaxRelErr = raw.MaxRelErr;
            MeanAbsErr = raw.MeanAbsErr;
            Passed = raw.Passed != 0;
            Method = (FiniteDiffMethod)raw.Method;
        }

        internal SynopGradCheckInfoNative ToNative()
        {
            return new SynopGradCheckInfoNative
            {
                NumElements = NumElements,
                WorstIndex = WorstIndex,
                NonFiniteCount = NonFiniteCount,
                MaxAbsErr = MaxAbsErr,
                MaxRelErr = MaxRelErr,
                MeanAbsErr = MeanAbsErr,
                Passed = Passed ? (byte)1 : (byte)0,
                Method = (byte)Method,
            };
        }
    }

    /// <summary>Composite output returned by `GradientChecker.CheckScalarGrad`.</summary>
    public readonly struct GradCheckResult
    {
        public readonly GradCheckInfo Info;
        public readonly double[] NumericGrad;

        internal GradCheckResult(GradCheckInfo info, double[] numericGrad)
        {
            Info = info;
            NumericGrad = numericGrad;
        }
    }

    /// <summary>Managed snapshot of `SynopAdjointCheckInfo` (48B C99 POD).</summary>
    public readonly struct AdjointCheckInfo
    {
        public readonly ulong NumProbes;
        public readonly ulong WorstProbe;
        public readonly ulong NonFiniteCount;
        public readonly double MaxAbsErr;
        public readonly double MaxRelErr;
        public readonly bool Passed;

        internal AdjointCheckInfo(SynopAdjointCheckInfoNative raw)
        {
            NumProbes = raw.NumProbes;
            WorstProbe = raw.WorstProbe;
            NonFiniteCount = raw.NonFiniteCount;
            MaxAbsErr = raw.MaxAbsErr;
            MaxRelErr = raw.MaxRelErr;
            Passed = raw.Passed != 0;
        }
    }

    /// <summary>
    /// Managed snapshot of `SynopTensorNormInfo` (112B C99 POD).
    /// `SpectralNorm` and `StableRank` are `-1.0` when the input is 1D or not computed.
    /// </summary>
    public readonly struct TensorNormInfo
    {
        public readonly ulong Numel;
        public readonly ulong NanCount;
        public readonly ulong PosInfCount;
        public readonly ulong NegInfCount;
        public readonly double L1Norm;
        public readonly double L2Norm;
        public readonly double LinfNorm;
        public readonly double RmsNorm;
        public readonly double CrestFactor;
        public readonly double ZeroFraction;
        public readonly double SubnormalFraction;
        public readonly double Fp8E4m3HeadroomDb;
        public readonly double SpectralNorm;
        public readonly double StableRank;

        public bool HasSpectralNorm => SpectralNorm >= 0.0;
        public bool HasStableRank => StableRank >= 0.0;

        internal TensorNormInfo(SynopTensorNormInfoNative raw)
        {
            Numel = raw.Numel;
            NanCount = raw.NanCount;
            PosInfCount = raw.PosInfCount;
            NegInfCount = raw.NegInfCount;
            L1Norm = raw.L1Norm;
            L2Norm = raw.L2Norm;
            LinfNorm = raw.LinfNorm;
            RmsNorm = raw.RmsNorm;
            CrestFactor = raw.CrestFactor;
            ZeroFraction = raw.ZeroFraction;
            SubnormalFraction = raw.SubnormalFraction;
            Fp8E4m3HeadroomDb = raw.Fp8E4m3HeadroomDb;
            SpectralNorm = raw.SpectralNorm;
            StableRank = raw.StableRank;
        }
    }

    /// <summary>
    /// Managed snapshot of `SynopLayerHealthInfo` (64B C99 POD).
    /// Absent optional metrics (`GradL2`, `UpdateL2`, ratios, `GradNormZScore`) are `-1.0`.
    /// </summary>
    public readonly struct LayerHealthInfo
    {
        public readonly double WeightL2;
        public readonly double GradL2;
        public readonly double UpdateL2;
        public readonly double UpdateToWeightRatio;
        public readonly double GradToWeightRatio;
        public readonly double GradNormZScore;
        public readonly bool ClipSaturated;
        public readonly bool HasCritical;
        public readonly ushort FindingCount;
        public readonly uint PathId;

        internal LayerHealthInfo(SynopLayerHealthInfoNative raw)
        {
            WeightL2 = raw.WeightL2;
            GradL2 = raw.GradL2;
            UpdateL2 = raw.UpdateL2;
            UpdateToWeightRatio = raw.UpdateToWeightRatio;
            GradToWeightRatio = raw.GradToWeightRatio;
            GradNormZScore = raw.GradNormZScore;
            ClipSaturated = raw.ClipSaturated != 0;
            HasCritical = raw.HasCritical != 0;
            FindingCount = raw.FindingCount;
            PathId = raw.PathId;
        }
    }

    // ========================================================================
    // 2. Unity IL2CPP AOT-Safe Static Callback Trampolines
    // ========================================================================

    internal sealed class DiagJvpVjpBundle
    {
        internal readonly DiagVecCallback Jvp;
        internal readonly DiagVecCallback Vjp;

        internal DiagJvpVjpBundle(DiagVecCallback jvp, DiagVecCallback vjp)
        {
            Jvp = jvp;
            Vjp = vjp;
        }
    }

    internal static unsafe class DiagnosticsCallbackTrampolines
    {
        // Pinned in static readonly fields so GC never collects native reverse P/Invoke thunks.
        internal static readonly SynopDiagScalarFn Scalar = ScalarTrampoline;
        internal static readonly SynopDiagVecFn VecSingle = VecSingleTrampoline;
        internal static readonly SynopDiagVecFn BundleJvp = BundleJvpTrampoline;
        internal static readonly SynopDiagVecFn BundleVjp = BundleVjpTrampoline;
        internal static readonly SynopDiagDropFn DropGcHandle = DropGcHandleTrampoline;

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopDiagDropFn))]
#endif
        private static void DropGcHandleTrampoline(IntPtr userData)
        {
            try
            {
                if (userData != IntPtr.Zero)
                {
                    GCHandle gc = GCHandle.FromIntPtr(userData);
                    if (gc.IsAllocated)
                    {
                        gc.Free();
                    }
                }
            }
            catch
            {
                // Never allow managed exceptions to unwind across extern "C".
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopDiagScalarFn))]
#endif
        private static uint ScalarTrampoline(
            double* x,
            nuint len,
            IntPtr userData,
            double* outVal)
        {
            try
            {
                if (userData == IntPtr.Zero || outVal == null || (len > 0 && x == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                DiagScalarCallback? fn = gc.Target as DiagScalarCallback;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int n = checked((int)len);
                ReadOnlySpan<double> xSpan = n > 0 ? new ReadOnlySpan<double>(x, n) : ReadOnlySpan<double>.Empty;
                SynopStatus st = fn(xSpan, out double val);
                *outVal = val;
                return (uint)st;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopDiagVecFn))]
#endif
        private static uint VecSingleTrampoline(
            double* v,
            nuint inLen,
            IntPtr userData,
            double* outY,
            nuint outLen)
        {
            try
            {
                if (userData == IntPtr.Zero || (inLen > 0 && v == null) || (outLen > 0 && outY == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                DiagVecCallback? fn = gc.Target as DiagVecCallback;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int nIn = checked((int)inLen);
                int nOut = checked((int)outLen);
                ReadOnlySpan<double> vSpan = nIn > 0 ? new ReadOnlySpan<double>(v, nIn) : ReadOnlySpan<double>.Empty;
                Span<double> ySpan = nOut > 0 ? new Span<double>(outY, nOut) : Span<double>.Empty;
                return (uint)fn(vSpan, ySpan);
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopDiagVecFn))]
#endif
        private static uint BundleJvpTrampoline(
            double* v,
            nuint inLen,
            IntPtr userData,
            double* outY,
            nuint outLen)
        {
            try
            {
                if (userData == IntPtr.Zero || (inLen > 0 && v == null) || (outLen > 0 && outY == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                DiagJvpVjpBundle? bundle = gc.Target as DiagJvpVjpBundle;
                if (bundle == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int nIn = checked((int)inLen);
                int nOut = checked((int)outLen);
                ReadOnlySpan<double> vSpan = nIn > 0 ? new ReadOnlySpan<double>(v, nIn) : ReadOnlySpan<double>.Empty;
                Span<double> ySpan = nOut > 0 ? new Span<double>(outY, nOut) : Span<double>.Empty;
                return (uint)bundle.Jvp(vSpan, ySpan);
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopDiagVecFn))]
#endif
        private static uint BundleVjpTrampoline(
            double* v,
            nuint inLen,
            IntPtr userData,
            double* outY,
            nuint outLen)
        {
            try
            {
                if (userData == IntPtr.Zero || (inLen > 0 && v == null) || (outLen > 0 && outY == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                DiagJvpVjpBundle? bundle = gc.Target as DiagJvpVjpBundle;
                if (bundle == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int nIn = checked((int)inLen);
                int nOut = checked((int)outLen);
                ReadOnlySpan<double> vSpan = nIn > 0 ? new ReadOnlySpan<double>(v, nIn) : ReadOnlySpan<double>.Empty;
                Span<double> ySpan = nOut > 0 ? new Span<double>(outY, nOut) : Span<double>.Empty;
                return (uint)bundle.Vjp(vSpan, ySpan);
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }
    }

    // ========================================================================
    // 3. JacobianLens (Exact SVD, Matrix-Free JVP/VJP, Sensitivity Maps)
    // ========================================================================

    /// <summary>Managed wrapper over `synop_diag_jacobian_*` spectral and sensitivity analyzers.</summary>
    public static class JacobianLens
    {
        /// <summary>Computes exact cyclic Jacobi SVD spectrum of a row-major `outDim x inDim` Jacobian.</summary>
        public static unsafe SynopResult<JacobianSpectrumResult> AnalyzeExactMatrix(
            ReadOnlySpan<double> jacRowMajor,
            nuint outDim,
            nuint inDim)
        {
            if (outDim > 0 && inDim > 0 && (ulong)jacRowMajor.Length != (ulong)outDim * (ulong)inDim)
            {
                return SynopResult<JacobianSpectrumResult>.Err(
                    SynopStatus.ErrInvalidArg,
                    "jacRowMajor length must equal outDim * inDim");
            }

            nuint svCap = outDim < inDim ? outDim : inDim;
            double[] svs = svCap > 0 ? new double[checked((int)svCap)] : Array.Empty<double>();
            SynopJacobianSpectrumInfoNative rawInfo = default;
            nuint actualSvLen = 0;

            fixed (double* pJac = jacRowMajor)
            fixed (double* pSvs = svs)
            {
                uint st = NativeMethodsDiagnostics.synop_diag_jacobian_exact_matrix(
                    jacRowMajor.IsEmpty ? null : pJac,
                    outDim,
                    inDim,
                    &rawInfo,
                    svs.Length > 0 ? pSvs : null,
                    (nuint)svs.Length,
                    &actualSvLen);
                if (st != 0u)
                {
                    return SynopResult<JacobianSpectrumResult>.FromLastError(st);
                }
            }

            svs = TrimBuffer(svs, actualSvLen);
            return SynopResult<JacobianSpectrumResult>.Ok(
                new JacobianSpectrumResult(new JacobianSpectrumInfo(rawInfo), svs));
        }

        /// <summary>
        /// Computes matrix-free randomized Hutchinson + subspace-iteration Jacobian spectrum using
        /// Unity IL2CPP AOT-safe static trampolines over `jvp` and `vjp`.
        /// </summary>
        public static unsafe SynopResult<JacobianSpectrumResult> AnalyzeMatrixFree(
            nuint inDim,
            nuint outDim,
            DiagVecCallback jvp,
            DiagVecCallback vjp,
            nuint powerIters = 16,
            nuint topK = 4,
            nuint hutchinsonProbes = 32,
            ulong seed = 42UL)
        {
            if (jvp == null || vjp == null)
            {
                return SynopResult<JacobianSpectrumResult>.Err(
                    SynopStatus.ErrNullPointer,
                    "jvp and vjp callbacks must not be null");
            }

            nuint minDim = inDim < outDim ? inDim : outDim;
            nuint svCap = topK < minDim ? topK : minDim;
            double[] svs = svCap > 0 ? new double[checked((int)svCap)] : Array.Empty<double>();
            SynopJacobianSpectrumInfoNative rawInfo = default;
            nuint actualSvLen = 0;

            GCHandle gc = GCHandle.Alloc(new DiagJvpVjpBundle(jvp, vjp));
            try
            {
                fixed (double* pSvs = svs)
                {
                    uint st = NativeMethodsDiagnostics.synop_diag_jacobian_matrix_free(
                        inDim,
                        outDim,
                        powerIters,
                        topK,
                        hutchinsonProbes,
                        seed,
                        DiagnosticsCallbackTrampolines.BundleJvp,
                        DiagnosticsCallbackTrampolines.BundleVjp,
                        GCHandle.ToIntPtr(gc),
                        &rawInfo,
                        svs.Length > 0 ? pSvs : null,
                        (nuint)svs.Length,
                        &actualSvLen);
                    if (st != 0u)
                    {
                        return SynopResult<JacobianSpectrumResult>.FromLastError(st);
                    }
                }
            }
            finally
            {
                if (gc.IsAllocated)
                {
                    gc.Free();
                }
            }

            svs = TrimBuffer(svs, actualSvLen);
            return SynopResult<JacobianSpectrumResult>.Ok(
                new JacobianSpectrumResult(new JacobianSpectrumInfo(rawInfo), svs));
        }

        /// <summary>Computes per-input column L2 and per-output row L2 sensitivities of a row-major Jacobian.</summary>
        public static unsafe SynopResult<JacobianSensitivityResult> Sensitivity(
            ReadOnlySpan<double> jacRowMajor,
            nuint outDim,
            nuint inDim)
        {
            if (outDim > 0 && inDim > 0 && (ulong)jacRowMajor.Length != (ulong)outDim * (ulong)inDim)
            {
                return SynopResult<JacobianSensitivityResult>.Err(
                    SynopStatus.ErrInvalidArg,
                    "jacRowMajor length must equal outDim * inDim");
            }

            double[] inSens = inDim > 0 ? new double[checked((int)inDim)] : Array.Empty<double>();
            double[] outSens = outDim > 0 ? new double[checked((int)outDim)] : Array.Empty<double>();

            fixed (double* pJac = jacRowMajor)
            fixed (double* pIn = inSens)
            fixed (double* pOut = outSens)
            {
                uint st = NativeMethodsDiagnostics.synop_diag_jacobian_sensitivity(
                    jacRowMajor.IsEmpty ? null : pJac,
                    outDim,
                    inDim,
                    inSens.Length > 0 ? pIn : null,
                    outSens.Length > 0 ? pOut : null);
                if (st != 0u)
                {
                    return SynopResult<JacobianSensitivityResult>.FromLastError(st);
                }
            }

            return SynopResult<JacobianSensitivityResult>.Ok(new JacobianSensitivityResult(inSens, outSens));
        }

        private static double[] TrimBuffer(double[] buffer, nuint actualLen)
        {
            int n = checked((int)actualLen);
            if (n > buffer.Length)
            {
                n = buffer.Length;
            }
            if (n == buffer.Length)
            {
                return buffer;
            }
            if (n == 0)
            {
                return Array.Empty<double>();
            }
            double[] trimmed = new double[n];
            Array.Copy(buffer, trimmed, n);
            return trimmed;
        }
    }

    // ========================================================================
    // 4. GradientChecker (Scalar FD, Adjoint VJP/JVP, Hessian Symmetry)
    // ========================================================================

    /// <summary>Managed wrapper over `synop_diag_grad_check_*` gradient verification routines.</summary>
    public static class GradientChecker
    {
        /// <summary>Verifies an analytic gradient against Forward 1st, Central 2nd, or Richardson 4th finite differences.</summary>
        public static unsafe SynopResult<GradCheckResult> CheckScalarGrad(
            ReadOnlySpan<double> x,
            ReadOnlySpan<double> analyticGrad,
            DiagScalarCallback f,
            FiniteDiffMethod method = FiniteDiffMethod.Central2nd,
            double eps = 1e-5,
            double rtol = 1e-4,
            double atol = 1e-6)
        {
            if (f == null)
            {
                return SynopResult<GradCheckResult>.Err(SynopStatus.ErrNullPointer, "f callback is null");
            }
            if (x.Length != analyticGrad.Length)
            {
                return SynopResult<GradCheckResult>.Err(
                    SynopStatus.ErrInvalidArg,
                    "x and analyticGrad must have equal length");
            }

            double[] numericGrad = x.Length > 0 ? new double[x.Length] : Array.Empty<double>();
            SynopGradCheckInfoNative rawInfo = default;

            GCHandle gc = GCHandle.Alloc(f);
            try
            {
                fixed (double* pX = x)
                fixed (double* pGrad = analyticGrad)
                fixed (double* pNum = numericGrad)
                {
                    uint st = NativeMethodsDiagnostics.synop_diag_grad_check_scalar(
                        x.IsEmpty ? null : pX,
                        (nuint)x.Length,
                        analyticGrad.IsEmpty ? null : pGrad,
                        (uint)method,
                        eps,
                        rtol,
                        atol,
                        DiagnosticsCallbackTrampolines.Scalar,
                        GCHandle.ToIntPtr(gc),
                        &rawInfo,
                        numericGrad.Length > 0 ? pNum : null);
                    if (st != 0u)
                    {
                        return SynopResult<GradCheckResult>.FromLastError(st);
                    }
                }
            }
            finally
            {
                if (gc.IsAllocated)
                {
                    gc.Free();
                }
            }

            return SynopResult<GradCheckResult>.Ok(new GradCheckResult(new GradCheckInfo(rawInfo), numericGrad));
        }

        /// <summary>Verifies VJP/JVP adjoint consistency (`&lt;J v, u&gt; == &lt;v, J^T u&gt;`) via randomized probes.</summary>
        public static unsafe SynopResult<AdjointCheckInfo> CheckAdjoint(
            nuint inDim,
            nuint outDim,
            DiagVecCallback jvp,
            DiagVecCallback vjp,
            nuint numProbes = 8,
            double rtol = 1e-5,
            double atol = 1e-7,
            ulong seed = 42UL)
        {
            if (jvp == null || vjp == null)
            {
                return SynopResult<AdjointCheckInfo>.Err(
                    SynopStatus.ErrNullPointer,
                    "jvp and vjp callbacks must not be null");
            }

            SynopAdjointCheckInfoNative rawInfo = default;
            GCHandle gc = GCHandle.Alloc(new DiagJvpVjpBundle(jvp, vjp));
            try
            {
                uint st = NativeMethodsDiagnostics.synop_diag_grad_check_adjoint(
                    inDim,
                    outDim,
                    numProbes,
                    rtol,
                    atol,
                    seed,
                    DiagnosticsCallbackTrampolines.BundleJvp,
                    DiagnosticsCallbackTrampolines.BundleVjp,
                    GCHandle.ToIntPtr(gc),
                    &rawInfo);
                return st == 0u
                    ? SynopResult<AdjointCheckInfo>.Ok(new AdjointCheckInfo(rawInfo))
                    : SynopResult<AdjointCheckInfo>.FromLastError(st);
            }
            finally
            {
                if (gc.IsAllocated)
                {
                    gc.Free();
                }
            }
        }

        /// <summary>Verifies matrix-free Hessian symmetry (`&lt;u, H v&gt; == &lt;v, H u&gt;`) via randomized probes.</summary>
        public static unsafe SynopResult<AdjointCheckInfo> CheckHessianSymmetry(
            nuint dim,
            DiagVecCallback hvp,
            nuint numProbes = 8,
            double rtol = 1e-5,
            double atol = 1e-7,
            ulong seed = 42UL)
        {
            if (hvp == null)
            {
                return SynopResult<AdjointCheckInfo>.Err(SynopStatus.ErrNullPointer, "hvp callback is null");
            }

            SynopAdjointCheckInfoNative rawInfo = default;
            GCHandle gc = GCHandle.Alloc(hvp);
            try
            {
                uint st = NativeMethodsDiagnostics.synop_diag_grad_check_hessian_symmetry(
                    dim,
                    numProbes,
                    rtol,
                    atol,
                    seed,
                    DiagnosticsCallbackTrampolines.VecSingle,
                    GCHandle.ToIntPtr(gc),
                    &rawInfo);
                return st == 0u
                    ? SynopResult<AdjointCheckInfo>.Ok(new AdjointCheckInfo(rawInfo))
                    : SynopResult<AdjointCheckInfo>.FromLastError(st);
            }
            finally
            {
                if (gc.IsAllocated)
                {
                    gc.Free();
                }
            }
        }
    }

    // ========================================================================
    // 5. NormChecker (1D / 2D Tensor Norms, FP8 Headroom, Spectral Norm)
    // ========================================================================

    /// <summary>Managed wrapper over `synop_diag_tensor_norms`.</summary>
    public static class NormChecker
    {
        /// <summary>Computes exact L1/L2/Linf/RMS/crest/FP8 headroom and optional 2D spectral norm + stable rank.</summary>
        public static unsafe SynopResult<TensorNormInfo> ComputeTensorNorms(
            ReadOnlySpan<float> data,
            nuint rows = 0,
            nuint cols = 0,
            nuint powerIters = 16)
        {
            SynopTensorNormInfoNative rawInfo = default;
            fixed (float* pData = data)
            {
                uint st = NativeMethodsDiagnostics.synop_diag_tensor_norms(
                    data.IsEmpty ? null : pData,
                    (nuint)data.Length,
                    rows,
                    cols,
                    powerIters,
                    &rawInfo);
                return st == 0u
                    ? SynopResult<TensorNormInfo>.Ok(new TensorNormInfo(rawInfo))
                    : SynopResult<TensorNormInfo>.FromLastError(st);
            }
        }
    }

    // ========================================================================
    // 6. DiagnosticsSuite (Stateful Multi-Layer Observer & Exporters)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopDiagnosticsSuiteHandle`.</summary>
    public sealed class DiagnosticsSuite : IDisposable
    {
        private enum ExportFormat
        {
            Json = 0,
            Markdown = 1,
            Html = 2,
        }

        private IntPtr _handle;

        internal DiagnosticsSuite(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~DiagnosticsSuite()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsDiagnostics.synop_diag_suite_free(h);
            }
        }

        /// <summary>Allocates a new diagnostics suite for `modelName`.</summary>
        public static unsafe SynopResult<DiagnosticsSuite> Create(string modelName)
        {
            if (modelName == null)
            {
                return SynopResult<DiagnosticsSuite>.Err(SynopStatus.ErrNullPointer, "modelName is null");
            }
            int cap = Encoding.UTF8.GetByteCount(modelName) + 1;
            Span<byte> buf = cap <= 256 ? stackalloc byte[cap] : new byte[cap];
            NativeMethodsFoundation.WriteUtf8NullTerminated(modelName, buf);
            IntPtr raw = IntPtr.Zero;
            fixed (byte* pName = buf)
            {
                uint st = NativeMethodsDiagnostics.synop_diag_suite_new(pName, &raw);
                return st == 0u
                    ? SynopResult<DiagnosticsSuite>.Ok(new DiagnosticsSuite(raw))
                    : SynopResult<DiagnosticsSuite>.FromLastError(st);
            }
        }

        /// <summary>Observes a layer's weights (and optional gradients / updates) at `step`.</summary>
        public unsafe SynopResult<LayerHealthInfo> ObserveLayer(
            ulong step,
            uint pathId,
            string layerName,
            ReadOnlySpan<float> weights,
            nuint rows = 0,
            nuint cols = 0,
            ReadOnlySpan<float> grads = default,
            ReadOnlySpan<float> updates = default,
            double clipThreshold = 0.0)
        {
            if (layerName == null)
            {
                return SynopResult<LayerHealthInfo>.Err(SynopStatus.ErrNullPointer, "layerName is null");
            }
            int cap = Encoding.UTF8.GetByteCount(layerName) + 1;
            Span<byte> nameBuf = cap <= 256 ? stackalloc byte[cap] : new byte[cap];
            NativeMethodsFoundation.WriteUtf8NullTerminated(layerName, nameBuf);

            SynopLayerHealthInfoNative rawHealth = default;
            fixed (byte* pName = nameBuf)
            fixed (float* pW = weights)
            fixed (float* pG = grads)
            fixed (float* pU = updates)
            {
                uint st = NativeMethodsDiagnostics.synop_diag_suite_observe_layer(
                    _handle,
                    step,
                    pathId,
                    pName,
                    weights.IsEmpty ? null : pW,
                    (nuint)weights.Length,
                    rows,
                    cols,
                    grads.IsEmpty ? null : pG,
                    grads.IsEmpty ? 0 : (nuint)grads.Length,
                    updates.IsEmpty ? null : pU,
                    updates.IsEmpty ? 0 : (nuint)updates.Length,
                    clipThreshold,
                    &rawHealth);
                return st == 0u
                    ? SynopResult<LayerHealthInfo>.Ok(new LayerHealthInfo(rawHealth))
                    : SynopResult<LayerHealthInfo>.FromLastError(st);
            }
        }

        /// <summary>Records a Jacobian spectrum summary into the diagnostics suite snapshot.</summary>
        public unsafe SynopUnitResult RecordJacobian(
            uint pathId,
            string layerName,
            JacobianSpectrumInfo spectrum)
        {
            if (layerName == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "layerName is null"));
            }
            int cap = Encoding.UTF8.GetByteCount(layerName) + 1;
            Span<byte> nameBuf = cap <= 256 ? stackalloc byte[cap] : new byte[cap];
            NativeMethodsFoundation.WriteUtf8NullTerminated(layerName, nameBuf);

            SynopJacobianSpectrumInfoNative rawSpec = spectrum.ToNative();
            fixed (byte* pName = nameBuf)
            {
                uint st = NativeMethodsDiagnostics.synop_diag_suite_record_jacobian(
                    _handle,
                    pathId,
                    pName,
                    &rawSpec);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        /// <summary>Records a gradient check summary into the diagnostics suite snapshot.</summary>
        public unsafe SynopUnitResult RecordGradCheck(
            uint pathId,
            string name,
            GradCheckInfo gradCheck,
            double rtol = 1e-4,
            double atol = 1e-6)
        {
            if (name == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "name is null"));
            }
            int cap = Encoding.UTF8.GetByteCount(name) + 1;
            Span<byte> nameBuf = cap <= 256 ? stackalloc byte[cap] : new byte[cap];
            NativeMethodsFoundation.WriteUtf8NullTerminated(name, nameBuf);

            SynopGradCheckInfoNative rawGc = gradCheck.ToNative();
            fixed (byte* pName = nameBuf)
            {
                uint st = NativeMethodsDiagnostics.synop_diag_suite_record_grad_check(
                    _handle,
                    pathId,
                    pName,
                    &rawGc,
                    rtol,
                    atol);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        /// <summary>Exports the current suite snapshot as RFC 8259 JSON.</summary>
        public SynopResult<string> ExportJson() => ExportString(ExportFormat.Json);

        /// <summary>Exports the current suite snapshot as GitHub-Flavored Markdown.</summary>
        public SynopResult<string> ExportMarkdown() => ExportString(ExportFormat.Markdown);

        /// <summary>Exports the current suite snapshot as a self-contained SVG HTML report.</summary>
        public SynopResult<string> ExportHtml() => ExportString(ExportFormat.Html);

        /// <summary>Returns true if the current snapshot contains any `Critical` diagnostic finding.</summary>
        public unsafe SynopResult<bool> HasCritical()
        {
            byte flag = 0;
            uint st = NativeMethodsDiagnostics.synop_diag_suite_has_critical(_handle, &flag);
            return st == 0u
                ? SynopResult<bool>.Ok(flag != 0)
                : SynopResult<bool>.FromLastError(st);
        }

        private unsafe SynopResult<string> ExportString(ExportFormat format)
        {
            nuint required = 0;
            uint st = CallExportNative(format, null, 0, &required);
            if (st != 0u)
            {
                return SynopResult<string>.FromLastError(st);
            }
            if (required <= 1)
            {
                return SynopResult<string>.Ok(string.Empty);
            }

            int bufCap = checked((int)required);
            byte[] buf = new byte[bufCap];
            nuint actual = 0;
            fixed (byte* pBuf = buf)
            {
                st = CallExportNative(format, pBuf, (nuint)bufCap, &actual);
                if (st != 0u)
                {
                    return SynopResult<string>.FromLastError(st);
                }
            }

            int textLen = actual > 0 ? checked((int)actual) - 1 : 0;
            if (textLen > buf.Length)
            {
                textLen = buf.Length;
            }
            return SynopResult<string>.Ok(Encoding.UTF8.GetString(buf, 0, textLen));
        }

        private unsafe uint CallExportNative(ExportFormat format, byte* outBuf, nuint bufCap, nuint* outLen)
        {
            switch (format)
            {
                case ExportFormat.Json:
                    return NativeMethodsDiagnostics.synop_diag_suite_export_json(_handle, outBuf, bufCap, outLen);
                case ExportFormat.Markdown:
                    return NativeMethodsDiagnostics.synop_diag_suite_export_markdown(_handle, outBuf, bufCap, outLen);
                case ExportFormat.Html:
                    return NativeMethodsDiagnostics.synop_diag_suite_export_html(_handle, outBuf, bufCap, outLen);
                default:
                    return (uint)SynopStatus.ErrInvalidArg;
            }
        }
    }
}
