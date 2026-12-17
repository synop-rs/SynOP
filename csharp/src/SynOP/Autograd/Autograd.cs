using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Autograd
{
    // ========================================================================
    // Enums & Managed Value Structs Mirroring Layer 3a `synop-autograd` PODs
    // ========================================================================

    /// <summary>Loss reduction modes matching `SYNOP_REDUCTION_*` tags.</summary>
    public enum LossReduction : uint
    {
        Mean = 0u,
        Sum = 1u,
        None = 2u,
    }

    /// <summary>Managed snapshot of `SynopTapeLossNode` (16B C99 POD).</summary>
    public readonly struct TapeLossNode
    {
        public readonly double Loss;
        public readonly uint NodeId;

        internal TapeLossNode(SynopTapeLossNodeNative raw)
        {
            Loss = raw.Loss;
            NodeId = raw.NodeId;
        }
    }

    /// <summary>Managed configuration for decoupled AdamW matching `SynopAdamWConfig` (24B C99 POD).</summary>
    public readonly struct AdamWConfig
    {
        public readonly float Lr;
        public readonly float Beta1;
        public readonly float Beta2;
        public readonly float Eps;
        public readonly float WeightDecay;
        public readonly bool Amsgrad;

        public AdamWConfig(
            float lr = 1e-3f,
            float beta1 = 0.9f,
            float beta2 = 0.999f,
            float eps = 1e-8f,
            float weightDecay = 0.01f,
            bool amsgrad = false)
        {
            Lr = lr;
            Beta1 = beta1;
            Beta2 = beta2;
            Eps = eps;
            WeightDecay = weightDecay;
            Amsgrad = amsgrad;
        }

        public static AdamWConfig Default => new AdamWConfig(1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, false);

        internal SynopAdamWConfigNative ToNative()
        {
            SynopAdamWConfigNative raw = default;
            raw.Lr = Lr;
            raw.Beta1 = Beta1;
            raw.Beta2 = Beta2;
            raw.Eps = Eps;
            raw.WeightDecay = WeightDecay;
            raw.Amsgrad = Amsgrad ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed configuration for coupled Adam matching `SynopAdamConfig` (24B C99 POD).</summary>
    public readonly struct AdamConfig
    {
        public readonly float Lr;
        public readonly float Beta1;
        public readonly float Beta2;
        public readonly float Eps;
        public readonly float WeightDecay;
        public readonly bool Amsgrad;

        public AdamConfig(
            float lr = 1e-3f,
            float beta1 = 0.9f,
            float beta2 = 0.999f,
            float eps = 1e-8f,
            float weightDecay = 0.0f,
            bool amsgrad = false)
        {
            Lr = lr;
            Beta1 = beta1;
            Beta2 = beta2;
            Eps = eps;
            WeightDecay = weightDecay;
            Amsgrad = amsgrad;
        }

        public static AdamConfig Default => new AdamConfig(1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f, false);

        internal SynopAdamConfigNative ToNative()
        {
            SynopAdamConfigNative raw = default;
            raw.Lr = Lr;
            raw.Beta1 = Beta1;
            raw.Beta2 = Beta2;
            raw.Eps = Eps;
            raw.WeightDecay = WeightDecay;
            raw.Amsgrad = Amsgrad ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed configuration for SGD matching `SynopSgdConfig` (16B C99 POD).</summary>
    public readonly struct SgdConfig
    {
        public readonly float Lr;
        public readonly float Momentum;
        public readonly float WeightDecay;
        public readonly bool Nesterov;

        public SgdConfig(
            float lr = 1e-2f,
            float momentum = 0.9f,
            float weightDecay = 0.0f,
            bool nesterov = false)
        {
            Lr = lr;
            Momentum = momentum;
            WeightDecay = weightDecay;
            Nesterov = nesterov;
        }

        public static SgdConfig Default => new SgdConfig(1e-2f, 0.9f, 0.0f, false);

        internal SynopSgdConfigNative ToNative()
        {
            SynopSgdConfigNative raw = default;
            raw.Lr = Lr;
            raw.Momentum = Momentum;
            raw.WeightDecay = WeightDecay;
            raw.Nesterov = Nesterov ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed configuration for RMSprop matching `SynopRmspropConfig` (24B C99 POD).</summary>
    public readonly struct RmspropConfig
    {
        public readonly float Lr;
        public readonly float Alpha;
        public readonly float Eps;
        public readonly float WeightDecay;
        public readonly float Momentum;
        public readonly bool Centered;

        public RmspropConfig(
            float lr = 1e-2f,
            float alpha = 0.99f,
            float eps = 1e-8f,
            float weightDecay = 0.0f,
            float momentum = 0.0f,
            bool centered = false)
        {
            Lr = lr;
            Alpha = alpha;
            Eps = eps;
            WeightDecay = weightDecay;
            Momentum = momentum;
            Centered = centered;
        }

        public static RmspropConfig Default => new RmspropConfig(1e-2f, 0.99f, 1e-8f, 0.0f, 0.0f, false);

        internal SynopRmspropConfigNative ToNative()
        {
            SynopRmspropConfigNative raw = default;
            raw.Lr = Lr;
            raw.Alpha = Alpha;
            raw.Eps = Eps;
            raw.WeightDecay = WeightDecay;
            raw.Momentum = Momentum;
            raw.Centered = Centered ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed configuration for Adagrad matching `SynopAdagradConfig` (16B C99 POD).</summary>
    public readonly struct AdagradConfig
    {
        public readonly float Lr;
        public readonly float LrDecay;
        public readonly float WeightDecay;
        public readonly float Eps;

        public AdagradConfig(
            float lr = 1e-2f,
            float lrDecay = 0.0f,
            float weightDecay = 0.0f,
            float eps = 1e-10f)
        {
            Lr = lr;
            LrDecay = lrDecay;
            WeightDecay = weightDecay;
            Eps = eps;
        }

        public static AdagradConfig Default => new AdagradConfig(1e-2f, 0.0f, 0.0f, 1e-10f);

        internal SynopAdagradConfigNative ToNative()
        {
            return new SynopAdagradConfigNative
            {
                Lr = Lr,
                LrDecay = LrDecay,
                WeightDecay = WeightDecay,
                Eps = Eps,
            };
        }
    }

    /// <summary>Managed configuration for Adadelta matching `SynopAdadeltaConfig` (16B C99 POD).</summary>
    public readonly struct AdadeltaConfig
    {
        public readonly float Lr;
        public readonly float Rho;
        public readonly float Eps;
        public readonly float WeightDecay;

        public AdadeltaConfig(
            float lr = 1.0f,
            float rho = 0.9f,
            float eps = 1e-6f,
            float weightDecay = 0.0f)
        {
            Lr = lr;
            Rho = rho;
            Eps = eps;
            WeightDecay = weightDecay;
        }

        public static AdadeltaConfig Default => new AdadeltaConfig(1.0f, 0.9f, 1e-6f, 0.0f);

        internal SynopAdadeltaConfigNative ToNative()
        {
            return new SynopAdadeltaConfigNative
            {
                Lr = Lr,
                Rho = Rho,
                Eps = Eps,
                WeightDecay = WeightDecay,
            };
        }
    }

    /// <summary>Managed configuration for NAdam matching `SynopNAdamConfig` (24B C99 POD).</summary>
    public readonly struct NAdamConfig
    {
        public readonly float Lr;
        public readonly float Beta1;
        public readonly float Beta2;
        public readonly float Eps;
        public readonly float WeightDecay;
        public readonly float MomentumDecay;

        public NAdamConfig(
            float lr = 2e-3f,
            float beta1 = 0.9f,
            float beta2 = 0.999f,
            float eps = 1e-8f,
            float weightDecay = 0.0f,
            float momentumDecay = 4e-3f)
        {
            Lr = lr;
            Beta1 = beta1;
            Beta2 = beta2;
            Eps = eps;
            WeightDecay = weightDecay;
            MomentumDecay = momentumDecay;
        }

        public static NAdamConfig Default => new NAdamConfig(2e-3f, 0.9f, 0.999f, 1e-8f, 0.0f, 4e-3f);

        internal SynopNAdamConfigNative ToNative()
        {
            return new SynopNAdamConfigNative
            {
                Lr = Lr,
                Beta1 = Beta1,
                Beta2 = Beta2,
                Eps = Eps,
                WeightDecay = WeightDecay,
                MomentumDecay = MomentumDecay,
            };
        }
    }

    /// <summary>Managed configuration for RAdam matching `SynopRAdamConfig` (20B C99 POD).</summary>
    public readonly struct RAdamConfig
    {
        public readonly float Lr;
        public readonly float Beta1;
        public readonly float Beta2;
        public readonly float Eps;
        public readonly float WeightDecay;

        public RAdamConfig(
            float lr = 1e-3f,
            float beta1 = 0.9f,
            float beta2 = 0.999f,
            float eps = 1e-8f,
            float weightDecay = 0.0f)
        {
            Lr = lr;
            Beta1 = beta1;
            Beta2 = beta2;
            Eps = eps;
            WeightDecay = weightDecay;
        }

        public static RAdamConfig Default => new RAdamConfig(1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f);

        internal SynopRAdamConfigNative ToNative()
        {
            return new SynopRAdamConfigNative
            {
                Lr = Lr,
                Beta1 = Beta1,
                Beta2 = Beta2,
                Eps = Eps,
                WeightDecay = WeightDecay,
            };
        }
    }

    /// <summary>Managed configuration for Lion matching `SynopLionConfig` (16B C99 POD).</summary>
    public readonly struct LionConfig
    {
        public readonly float Lr;
        public readonly float Beta1;
        public readonly float Beta2;
        public readonly float WeightDecay;

        public LionConfig(
            float lr = 1e-4f,
            float beta1 = 0.9f,
            float beta2 = 0.99f,
            float weightDecay = 0.0f)
        {
            Lr = lr;
            Beta1 = beta1;
            Beta2 = beta2;
            WeightDecay = weightDecay;
        }

        public static LionConfig Default => new LionConfig(1e-4f, 0.9f, 0.99f, 0.0f);

        internal SynopLionConfigNative ToNative()
        {
            return new SynopLionConfigNative
            {
                Lr = Lr,
                Beta1 = Beta1,
                Beta2 = Beta2,
                WeightDecay = WeightDecay,
            };
        }
    }

    /// <summary>Managed configuration for Adafactor matching `SynopAdafactorConfig` (20B C99 POD).</summary>
    public readonly struct AdafactorConfig
    {
        public readonly float Lr;
        public readonly float DecayRate;
        public readonly float Eps1;
        public readonly float ClipThreshold;
        public readonly float WeightDecay;

        public AdafactorConfig(
            float lr = 1e-3f,
            float decayRate = -0.8f,
            float eps1 = 1e-30f,
            float clipThreshold = 1.0f,
            float weightDecay = 0.0f)
        {
            Lr = lr;
            DecayRate = decayRate;
            Eps1 = eps1;
            ClipThreshold = clipThreshold;
            WeightDecay = weightDecay;
        }

        public static AdafactorConfig Default => new AdafactorConfig(1e-3f, -0.8f, 1e-30f, 1.0f, 0.0f);

        internal SynopAdafactorConfigNative ToNative()
        {
            return new SynopAdafactorConfigNative
            {
                Lr = Lr,
                DecayRate = DecayRate,
                Eps1 = Eps1,
                ClipThreshold = ClipThreshold,
                WeightDecay = WeightDecay,
            };
        }
    }

    /// <summary>Managed configuration for Muon matching `SynopMuonConfig` (24B C99 POD).</summary>
    public readonly struct MuonConfig
    {
        public readonly float Lr;
        public readonly float Momentum;
        public readonly float WeightDecay;
        public readonly float Eps;
        public readonly uint NsSteps;
        public readonly bool Nesterov;
        public readonly bool MatchRmsScale;

        public MuonConfig(
            float lr = 0.02f,
            float momentum = 0.95f,
            float weightDecay = 0.0f,
            float eps = 1e-7f,
            uint nsSteps = 5u,
            bool nesterov = true,
            bool matchRmsScale = true)
        {
            Lr = lr;
            Momentum = momentum;
            WeightDecay = weightDecay;
            Eps = eps;
            NsSteps = nsSteps;
            Nesterov = nesterov;
            MatchRmsScale = matchRmsScale;
        }

        public static MuonConfig Default => new MuonConfig(0.02f, 0.95f, 0.0f, 1e-7f, 5u, true, true);

        internal SynopMuonConfigNative ToNative()
        {
            SynopMuonConfigNative raw = default;
            raw.Lr = Lr;
            raw.Momentum = Momentum;
            raw.WeightDecay = WeightDecay;
            raw.Eps = Eps;
            raw.NsSteps = NsSteps;
            raw.Nesterov = Nesterov ? (byte)1 : (byte)0;
            raw.MatchRmsScale = MatchRmsScale ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed configuration for L-BFGS matching `SynopLbfgsConfig` (32B C99 POD).</summary>
    public readonly struct LbfgsConfig
    {
        public readonly double Lr;
        public readonly double C1Armijo;
        public readonly double TolGrad;
        public readonly uint HistorySize;
        public readonly uint MaxLineSearch;

        public LbfgsConfig(
            double lr = 1.0,
            double c1Armijo = 1e-4,
            double tolGrad = 1e-6,
            uint historySize = 10u,
            uint maxLineSearch = 20u)
        {
            Lr = lr;
            C1Armijo = c1Armijo;
            TolGrad = tolGrad;
            HistorySize = historySize;
            MaxLineSearch = maxLineSearch;
        }

        public static LbfgsConfig Default => new LbfgsConfig(1.0, 1e-4, 1e-6, 10u, 20u);

        internal SynopLbfgsConfigNative ToNative()
        {
            return new SynopLbfgsConfigNative
            {
                Lr = Lr,
                C1Armijo = C1Armijo,
                TolGrad = TolGrad,
                HistorySize = HistorySize,
                MaxLineSearch = MaxLineSearch,
            };
        }
    }

    /// <summary>Managed snapshot of `SynopLbfgsStepResult` (16B C99 POD).</summary>
    public readonly struct LbfgsStepResult
    {
        public readonly double Loss;
        public readonly double GradNorm;

        internal LbfgsStepResult(SynopLbfgsStepResultNative raw)
        {
            Loss = raw.Loss;
            GradNorm = raw.GradNorm;
        }
    }

    /// <summary>Managed snapshot of `SynopFixedPointInfo` (16B C99 POD).</summary>
    public readonly struct FixedPointInfo
    {
        public readonly double Residual;
        public readonly uint Iterations;

        internal FixedPointInfo(SynopFixedPointInfoNative raw)
        {
            Residual = raw.Residual;
            Iterations = raw.Iterations;
        }
    }

    /// <summary>Managed snapshot of `SynopImplicitVjpInfo` (16B C99 POD).</summary>
    public readonly struct ImplicitVjpInfo
    {
        public readonly double Residual;
        public readonly uint GmresIters;

        internal ImplicitVjpInfo(SynopImplicitVjpInfoNative raw)
        {
            Residual = raw.Residual;
            GmresIters = raw.GmresIters;
        }
    }

    /// <summary>Managed snapshot of `SynopAutogradRuntimeCatalog` (24B C99 POD).</summary>
    public readonly struct AutogradRuntimeCatalog
    {
        public readonly uint ExportedSymbolCount;
        public readonly uint OptimizerCount;
        public readonly uint SchedulerCount;
        public readonly uint MaxForwardDualNesting;
        public readonly uint ForwardDualGuardBytes;
        public readonly uint DiffLevelIdBytes;

        internal AutogradRuntimeCatalog(SynopAutogradRuntimeCatalogNative raw)
        {
            ExportedSymbolCount = raw.ExportedSymbolCount;
            OptimizerCount = raw.OptimizerCount;
            SchedulerCount = raw.SchedulerCount;
            MaxForwardDualNesting = raw.MaxForwardDualNesting;
            ForwardDualGuardBytes = raw.ForwardDualGuardBytes;
            DiffLevelIdBytes = raw.DiffLevelIdBytes;
        }
    }

    /// <summary>Composite output from `Tape.LifStep`.</summary>
    public readonly struct LifStepOutput : IDisposable
    {
        public readonly TrackedTensor Spikes;
        public readonly TrackedTensor VNext;

        internal LifStepOutput(TrackedTensor spikes, TrackedTensor vNext)
        {
            Spikes = spikes;
            VNext = vNext;
        }

        public void Dispose()
        {
            Spikes.Dispose();
            VNext.Dispose();
        }
    }

    /// <summary>Tensor entry read from `OptimizerStateDict`.</summary>
    public readonly struct StateTensorEntry
    {
        public readonly long[] Dims;
        public readonly float[] Values;

        internal StateTensorEntry(long[] dims, float[] values)
        {
            Dims = dims;
            Values = values;
        }
    }

    /// <summary>Composite output from `AutogradOps.Jvp`.</summary>
    public readonly struct JvpOutput : IDisposable
    {
        public readonly Tensor Primal;
        public readonly Tensor Tangent;

        internal JvpOutput(Tensor primal, Tensor tangent)
        {
            Primal = primal;
            Tangent = tangent;
        }

        public void Dispose()
        {
            Primal.Dispose();
            Tangent.Dispose();
        }
    }

    /// <summary>Composite output from `AutogradOps.PinnPdeDerivatives`.</summary>
    public readonly struct PinnDerivatives : IDisposable
    {
        public readonly Tensor U;
        public readonly Tensor D1;
        public readonly Tensor D2;

        internal PinnDerivatives(Tensor u, Tensor d1, Tensor d2)
        {
            U = u;
            D1 = d1;
            D2 = d2;
        }

        public void Dispose()
        {
            U.Dispose();
            D1.Dispose();
            D2.Dispose();
        }
    }

    /// <summary>Composite output from `ImplicitIftSolver.SolveFixedPoint`.</summary>
    public readonly struct FixedPointResult : IDisposable
    {
        public readonly Tensor ZStar;
        public readonly FixedPointInfo Info;

        internal FixedPointResult(Tensor zStar, FixedPointInfo info)
        {
            ZStar = zStar;
            Info = info;
        }

        public void Dispose()
        {
            ZStar.Dispose();
        }
    }

    /// <summary>Composite output from `ImplicitIftSolver.ImplicitVjpLinear`.</summary>
    public readonly struct ImplicitVjpResult : IDisposable
    {
        public readonly Tensor GradTheta;
        public readonly ImplicitVjpInfo Info;

        internal ImplicitVjpResult(Tensor gradTheta, ImplicitVjpInfo info)
        {
            GradTheta = gradTheta;
            Info = info;
        }

        public void Dispose()
        {
            GradTheta.Dispose();
        }
    }

    /// <summary>Composite output from `NeuralOdeAdjoint.BackwardAdjoint`.</summary>
    public readonly struct OdeAdjointResult : IDisposable
    {
        public readonly Tensor Z0Reconstructed;
        public readonly Tensor GradZ0;
        public readonly Tensor GradTheta;

        internal OdeAdjointResult(Tensor z0Reconstructed, Tensor gradZ0, Tensor gradTheta)
        {
            Z0Reconstructed = z0Reconstructed;
            GradZ0 = gradZ0;
            GradTheta = gradTheta;
        }

        public void Dispose()
        {
            Z0Reconstructed.Dispose();
            GradZ0.Dispose();
            GradTheta.Dispose();
        }
    }

    /// <summary>Zero-GC managed callback signature for `Lbfgs.StepClosure`.</summary>
    public delegate SynopStatus LbfgsEvalCallback(ReadOnlySpan<double> x, out double loss, Span<double> grad);

    // ========================================================================
    // Unity IL2CPP AOT-Safe Static Reverse P/Invoke Callback Trampolines
    // ========================================================================

    internal sealed class OdeAdjointCallbackBundle
    {
        internal readonly Func<Tensor, float, SynopResult<Tensor>> Dynamics;
        internal readonly Func<Tensor, Tensor, float, SynopResult<Tensor>> VjpZ;
        internal readonly Func<Tensor, Tensor, float, SynopResult<Tensor>> VjpTheta;

        internal OdeAdjointCallbackBundle(
            Func<Tensor, float, SynopResult<Tensor>> dynamics,
            Func<Tensor, Tensor, float, SynopResult<Tensor>> vjpZ,
            Func<Tensor, Tensor, float, SynopResult<Tensor>> vjpTheta)
        {
            Dynamics = dynamics;
            VjpZ = vjpZ;
            VjpTheta = vjpTheta;
        }
    }

    internal static unsafe class AutogradCallbackTrampolines
    {
        // Pinned in static readonly fields so GC never collects native reverse P/Invoke thunks.
        internal static readonly SynopDualFn Dual = DualTrampoline;
        internal static readonly SynopLbfgsEvalFn LbfgsEval = LbfgsEvalTrampoline;
        internal static readonly SynopTensorUnaryFn TensorUnary = TensorUnaryTrampoline;
        internal static readonly SynopOdeDynamicsFn OdeDynamicsSingle = OdeDynamicsSingleTrampoline;
        internal static readonly SynopOdeDynamicsFn OdeDynamicsBundle = OdeDynamicsBundleTrampoline;
        internal static readonly SynopOdeVjpFn OdeVjpZ = OdeVjpZTrampoline;
        internal static readonly SynopOdeVjpFn OdeVjpTheta = OdeVjpThetaTrampoline;

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopDualFn))]
#endif
        private static uint DualTrampoline(IntPtr dualIn, IntPtr userData, IntPtr* outDual)
        {
            try
            {
                if (userData == IntPtr.Zero || outDual == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                Func<DualTensorView, SynopResult<DualTensor>>? fn =
                    gc.Target as Func<DualTensorView, SynopResult<DualTensor>>;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                SynopResult<DualTensor> res = fn(new DualTensorView(dualIn));
                if (res.IsErr)
                {
                    return (uint)res.Error.Code;
                }
                DualTensor? outVal = res.Value;
                if (outVal == null || !outVal.IsValid)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                *outDual = outVal.ReleaseRawHandle();
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopLbfgsEvalFn))]
#endif
        private static uint LbfgsEvalTrampoline(
            double* x,
            nuint len,
            IntPtr userData,
            double* outLoss,
            double* outGrad)
        {
            try
            {
                if (userData == IntPtr.Zero || outLoss == null || (len > 0 && (x == null || outGrad == null)))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                LbfgsEvalCallback? fn = gc.Target as LbfgsEvalCallback;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int n = checked((int)len);
                ReadOnlySpan<double> xSpan = n > 0 ? new ReadOnlySpan<double>(x, n) : ReadOnlySpan<double>.Empty;
                Span<double> gradSpan = n > 0 ? new Span<double>(outGrad, n) : Span<double>.Empty;
                SynopStatus st = fn(xSpan, out double loss, gradSpan);
                *outLoss = loss;
                return (uint)st;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopTensorUnaryFn))]
#endif
        private static uint TensorUnaryTrampoline(IntPtr zRaw, IntPtr userData, IntPtr* outTensor)
        {
            try
            {
                if (userData == IntPtr.Zero || outTensor == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                Func<Tensor, SynopResult<Tensor>>? fn = gc.Target as Func<Tensor, SynopResult<Tensor>>;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                IntPtr clonedZ = IntPtr.Zero;
                uint cst = NativeMethodsCore.synop_tensor_clone(zRaw, &clonedZ);
                if (cst != 0u)
                {
                    return cst;
                }
                using (Tensor tz = new Tensor(clonedZ))
                {
                    SynopResult<Tensor> res = fn(tz);
                    if (res.IsErr)
                    {
                        return (uint)res.Error.Code;
                    }
                    Tensor? outVal = res.Value;
                    if (outVal == null || !outVal.IsValid)
                    {
                        return (uint)SynopStatus.ErrNullPointer;
                    }
                    return NativeMethodsCore.synop_tensor_clone(outVal.RawHandle, outTensor);
                }
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopOdeDynamicsFn))]
#endif
        private static uint OdeDynamicsSingleTrampoline(IntPtr zRaw, float t, IntPtr userData, IntPtr* outDz)
        {
            try
            {
                if (userData == IntPtr.Zero || outDz == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                Func<Tensor, float, SynopResult<Tensor>>? fn =
                    gc.Target as Func<Tensor, float, SynopResult<Tensor>>;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                IntPtr clonedZ = IntPtr.Zero;
                uint cst = NativeMethodsCore.synop_tensor_clone(zRaw, &clonedZ);
                if (cst != 0u)
                {
                    return cst;
                }
                using (Tensor tz = new Tensor(clonedZ))
                {
                    SynopResult<Tensor> res = fn(tz, t);
                    if (res.IsErr)
                    {
                        return (uint)res.Error.Code;
                    }
                    Tensor? outVal = res.Value;
                    if (outVal == null || !outVal.IsValid)
                    {
                        return (uint)SynopStatus.ErrNullPointer;
                    }
                    return NativeMethodsCore.synop_tensor_clone(outVal.RawHandle, outDz);
                }
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopOdeDynamicsFn))]
#endif
        private static uint OdeDynamicsBundleTrampoline(IntPtr zRaw, float t, IntPtr userData, IntPtr* outDz)
        {
            try
            {
                if (userData == IntPtr.Zero || outDz == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                OdeAdjointCallbackBundle? bundle = gc.Target as OdeAdjointCallbackBundle;
                if (bundle == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                IntPtr clonedZ = IntPtr.Zero;
                uint cst = NativeMethodsCore.synop_tensor_clone(zRaw, &clonedZ);
                if (cst != 0u)
                {
                    return cst;
                }
                using (Tensor tz = new Tensor(clonedZ))
                {
                    SynopResult<Tensor> res = bundle.Dynamics(tz, t);
                    if (res.IsErr)
                    {
                        return (uint)res.Error.Code;
                    }
                    Tensor? outVal = res.Value;
                    if (outVal == null || !outVal.IsValid)
                    {
                        return (uint)SynopStatus.ErrNullPointer;
                    }
                    return NativeMethodsCore.synop_tensor_clone(outVal.RawHandle, outDz);
                }
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopOdeVjpFn))]
#endif
        private static uint OdeVjpZTrampoline(IntPtr zRaw, IntPtr azRaw, float t, IntPtr userData, IntPtr* outVjp)
        {
            return InvokeOdeVjp(zRaw, azRaw, t, userData, outVjp, true);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopOdeVjpFn))]
#endif
        private static uint OdeVjpThetaTrampoline(IntPtr zRaw, IntPtr azRaw, float t, IntPtr userData, IntPtr* outVjp)
        {
            return InvokeOdeVjp(zRaw, azRaw, t, userData, outVjp, false);
        }

        private static uint InvokeOdeVjp(
            IntPtr zRaw,
            IntPtr azRaw,
            float t,
            IntPtr userData,
            IntPtr* outVjp,
            bool isZ)
        {
            try
            {
                if (userData == IntPtr.Zero || outVjp == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                OdeAdjointCallbackBundle? bundle = gc.Target as OdeAdjointCallbackBundle;
                if (bundle == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                IntPtr clonedZ = IntPtr.Zero;
                uint cst = NativeMethodsCore.synop_tensor_clone(zRaw, &clonedZ);
                if (cst != 0u)
                {
                    return cst;
                }
                IntPtr clonedAz = IntPtr.Zero;
                cst = NativeMethodsCore.synop_tensor_clone(azRaw, &clonedAz);
                if (cst != 0u)
                {
                    NativeMethodsCore.synop_tensor_free(clonedZ);
                    return cst;
                }
                using (Tensor tz = new Tensor(clonedZ))
                using (Tensor taz = new Tensor(clonedAz))
                {
                    Func<Tensor, Tensor, float, SynopResult<Tensor>> fn = isZ ? bundle.VjpZ : bundle.VjpTheta;
                    SynopResult<Tensor> res = fn(tz, taz, t);
                    if (res.IsErr)
                    {
                        return (uint)res.Error.Code;
                    }
                    Tensor? outVal = res.Value;
                    if (outVal == null || !outVal.IsValid)
                    {
                        return (uint)SynopStatus.ErrNullPointer;
                    }
                    return NativeMethodsCore.synop_tensor_clone(outVal.RawHandle, outVjp);
                }
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }
    }

    // ========================================================================
    // 1. Reverse-Mode Autograd (`TrackedTensor`, `GradStore`, `Tape`)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopTrackedTensorHandle`.</summary>
    public sealed class TrackedTensor : IDisposable
    {
        private IntPtr _handle;

        internal TrackedTensor(IntPtr rawHandle)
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

        ~TrackedTensor()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_tracked_free(h);
            }
        }

        public unsafe SynopResult<uint> Id()
        {
            uint id = 0u;
            uint st = NativeMethodsAutograd.synop_autograd_tracked_id(_handle, &id);
            return st == 0u ? SynopResult<uint>.Ok(id) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<bool> RequiresGrad()
        {
            byte req = 0;
            uint st = NativeMethodsAutograd.synop_autograd_tracked_requires_grad(_handle, &req);
            return st == 0u ? SynopResult<bool>.Ok(req != 0) : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Tensor()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tracked_tensor(_handle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopGradStoreHandle`.</summary>
    public sealed class GradStore : IDisposable
    {
        private IntPtr _handle;

        internal GradStore(IntPtr rawHandle)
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

        ~GradStore()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_grad_store_free(h);
            }
        }

        public unsafe SynopResult<Tensor?> Get(TrackedTensor tracked)
        {
            if (tracked == null)
            {
                return SynopResult<Tensor?>.Err(SynopStatus.ErrNullPointer, "tracked is null");
            }
            IntPtr raw = IntPtr.Zero;
            byte found = 0;
            uint st = NativeMethodsAutograd.synop_autograd_grad_store_get(_handle, tracked.RawHandle, &raw, &found);
            if (st != 0u)
            {
                return SynopResult<Tensor?>.FromLastError(st);
            }
            return SynopResult<Tensor?>.Ok(found != 0 ? new Tensor(raw) : null);
        }

        public unsafe SynopResult<Tensor?> GetById(uint nodeId)
        {
            IntPtr raw = IntPtr.Zero;
            byte found = 0;
            uint st = NativeMethodsAutograd.synop_autograd_grad_store_get_by_id(_handle, nodeId, &raw, &found);
            if (st != 0u)
            {
                return SynopResult<Tensor?>.FromLastError(st);
            }
            return SynopResult<Tensor?>.Ok(found != 0 ? new Tensor(raw) : null);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopTapeHandle`.</summary>
    public sealed class Tape : IDisposable
    {
        private IntPtr _handle;

        internal Tape(IntPtr rawHandle)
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

        ~Tape()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_tape_free(h);
            }
        }

        public static unsafe SynopResult<Tape> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_new(&raw);
            return st == 0u ? SynopResult<Tape>.Ok(new Tape(raw)) : SynopResult<Tape>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Leaf(Tensor tensor, bool requiresGrad = true)
        {
            if (tensor == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "tensor is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_leaf(_handle, tensor.RawHandle, requiresGrad, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Add(TrackedTensor a, TrackedTensor b)
        {
            if (a == null || b == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_add(_handle, a.RawHandle, b.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Sub(TrackedTensor a, TrackedTensor b)
        {
            if (a == null || b == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_sub(_handle, a.RawHandle, b.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Mul(TrackedTensor a, TrackedTensor b)
        {
            if (a == null || b == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_mul(_handle, a.RawHandle, b.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Div(TrackedTensor a, TrackedTensor b)
        {
            if (a == null || b == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_div(_handle, a.RawHandle, b.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Scale(TrackedTensor x, float factor)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_scale(_handle, x.RawHandle, factor, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> MatMul(TrackedTensor a, TrackedTensor b, bool transposeB = false)
        {
            if (a == null || b == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_matmul(_handle, a.RawHandle, b.RawHandle, transposeB, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> AddBias(TrackedTensor x, TrackedTensor bias, nuint axis)
        {
            if (x == null || bias == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_add_bias(_handle, x.RawHandle, bias.RawHandle, axis, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Reshape(TrackedTensor x, ReadOnlySpan<long> dims)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            fixed (long* pDims = dims)
            {
                uint st = NativeMethodsAutograd.synop_autograd_tape_reshape(_handle, x.RawHandle, pDims, (nuint)dims.Length, &raw);
                return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<TrackedTensor> Permute(TrackedTensor x, ReadOnlySpan<nuint> perm)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            fixed (nuint* pPerm = perm)
            {
                uint st = NativeMethodsAutograd.synop_autograd_tape_permute(_handle, x.RawHandle, pPerm, (nuint)perm.Length, &raw);
                return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<TrackedTensor> Cat(ReadOnlySpan<TrackedTensor> tensors, nuint dim)
        {
            int count = tensors.Length;
            Span<IntPtr> rawPtrs = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawPtrs[i] = tensors[i] != null ? tensors[i].RawHandle : IntPtr.Zero;
            }
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* p = rawPtrs)
            {
                uint st = NativeMethodsAutograd.synop_autograd_tape_cat(_handle, p, (nuint)count, dim, &raw);
                return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<TrackedTensor> Stack(ReadOnlySpan<TrackedTensor> tensors, nuint dim)
        {
            int count = tensors.Length;
            Span<IntPtr> rawPtrs = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawPtrs[i] = tensors[i] != null ? tensors[i].RawHandle : IntPtr.Zero;
            }
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* p = rawPtrs)
            {
                uint st = NativeMethodsAutograd.synop_autograd_tape_stack(_handle, p, (nuint)count, dim, &raw);
                return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<TrackedTensor> SumDim(TrackedTensor x, nuint dim, bool keepdim = false)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_sum_dim(_handle, x.RawHandle, dim, keepdim, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> MeanDim(TrackedTensor x, nuint dim, bool keepdim = false)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_mean_dim(_handle, x.RawHandle, dim, keepdim, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> RmsNorm(TrackedTensor x, TrackedTensor w, float eps = 1e-5f)
        {
            if (x == null || w == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_rmsnorm(_handle, x.RawHandle, w.RawHandle, eps, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> LayerNorm(TrackedTensor x, TrackedTensor gamma, TrackedTensor beta, float eps = 1e-5f)
        {
            if (x == null || gamma == null || beta == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_layernorm(_handle, x.RawHandle, gamma.RawHandle, beta.RawHandle, eps, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> GroupNorm(TrackedTensor x, TrackedTensor gamma, TrackedTensor beta, nuint numGroups, float eps = 1e-5f)
        {
            if (x == null || gamma == null || beta == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_groupnorm(_handle, x.RawHandle, gamma.RawHandle, beta.RawHandle, numGroups, eps, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Softmax(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_softmax(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> LogSoftmax(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_log_softmax(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> SwiGlu(TrackedTensor gate, TrackedTensor up)
        {
            if (gate == null || up == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_swiglu(_handle, gate.RawHandle, up.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Sdpa(TrackedTensor q, TrackedTensor k, TrackedTensor v, bool isCausal = false)
        {
            if (q == null || k == null || v == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_sdpa(_handle, q.RawHandle, k.RawHandle, v.RawHandle, isCausal, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Conv1d(
            TrackedTensor x,
            TrackedTensor w,
            TrackedTensor? bias = null,
            nuint stride = 1,
            nuint padding = 0,
            nuint dilation = 1,
            nuint groups = 1)
        {
            if (x == null || w == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_conv1d(
                _handle,
                x.RawHandle,
                w.RawHandle,
                bias != null ? bias.RawHandle : IntPtr.Zero,
                stride,
                padding,
                dilation,
                groups,
                &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Conv2d(
            TrackedTensor x,
            TrackedTensor w,
            TrackedTensor? bias = null,
            nuint strideH = 1,
            nuint strideW = 1,
            nuint padH = 0,
            nuint padW = 0,
            nuint dilH = 1,
            nuint dilW = 1,
            nuint groups = 1)
        {
            if (x == null || w == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_conv2d(
                _handle,
                x.RawHandle,
                w.RawHandle,
                bias != null ? bias.RawHandle : IntPtr.Zero,
                strideH,
                strideW,
                padH,
                padW,
                dilH,
                dilW,
                groups,
                &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> MaxPool2d(
            TrackedTensor x,
            nuint kernelH,
            nuint kernelW,
            nuint strideH,
            nuint strideW,
            nuint padH = 0,
            nuint padW = 0)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_max_pool2d(
                _handle, x.RawHandle, kernelH, kernelW, strideH, strideW, padH, padW, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> AvgPool2d(
            TrackedTensor x,
            nuint kernelH,
            nuint kernelW,
            nuint strideH,
            nuint strideW,
            nuint padH = 0,
            nuint padW = 0)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_avg_pool2d(
                _handle, x.RawHandle, kernelH, kernelW, strideH, strideW, padH, padW, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> AdaptiveAvgPool2d(TrackedTensor x, nuint outH, nuint outW)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_adaptive_avg_pool2d(_handle, x.RawHandle, outH, outW, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<LifStepOutput> LifStep(
            TrackedTensor x,
            TrackedTensor vPrev,
            float beta = 0.9f,
            float threshold = 1.0f,
            float surrogateAlpha = 2.0f)
        {
            if (x == null || vPrev == null) return SynopResult<LifStepOutput>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr sp = IntPtr.Zero;
            IntPtr vn = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_lif_step(
                _handle, x.RawHandle, vPrev.RawHandle, beta, threshold, surrogateAlpha, &sp, &vn);
            return st == 0u
                ? SynopResult<LifStepOutput>.Ok(new LifStepOutput(new TrackedTensor(sp), new TrackedTensor(vn)))
                : SynopResult<LifStepOutput>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> SsmScan(TrackedTensor x, TrackedTensor a, TrackedTensor bIn, TrackedTensor cOut)
        {
            if (x == null || a == null || bIn == null || cOut == null)
                return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_ssm_scan(
                _handle, x.RawHandle, a.RawHandle, bIn.RawHandle, cOut.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Dropout(TrackedTensor x, float p = 0.1f, ulong seed = 42UL)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_dropout(_handle, x.RawHandle, p, seed, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Relu(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_relu(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Gelu(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_gelu(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Silu(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_silu(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Sigmoid(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_sigmoid(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Tanh(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_tanh(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Exp(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_exp(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Log(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_log(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Sqrt(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_sqrt(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Abs(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_abs(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Neg(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_neg(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Sin(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_sin(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Cos(TrackedTensor x)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_cos(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> PowScalar(TrackedTensor x, float p)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_pow_scalar(_handle, x.RawHandle, p, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TrackedTensor> Clamp(TrackedTensor x, float lo, float hi)
        {
            if (x == null) return SynopResult<TrackedTensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_clamp(_handle, x.RawHandle, lo, hi, &raw);
            return st == 0u ? SynopResult<TrackedTensor>.Ok(new TrackedTensor(raw)) : SynopResult<TrackedTensor>.FromLastError(st);
        }

        public unsafe SynopResult<TapeLossNode> CrossEntropyLoss(TrackedTensor logits, Tensor targets)
        {
            if (logits == null || targets == null) return SynopResult<TapeLossNode>.Err(SynopStatus.ErrNullPointer, "operand is null");
            SynopTapeLossNodeNative raw = default;
            uint st = NativeMethodsAutograd.synop_autograd_tape_cross_entropy_loss(_handle, logits.RawHandle, targets.RawHandle, &raw);
            return st == 0u ? SynopResult<TapeLossNode>.Ok(new TapeLossNode(raw)) : SynopResult<TapeLossNode>.FromLastError(st);
        }

        public unsafe SynopResult<TapeLossNode> NllLoss(
            TrackedTensor logProbs,
            Tensor targets,
            uint? ignoreIndex = null,
            LossReduction reduction = LossReduction.Mean)
        {
            if (logProbs == null || targets == null) return SynopResult<TapeLossNode>.Err(SynopStatus.ErrNullPointer, "operand is null");
            SynopTapeLossNodeNative raw = default;
            uint st = NativeMethodsAutograd.synop_autograd_tape_nll_loss(
                _handle,
                logProbs.RawHandle,
                targets.RawHandle,
                ignoreIndex.HasValue,
                ignoreIndex ?? 0u,
                (uint)reduction,
                &raw);
            return st == 0u ? SynopResult<TapeLossNode>.Ok(new TapeLossNode(raw)) : SynopResult<TapeLossNode>.FromLastError(st);
        }

        public unsafe SynopResult<TapeLossNode> MseLoss(TrackedTensor pred, Tensor target)
        {
            if (pred == null || target == null) return SynopResult<TapeLossNode>.Err(SynopStatus.ErrNullPointer, "operand is null");
            SynopTapeLossNodeNative raw = default;
            uint st = NativeMethodsAutograd.synop_autograd_tape_mse_loss(_handle, pred.RawHandle, target.RawHandle, &raw);
            return st == 0u ? SynopResult<TapeLossNode>.Ok(new TapeLossNode(raw)) : SynopResult<TapeLossNode>.FromLastError(st);
        }

        public unsafe SynopResult<TapeLossNode> L1Loss(TrackedTensor pred, Tensor target)
        {
            if (pred == null || target == null) return SynopResult<TapeLossNode>.Err(SynopStatus.ErrNullPointer, "operand is null");
            SynopTapeLossNodeNative raw = default;
            uint st = NativeMethodsAutograd.synop_autograd_tape_l1_loss(_handle, pred.RawHandle, target.RawHandle, &raw);
            return st == 0u ? SynopResult<TapeLossNode>.Ok(new TapeLossNode(raw)) : SynopResult<TapeLossNode>.FromLastError(st);
        }

        public unsafe SynopResult<TapeLossNode> HuberLoss(TrackedTensor pred, Tensor target, float delta = 1.0f)
        {
            if (pred == null || target == null) return SynopResult<TapeLossNode>.Err(SynopStatus.ErrNullPointer, "operand is null");
            SynopTapeLossNodeNative raw = default;
            uint st = NativeMethodsAutograd.synop_autograd_tape_huber_loss(_handle, pred.RawHandle, target.RawHandle, delta, &raw);
            return st == 0u ? SynopResult<TapeLossNode>.Ok(new TapeLossNode(raw)) : SynopResult<TapeLossNode>.FromLastError(st);
        }

        public unsafe SynopResult<TapeLossNode> SmoothL1Loss(
            TrackedTensor pred,
            Tensor target,
            float beta = 1.0f,
            LossReduction reduction = LossReduction.Mean)
        {
            if (pred == null || target == null) return SynopResult<TapeLossNode>.Err(SynopStatus.ErrNullPointer, "operand is null");
            SynopTapeLossNodeNative raw = default;
            uint st = NativeMethodsAutograd.synop_autograd_tape_smooth_l1_loss(
                _handle, pred.RawHandle, target.RawHandle, beta, (uint)reduction, &raw);
            return st == 0u ? SynopResult<TapeLossNode>.Ok(new TapeLossNode(raw)) : SynopResult<TapeLossNode>.FromLastError(st);
        }

        public unsafe SynopResult<TapeLossNode> BceWithLogitsLoss(TrackedTensor logits, Tensor targets)
        {
            if (logits == null || targets == null) return SynopResult<TapeLossNode>.Err(SynopStatus.ErrNullPointer, "operand is null");
            SynopTapeLossNodeNative raw = default;
            uint st = NativeMethodsAutograd.synop_autograd_tape_bce_with_logits_loss(_handle, logits.RawHandle, targets.RawHandle, &raw);
            return st == 0u ? SynopResult<TapeLossNode>.Ok(new TapeLossNode(raw)) : SynopResult<TapeLossNode>.FromLastError(st);
        }

        public unsafe SynopResult<TapeLossNode> KlDivLoss(TrackedTensor logProbs, Tensor targetProbs)
        {
            if (logProbs == null || targetProbs == null) return SynopResult<TapeLossNode>.Err(SynopStatus.ErrNullPointer, "operand is null");
            SynopTapeLossNodeNative raw = default;
            uint st = NativeMethodsAutograd.synop_autograd_tape_kl_div_loss(_handle, logProbs.RawHandle, targetProbs.RawHandle, &raw);
            return st == 0u ? SynopResult<TapeLossNode>.Ok(new TapeLossNode(raw)) : SynopResult<TapeLossNode>.FromLastError(st);
        }

        public unsafe SynopResult<GradStore> Backward(TrackedTensor root, Tensor? gradOut = null)
        {
            if (root == null) return SynopResult<GradStore>.Err(SynopStatus.ErrNullPointer, "root is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_backward(
                _handle,
                root.RawHandle,
                gradOut != null ? gradOut.RawHandle : IntPtr.Zero,
                &raw);
            return st == 0u ? SynopResult<GradStore>.Ok(new GradStore(raw)) : SynopResult<GradStore>.FromLastError(st);
        }

        public unsafe SynopResult<GradStore> BackwardFromLoss(uint lossId)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_tape_backward_from_loss(_handle, lossId, &raw);
            return st == 0u ? SynopResult<GradStore>.Ok(new GradStore(raw)) : SynopResult<GradStore>.FromLastError(st);
        }
    }

    // ========================================================================
    // 2. ParamGroup & OptimizerStateDict
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopParamGroupHandle`.</summary>
    public sealed class ParamGroup : IDisposable
    {
        private IntPtr _handle;

        internal ParamGroup(IntPtr rawHandle)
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

        ~ParamGroup()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_param_group_free(h);
            }
        }

        public static unsafe SynopResult<ParamGroup> Create(
            ReadOnlySpan<nuint> paramIndices,
            float lr,
            float weightDecay = 0.0f)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (nuint* p = paramIndices)
            {
                uint st = NativeMethodsAutograd.synop_autograd_param_group_new(
                    p, (nuint)paramIndices.Length, lr, weightDecay, &raw);
                return st == 0u ? SynopResult<ParamGroup>.Ok(new ParamGroup(raw)) : SynopResult<ParamGroup>.FromLastError(st);
            }
        }

        public unsafe SynopResult<float> Lr()
        {
            float outLr = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_param_group_lr(_handle, &outLr);
            return st == 0u ? SynopResult<float>.Ok(outLr) : SynopResult<float>.FromLastError(st);
        }

        public unsafe SynopResult<float> WeightDecay()
        {
            float outWd = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_param_group_weight_decay(_handle, &outWd);
            return st == 0u ? SynopResult<float>.Ok(outWd) : SynopResult<float>.FromLastError(st);
        }

        public unsafe SynopResult<nuint[]> Indices()
        {
            nuint len = 0;
            uint st = NativeMethodsAutograd.synop_autograd_param_group_indices(_handle, null, 0, &len);
            if (st != 0u) return SynopResult<nuint[]>.FromLastError(st);
            int n = checked((int)len);
            if (n == 0) return SynopResult<nuint[]>.Ok(Array.Empty<nuint>());
            nuint[] result = new nuint[n];
            fixed (nuint* p = result)
            {
                nuint actual = 0;
                st = NativeMethodsAutograd.synop_autograd_param_group_indices(_handle, p, (nuint)n, &actual);
                if (st != 0u) return SynopResult<nuint[]>.FromLastError(st);
                if ((int)actual != n)
                {
                    Array.Resize(ref result, checked((int)actual));
                }
                return SynopResult<nuint[]>.Ok(result);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopOptimizerStateDictHandle`.</summary>
    public sealed class OptimizerStateDict : IDisposable
    {
        private IntPtr _handle;

        internal OptimizerStateDict(IntPtr rawHandle)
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

        ~OptimizerStateDict()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_state_dict_free(h);
            }
        }

        public static unsafe SynopResult<OptimizerStateDict> Create(string optimizerType, uint stepCount = 0u)
        {
            if (optimizerType == null)
            {
                return SynopResult<OptimizerStateDict>.Err(SynopStatus.ErrNullPointer, "optimizerType is null");
            }
            int byteCap = Encoding.UTF8.GetByteCount(optimizerType) + 1;
            Span<byte> buf = byteCap <= 256 ? stackalloc byte[byteCap] : new byte[byteCap];
            NativeMethodsFoundation.WriteUtf8NullTerminated(optimizerType, buf);
            IntPtr raw = IntPtr.Zero;
            fixed (byte* p = buf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_state_dict_new(p, stepCount, &raw);
                return st == 0u
                    ? SynopResult<OptimizerStateDict>.Ok(new OptimizerStateDict(raw))
                    : SynopResult<OptimizerStateDict>.FromLastError(st);
            }
        }

        public unsafe SynopResult<string> OptimizerType()
        {
            nuint len = 0;
            uint st = NativeMethodsAutograd.synop_autograd_state_dict_optimizer_type(_handle, null, 0, &len);
            if (st != 0u) return SynopResult<string>.FromLastError(st);
            int cap = checked((int)len) + 1;
            Span<byte> buf = cap <= 256 ? stackalloc byte[cap] : new byte[cap];
            fixed (byte* p = buf)
            {
                nuint actual = 0;
                st = NativeMethodsAutograd.synop_autograd_state_dict_optimizer_type(_handle, p, (nuint)cap, &actual);
                if (st != 0u) return SynopResult<string>.FromLastError(st);
                return SynopResult<string>.Ok(actual == 0 ? string.Empty : Encoding.UTF8.GetString(p, checked((int)actual)));
            }
        }

        public unsafe SynopResult<uint> StepCount()
        {
            uint stepCount = 0u;
            uint st = NativeMethodsAutograd.synop_autograd_state_dict_step_count(_handle, &stepCount);
            return st == 0u ? SynopResult<uint>.Ok(stepCount) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> TensorCount()
        {
            nuint count = 0;
            uint st = NativeMethodsAutograd.synop_autograd_state_dict_tensor_count(_handle, &count);
            return st == 0u ? SynopResult<nuint>.Ok(count) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<string> TensorKeyAt(nuint index)
        {
            nuint len = 0;
            uint st = NativeMethodsAutograd.synop_autograd_state_dict_tensor_key_at(_handle, index, null, 0, &len);
            if (st != 0u) return SynopResult<string>.FromLastError(st);
            int cap = checked((int)len) + 1;
            Span<byte> buf = cap <= 256 ? stackalloc byte[cap] : new byte[cap];
            fixed (byte* p = buf)
            {
                nuint actual = 0;
                st = NativeMethodsAutograd.synop_autograd_state_dict_tensor_key_at(_handle, index, p, (nuint)cap, &actual);
                if (st != 0u) return SynopResult<string>.FromLastError(st);
                return SynopResult<string>.Ok(actual == 0 ? string.Empty : Encoding.UTF8.GetString(p, checked((int)actual)));
            }
        }

        public SynopResult<string[]> TensorKeys()
        {
            SynopResult<nuint> countRes = TensorCount();
            if (countRes.IsErr) return SynopResult<string[]>.Err(countRes.Error);
            int n = checked((int)countRes.Value);
            string[] keys = new string[n];
            for (int i = 0; i < n; i++)
            {
                SynopResult<string> keyRes = TensorKeyAt((nuint)i);
                if (keyRes.IsErr) return SynopResult<string[]>.Err(keyRes.Error);
                keys[i] = keyRes.Value;
            }
            return SynopResult<string[]>.Ok(keys);
        }

        public unsafe SynopUnitResult InsertTensor(string key, ReadOnlySpan<long> dims, ReadOnlySpan<float> values)
        {
            if (key == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "key is null"));
            }
            int byteCap = Encoding.UTF8.GetByteCount(key) + 1;
            Span<byte> keyBuf = byteCap <= 256 ? stackalloc byte[byteCap] : new byte[byteCap];
            NativeMethodsFoundation.WriteUtf8NullTerminated(key, keyBuf);
            fixed (byte* pKey = keyBuf)
            fixed (long* pDims = dims)
            fixed (float* pVals = values)
            {
                uint st = NativeMethodsAutograd.synop_autograd_state_dict_insert_tensor(
                    _handle, pKey, pDims, (nuint)dims.Length, pVals, (nuint)values.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<StateTensorEntry> GetTensor(string key)
        {
            if (key == null)
            {
                return SynopResult<StateTensorEntry>.Err(SynopStatus.ErrNullPointer, "key is null");
            }
            int byteCap = Encoding.UTF8.GetByteCount(key) + 1;
            Span<byte> keyBuf = byteCap <= 256 ? stackalloc byte[byteCap] : new byte[byteCap];
            NativeMethodsFoundation.WriteUtf8NullTerminated(key, keyBuf);
            fixed (byte* pKey = keyBuf)
            {
                nuint rank = 0;
                nuint valuesLen = 0;
                uint st = NativeMethodsAutograd.synop_autograd_state_dict_get_tensor(
                    _handle, pKey, null, 0, &rank, null, 0, &valuesLen);
                if (st != 0u) return SynopResult<StateTensorEntry>.FromLastError(st);

                long[] dims = rank > 0 ? new long[checked((int)rank)] : Array.Empty<long>();
                float[] values = valuesLen > 0 ? new float[checked((int)valuesLen)] : Array.Empty<float>();
                fixed (long* pDims = dims)
                fixed (float* pVals = values)
                {
                    nuint actualRank = 0;
                    nuint actualValues = 0;
                    st = NativeMethodsAutograd.synop_autograd_state_dict_get_tensor(
                        _handle, pKey, pDims, (nuint)dims.Length, &actualRank, pVals, (nuint)values.Length, &actualValues);
                    if (st != 0u) return SynopResult<StateTensorEntry>.FromLastError(st);
                    if ((int)actualRank != dims.Length) Array.Resize(ref dims, checked((int)actualRank));
                    if ((int)actualValues != values.Length) Array.Resize(ref values, checked((int)actualValues));
                    return SynopResult<StateTensorEntry>.Ok(new StateTensorEntry(dims, values));
                }
            }
        }
    }

    // ========================================================================
    // 3. Complete 12-Optimizer Suite (`Optimizer`, `Muon`, `Lbfgs`)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopOptimizerHandle` (10 fused optimizers).</summary>
    public sealed class Optimizer : IDisposable
    {
        private IntPtr _handle;

        internal Optimizer(IntPtr rawHandle)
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

        ~Optimizer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_optimizer_free(h);
            }
        }

        public static unsafe SynopResult<Optimizer> AdamW(ReadOnlySpan<Tensor> parameters, AdamWConfig? cfg = null)
        {
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
            SynopAdamWConfigNative rawCfg = (cfg ?? AdamWConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pp = pBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_adamw_new(pp, (nuint)count, &rawCfg, &raw);
                return st == 0u ? SynopResult<Optimizer>.Ok(new Optimizer(raw)) : SynopResult<Optimizer>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Optimizer> AdamWWithParamGroups(
            ReadOnlySpan<Tensor> parameters,
            ReadOnlySpan<ParamGroup> groups,
            AdamWConfig? cfg = null)
        {
            int pCount = parameters.Length;
            int gCount = groups.Length;
            Span<IntPtr> pBuf = pCount <= 64 ? stackalloc IntPtr[pCount] : new IntPtr[pCount];
            Span<IntPtr> gBuf = gCount <= 64 ? stackalloc IntPtr[gCount] : new IntPtr[gCount];
            for (int i = 0; i < pCount; i++) pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
            for (int i = 0; i < gCount; i++) gBuf[i] = groups[i] != null ? groups[i].RawHandle : IntPtr.Zero;
            SynopAdamWConfigNative rawCfg = (cfg ?? AdamWConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pp = pBuf)
            fixed (IntPtr* gp = gBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_adamw_with_param_groups(
                    pp, (nuint)pCount, gp, (nuint)gCount, &rawCfg, &raw);
                return st == 0u ? SynopResult<Optimizer>.Ok(new Optimizer(raw)) : SynopResult<Optimizer>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Optimizer> Adam(ReadOnlySpan<Tensor> parameters, AdamConfig? cfg = null)
        {
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
            SynopAdamConfigNative rawCfg = (cfg ?? AdamConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pp = pBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_adam_new(pp, (nuint)count, &rawCfg, &raw);
                return st == 0u ? SynopResult<Optimizer>.Ok(new Optimizer(raw)) : SynopResult<Optimizer>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Optimizer> Sgd(ReadOnlySpan<Tensor> parameters, SgdConfig? cfg = null)
        {
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
            SynopSgdConfigNative rawCfg = (cfg ?? SgdConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pp = pBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_sgd_new(pp, (nuint)count, &rawCfg, &raw);
                return st == 0u ? SynopResult<Optimizer>.Ok(new Optimizer(raw)) : SynopResult<Optimizer>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Optimizer> Rmsprop(ReadOnlySpan<Tensor> parameters, RmspropConfig? cfg = null)
        {
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
            SynopRmspropConfigNative rawCfg = (cfg ?? RmspropConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pp = pBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_rmsprop_new(pp, (nuint)count, &rawCfg, &raw);
                return st == 0u ? SynopResult<Optimizer>.Ok(new Optimizer(raw)) : SynopResult<Optimizer>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Optimizer> Adagrad(ReadOnlySpan<Tensor> parameters, AdagradConfig? cfg = null)
        {
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
            SynopAdagradConfigNative rawCfg = (cfg ?? AdagradConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pp = pBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_adagrad_new(pp, (nuint)count, &rawCfg, &raw);
                return st == 0u ? SynopResult<Optimizer>.Ok(new Optimizer(raw)) : SynopResult<Optimizer>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Optimizer> Adadelta(ReadOnlySpan<Tensor> parameters, AdadeltaConfig? cfg = null)
        {
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
            SynopAdadeltaConfigNative rawCfg = (cfg ?? AdadeltaConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pp = pBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_adadelta_new(pp, (nuint)count, &rawCfg, &raw);
                return st == 0u ? SynopResult<Optimizer>.Ok(new Optimizer(raw)) : SynopResult<Optimizer>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Optimizer> NAdam(ReadOnlySpan<Tensor> parameters, NAdamConfig? cfg = null)
        {
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
            SynopNAdamConfigNative rawCfg = (cfg ?? NAdamConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pp = pBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_nadam_new(pp, (nuint)count, &rawCfg, &raw);
                return st == 0u ? SynopResult<Optimizer>.Ok(new Optimizer(raw)) : SynopResult<Optimizer>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Optimizer> RAdam(ReadOnlySpan<Tensor> parameters, RAdamConfig? cfg = null)
        {
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
            SynopRAdamConfigNative rawCfg = (cfg ?? RAdamConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pp = pBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_radam_new(pp, (nuint)count, &rawCfg, &raw);
                return st == 0u ? SynopResult<Optimizer>.Ok(new Optimizer(raw)) : SynopResult<Optimizer>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Optimizer> Lion(ReadOnlySpan<Tensor> parameters, LionConfig? cfg = null)
        {
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
            SynopLionConfigNative rawCfg = (cfg ?? LionConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pp = pBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_lion_new(pp, (nuint)count, &rawCfg, &raw);
                return st == 0u ? SynopResult<Optimizer>.Ok(new Optimizer(raw)) : SynopResult<Optimizer>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Optimizer> Adafactor(ReadOnlySpan<Tensor> parameters, AdafactorConfig? cfg = null)
        {
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
            SynopAdafactorConfigNative rawCfg = (cfg ?? AdafactorConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pp = pBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_adafactor_new(pp, (nuint)count, &rawCfg, &raw);
                return st == 0u ? SynopResult<Optimizer>.Ok(new Optimizer(raw)) : SynopResult<Optimizer>.FromLastError(st);
            }
        }

        public unsafe SynopResult<float> Lr()
        {
            float outLr = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_optimizer_lr(_handle, &outLr);
            return st == 0u ? SynopResult<float>.Ok(outLr) : SynopResult<float>.FromLastError(st);
        }

        public SynopUnitResult SetLr(float lr)
        {
            uint st = NativeMethodsAutograd.synop_autograd_optimizer_set_lr(_handle, lr);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult SetGroupLr(nuint groupIdx, float lr)
        {
            uint st = NativeMethodsAutograd.synop_autograd_optimizer_set_group_lr(_handle, groupIdx, lr);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<uint> StepCount()
        {
            uint count = 0u;
            uint st = NativeMethodsAutograd.synop_autograd_optimizer_step_count(_handle, &count);
            return st == 0u ? SynopResult<uint>.Ok(count) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> StateNumel()
        {
            nuint numel = 0;
            uint st = NativeMethodsAutograd.synop_autograd_optimizer_state_numel(_handle, &numel);
            return st == 0u ? SynopResult<nuint>.Ok(numel) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopUnitResult Step(ReadOnlySpan<Tensor> parameters, ReadOnlySpan<Tensor> grads)
        {
            if (parameters.Length != grads.Length)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "params and grads length mismatch"));
            }
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            Span<IntPtr> gBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
                gBuf[i] = grads[i] != null ? grads[i].RawHandle : IntPtr.Zero;
            }
            fixed (IntPtr* pp = pBuf)
            fixed (IntPtr* gp = gBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_optimizer_step(_handle, pp, gp, (nuint)count);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<float> StepVerified(
            ReadOnlySpan<Tensor> parameters,
            ReadOnlySpan<Tensor> grads,
            float clipMaxNorm = 0.0f)
        {
            if (parameters.Length != grads.Length)
            {
                return SynopResult<float>.Err(SynopStatus.ErrInvalidArg, "params and grads length mismatch");
            }
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            Span<IntPtr> gBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
                gBuf[i] = grads[i] != null ? grads[i].RawHandle : IntPtr.Zero;
            }
            float totalNorm = 0f;
            fixed (IntPtr* pp = pBuf)
            fixed (IntPtr* gp = gBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_optimizer_step_verified(
                    _handle, pp, gp, (nuint)count, clipMaxNorm, &totalNorm);
                return st == 0u ? SynopResult<float>.Ok(totalNorm) : SynopResult<float>.FromLastError(st);
            }
        }

        public unsafe SynopResult<OptimizerStateDict> StateDict()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_optimizer_state_dict(_handle, &raw);
            return st == 0u
                ? SynopResult<OptimizerStateDict>.Ok(new OptimizerStateDict(raw))
                : SynopResult<OptimizerStateDict>.FromLastError(st);
        }

        public SynopUnitResult LoadStateDict(OptimizerStateDict state)
        {
            if (state == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "state is null"));
            }
            uint st = NativeMethodsAutograd.synop_autograd_optimizer_load_state_dict(_handle, state.RawHandle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopMuonHandle`.</summary>
    public sealed class Muon : IDisposable
    {
        private IntPtr _handle;

        internal Muon(IntPtr rawHandle)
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

        ~Muon()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_muon_free(h);
            }
        }

        public static unsafe SynopResult<Muon> Create(MuonConfig? cfg = null)
        {
            SynopMuonConfigNative rawCfg = (cfg ?? MuonConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_muon_new(&rawCfg, &raw);
            return st == 0u ? SynopResult<Muon>.Ok(new Muon(raw)) : SynopResult<Muon>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> StepCount()
        {
            ulong count = 0UL;
            uint st = NativeMethodsAutograd.synop_autograd_muon_step_count(_handle, &count);
            return st == 0u ? SynopResult<ulong>.Ok(count) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopUnitResult Step(ReadOnlySpan<Tensor> parameters, ReadOnlySpan<Tensor> grads)
        {
            if (parameters.Length != grads.Length)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "params and grads length mismatch"));
            }
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            Span<IntPtr> gBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
                gBuf[i] = grads[i] != null ? grads[i].RawHandle : IntPtr.Zero;
            }
            fixed (IntPtr* pp = pBuf)
            fixed (IntPtr* gp = gBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_muon_step(_handle, pp, gp, (nuint)count);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopLbfgsHandle`.</summary>
    public sealed class Lbfgs : IDisposable
    {
        private IntPtr _handle;

        internal Lbfgs(IntPtr rawHandle)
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

        ~Lbfgs()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_lbfgs_free(h);
            }
        }

        public static unsafe SynopResult<Lbfgs> Create(LbfgsConfig? cfg = null)
        {
            SynopLbfgsConfigNative rawCfg = (cfg ?? LbfgsConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_lbfgs_new(&rawCfg, &raw);
            return st == 0u ? SynopResult<Lbfgs>.Ok(new Lbfgs(raw)) : SynopResult<Lbfgs>.FromLastError(st);
        }

        public SynopUnitResult ClearHistory()
        {
            uint st = NativeMethodsAutograd.synop_autograd_lbfgs_reset(_handle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        /// <summary>
        /// Runs one Armijo backtracking L-BFGS step in-place on `x` using an IL2CPP AOT-safe static trampoline.
        /// </summary>
        public unsafe SynopResult<LbfgsStepResult> StepClosure(Span<double> x, LbfgsEvalCallback evalFn)
        {
            if (evalFn == null)
            {
                return SynopResult<LbfgsStepResult>.Err(SynopStatus.ErrNullPointer, "evalFn is null");
            }
            GCHandle gc = GCHandle.Alloc(evalFn);
            try
            {
                SynopLbfgsStepResultNative rawRes = default;
                fixed (double* px = x)
                {
                    uint st = NativeMethodsAutograd.synop_autograd_lbfgs_step_closure(
                        _handle,
                        px,
                        (nuint)x.Length,
                        AutogradCallbackTrampolines.LbfgsEval,
                        GCHandle.ToIntPtr(gc),
                        &rawRes);
                    return st == 0u
                        ? SynopResult<LbfgsStepResult>.Ok(new LbfgsStepResult(rawRes))
                        : SynopResult<LbfgsStepResult>.FromLastError(st);
                }
            }
            finally
            {
                gc.Free();
            }
        }
    }

    // ========================================================================
    // 4. GradScaler & GradAccumulator
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopGradScalerHandle`.</summary>
    public sealed class GradScaler : IDisposable
    {
        private IntPtr _handle;

        internal GradScaler(IntPtr rawHandle)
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

        ~GradScaler()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_grad_scaler_free(h);
            }
        }

        public static unsafe SynopResult<GradScaler> Create(
            float initScale = 65536.0f,
            float growthFactor = 2.0f,
            float backoffFactor = 0.5f,
            nuint growthInterval = 2000)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_grad_scaler_new(
                initScale, growthFactor, backoffFactor, growthInterval, &raw);
            return st == 0u ? SynopResult<GradScaler>.Ok(new GradScaler(raw)) : SynopResult<GradScaler>.FromLastError(st);
        }

        public unsafe SynopResult<float> Scale()
        {
            float s = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_grad_scaler_scale(_handle, &s);
            return st == 0u ? SynopResult<float>.Ok(s) : SynopResult<float>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> SkippedSteps()
        {
            nuint skipped = 0;
            uint st = NativeMethodsAutograd.synop_autograd_grad_scaler_skipped_steps(_handle, &skipped);
            return st == 0u ? SynopResult<nuint>.Ok(skipped) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopUnitResult ScaleGradsInplace(ReadOnlySpan<Tensor> grads)
        {
            int count = grads.Length;
            Span<IntPtr> gBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) gBuf[i] = grads[i] != null ? grads[i].RawHandle : IntPtr.Zero;
            fixed (IntPtr* gp = gBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_grad_scaler_scale_grads_inplace(_handle, gp, (nuint)count);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<bool> StepAndUpdate(
            Optimizer opt,
            ReadOnlySpan<Tensor> parameters,
            ReadOnlySpan<Tensor> grads)
        {
            if (opt == null) return SynopResult<bool>.Err(SynopStatus.ErrNullPointer, "opt is null");
            if (parameters.Length != grads.Length)
            {
                return SynopResult<bool>.Err(SynopStatus.ErrInvalidArg, "params and grads length mismatch");
            }
            int count = parameters.Length;
            Span<IntPtr> pBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            Span<IntPtr> gBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                pBuf[i] = parameters[i] != null ? parameters[i].RawHandle : IntPtr.Zero;
                gBuf[i] = grads[i] != null ? grads[i].RawHandle : IntPtr.Zero;
            }
            byte applied = 0;
            fixed (IntPtr* pp = pBuf)
            fixed (IntPtr* gp = gBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_grad_scaler_step_and_update(
                    _handle, opt.RawHandle, pp, gp, (nuint)count, &applied);
                return st == 0u ? SynopResult<bool>.Ok(applied != 0) : SynopResult<bool>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopGradAccumulatorHandle`.</summary>
    public sealed class GradAccumulator : IDisposable
    {
        private IntPtr _handle;

        internal GradAccumulator(IntPtr rawHandle)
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

        ~GradAccumulator()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_grad_accumulator_free(h);
            }
        }

        public static unsafe SynopResult<GradAccumulator> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_grad_accumulator_new(&raw);
            return st == 0u
                ? SynopResult<GradAccumulator>.Ok(new GradAccumulator(raw))
                : SynopResult<GradAccumulator>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> MicroSteps()
        {
            nuint steps = 0;
            uint st = NativeMethodsAutograd.synop_autograd_grad_accumulator_micro_steps(_handle, &steps);
            return st == 0u ? SynopResult<nuint>.Ok(steps) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> TensorCount()
        {
            nuint count = 0;
            uint st = NativeMethodsAutograd.synop_autograd_grad_accumulator_tensor_count(_handle, &count);
            return st == 0u ? SynopResult<nuint>.Ok(count) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopUnitResult AddMicroGrads(ReadOnlySpan<Tensor> grads)
        {
            int count = grads.Length;
            Span<IntPtr> gBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) gBuf[i] = grads[i] != null ? grads[i].RawHandle : IntPtr.Zero;
            fixed (IntPtr* gp = gBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_grad_accumulator_add_micro_grads(_handle, gp, (nuint)count);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor[]> FinishMean()
        {
            SynopResult<nuint> countRes = TensorCount();
            if (countRes.IsErr) return SynopResult<Tensor[]>.Err(countRes.Error);
            int cap = checked((int)countRes.Value);
            IntPtr[] rawOut = cap > 0 ? new IntPtr[cap] : Array.Empty<IntPtr>();
            nuint actual = 0;
            fixed (IntPtr* pOut = rawOut)
            {
                uint st = NativeMethodsAutograd.synop_autograd_grad_accumulator_finish_mean(
                    _handle, pOut, (nuint)cap, &actual);
                if (st != 0u) return SynopResult<Tensor[]>.FromLastError(st);
            }
            int n = checked((int)actual);
            Tensor[] result = new Tensor[n];
            for (int i = 0; i < n; i++)
            {
                result[i] = new Tensor(rawOut[i]);
            }
            return SynopResult<Tensor[]>.Ok(result);
        }
    }

    // ========================================================================
    // 5. Stateful Scheduler (`ReduceLROnPlateau`)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopReduceLrOnPlateauHandle`.</summary>
    public sealed class ReduceLROnPlateau : IDisposable
    {
        private IntPtr _handle;

        internal ReduceLROnPlateau(IntPtr rawHandle)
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

        ~ReduceLROnPlateau()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_reduce_lr_on_plateau_free(h);
            }
        }

        public static unsafe SynopResult<ReduceLROnPlateau> Create(
            float initialLr,
            float factor = 0.1f,
            nuint patience = 10,
            float minLr = 0.0f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_reduce_lr_on_plateau_new(
                initialLr, factor, patience, minLr, &raw);
            return st == 0u
                ? SynopResult<ReduceLROnPlateau>.Ok(new ReduceLROnPlateau(raw))
                : SynopResult<ReduceLROnPlateau>.FromLastError(st);
        }

        public unsafe SynopResult<float> Lr()
        {
            float outLr = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_reduce_lr_on_plateau_lr(_handle, &outLr);
            return st == 0u ? SynopResult<float>.Ok(outLr) : SynopResult<float>.FromLastError(st);
        }

        public unsafe SynopResult<float> StepMetric(float metric)
        {
            float outLr = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_reduce_lr_on_plateau_step_metric(_handle, metric, &outLr);
            return st == 0u ? SynopResult<float>.Ok(outLr) : SynopResult<float>.FromLastError(st);
        }
    }

    // ========================================================================
    // 6. Forward-Mode AD (`DualTensorView`, `DualTensor`, `ForwardDualGuard`)
    // ========================================================================

    /// <summary>
    /// Non-owning 8-byte borrowed view of a `SynopDualTensorHandle` (used inside AOT-safe JVP/HVP/PINN callbacks).
    /// Mirrors C++20 `synop::autograd::DualTensorRef`.
    /// </summary>
    public readonly struct DualTensorView
    {
        private readonly IntPtr _handle;

        internal DualTensorView(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public unsafe SynopResult<uint> NestingOrder()
        {
            uint order = 0u;
            uint st = NativeMethodsAutograd.synop_autograd_dual_nesting_order(_handle, &order);
            return st == 0u ? SynopResult<uint>.Ok(order) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Primal()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_primal(_handle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor?> Tangent(uint level = 1u)
        {
            IntPtr raw = IntPtr.Zero;
            byte found = 0;
            uint st = NativeMethodsAutograd.synop_autograd_dual_tangent(_handle, level, &raw, &found);
            if (st != 0u) return SynopResult<Tensor?>.FromLastError(st);
            return SynopResult<Tensor?>.Ok(found != 0 ? new Tensor(raw) : null);
        }

        public unsafe SynopResult<DualTensor> Add(DualTensorView rhs)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_add(_handle, rhs._handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Sub(DualTensorView rhs)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_sub(_handle, rhs._handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Mul(DualTensorView rhs)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_mul(_handle, rhs._handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Div(DualTensorView rhs)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_div(_handle, rhs._handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> MatMul(DualTensorView rhs)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_matmul(_handle, rhs._handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Scale(float s)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_scale(_handle, s, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> AddScalar(float c)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_add_scalar(_handle, c, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Recip()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_recip(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Sin()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_sin(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Cos()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_cos(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Exp()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_exp(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Log()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_log(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Sqrt()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_sqrt(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Tanh()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_tanh(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Sigmoid()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_sigmoid(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Silu()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_silu(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Gelu()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_gelu(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Relu()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_relu(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> SoftmaxLast()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_softmax_last(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> SumAxis(nuint dim, bool keepdim = false)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_sum_axis(_handle, dim, keepdim, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> Reshape(ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (long* p = dims)
            {
                uint st = NativeMethodsAutograd.synop_autograd_dual_reshape(_handle, p, (nuint)dims.Length, &raw);
                return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<DualTensor> Transpose(nuint dim0, nuint dim1)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_transpose(_handle, dim0, dim1, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> PowU32(uint expVal)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_pow_u32(_handle, expVal, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> SumAll()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_sum_all(_handle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopDualTensorHandle`.</summary>
    public sealed class DualTensor : IDisposable
    {
        private IntPtr _handle;

        internal DualTensor(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;
        public DualTensorView View => new DualTensorView(_handle);

        public static implicit operator DualTensorView(DualTensor dual)
        {
            return dual != null ? dual.View : default;
        }

        internal IntPtr ReleaseRawHandle()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            GC.SuppressFinalize(this);
            return h;
        }

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~DualTensor()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_dual_free(h);
            }
        }

        public static unsafe SynopResult<DualTensor> Constant(Tensor primal)
        {
            if (primal == null) return SynopResult<DualTensor>.Err(SynopStatus.ErrNullPointer, "primal is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_constant(primal.RawHandle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public static unsafe SynopResult<DualTensor> Create(Tensor primal, Tensor tangent, uint level = 1u)
        {
            if (primal == null || tangent == null)
                return SynopResult<DualTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_dual_new(primal.RawHandle, tangent.RawHandle, level, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public SynopResult<uint> NestingOrder() => View.NestingOrder();
        public SynopResult<Tensor> Primal() => View.Primal();
        public SynopResult<Tensor?> Tangent(uint level = 1u) => View.Tangent(level);
        public SynopResult<DualTensor> Add(DualTensorView rhs) => View.Add(rhs);
        public SynopResult<DualTensor> Sub(DualTensorView rhs) => View.Sub(rhs);
        public SynopResult<DualTensor> Mul(DualTensorView rhs) => View.Mul(rhs);
        public SynopResult<DualTensor> Div(DualTensorView rhs) => View.Div(rhs);
        public SynopResult<DualTensor> MatMul(DualTensorView rhs) => View.MatMul(rhs);
        public SynopResult<DualTensor> Scale(float s) => View.Scale(s);
        public SynopResult<DualTensor> AddScalar(float c) => View.AddScalar(c);
        public SynopResult<DualTensor> Recip() => View.Recip();
        public SynopResult<DualTensor> Sin() => View.Sin();
        public SynopResult<DualTensor> Cos() => View.Cos();
        public SynopResult<DualTensor> Exp() => View.Exp();
        public SynopResult<DualTensor> Log() => View.Log();
        public SynopResult<DualTensor> Sqrt() => View.Sqrt();
        public SynopResult<DualTensor> Tanh() => View.Tanh();
        public SynopResult<DualTensor> Sigmoid() => View.Sigmoid();
        public SynopResult<DualTensor> Silu() => View.Silu();
        public SynopResult<DualTensor> Gelu() => View.Gelu();
        public SynopResult<DualTensor> Relu() => View.Relu();
        public SynopResult<DualTensor> SoftmaxLast() => View.SoftmaxLast();
        public SynopResult<DualTensor> SumAxis(nuint dim, bool keepdim = false) => View.SumAxis(dim, keepdim);
        public SynopResult<DualTensor> Reshape(ReadOnlySpan<long> dims) => View.Reshape(dims);
        public SynopResult<DualTensor> Transpose(nuint dim0, nuint dim1) => View.Transpose(dim0, dim1);
        public SynopResult<DualTensor> PowU32(uint expVal) => View.PowU32(expVal);
        public SynopResult<DualTensor> SumAll() => View.SumAll();
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopForwardDualGuardHandle`.</summary>
    public sealed class ForwardDualGuard : IDisposable
    {
        private IntPtr _handle;

        internal ForwardDualGuard(IntPtr rawHandle)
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

        ~ForwardDualGuard()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_forward_dual_guard_free(h);
            }
        }

        public static uint MaxNestingDepth => NativeMethodsAutograd.synop_autograd_forward_dual_guard_max_depth();

        public static uint CurrentLevel => NativeMethodsAutograd.synop_autograd_forward_dual_guard_current_level();

        public static unsafe SynopResult<ForwardDualGuard> Enter()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_forward_dual_guard_enter(&raw);
            return st == 0u
                ? SynopResult<ForwardDualGuard>.Ok(new ForwardDualGuard(raw))
                : SynopResult<ForwardDualGuard>.FromLastError(st);
        }

        public static unsafe SynopResult<uint> VerifyNestedEnter(nuint depth)
        {
            uint entered = 0u;
            uint st = NativeMethodsAutograd.synop_autograd_forward_dual_guard_verify_nested_enter(depth, &entered);
            return st == 0u ? SynopResult<uint>.Ok(entered) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Level()
        {
            uint level = 0u;
            uint st = NativeMethodsAutograd.synop_autograd_forward_dual_guard_level(_handle, &level);
            return st == 0u ? SynopResult<uint>.Ok(level) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> ParentLevel()
        {
            uint parentLevel = 0u;
            uint st = NativeMethodsAutograd.synop_autograd_forward_dual_guard_parent_level(_handle, &parentLevel);
            return st == 0u ? SynopResult<uint>.Ok(parentLevel) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> NestingDepth()
        {
            uint depth = 0u;
            uint st = NativeMethodsAutograd.synop_autograd_forward_dual_guard_nesting_depth(_handle, &depth);
            return st == 0u ? SynopResult<uint>.Ok(depth) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<DualTensor> MakeDual(Tensor primal, Tensor tangent)
        {
            if (primal == null || tangent == null)
                return SynopResult<DualTensor>.Err(SynopStatus.ErrNullPointer, "operand is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_forward_dual_guard_make_dual(
                _handle, primal.RawHandle, tangent.RawHandle, &raw);
            return st == 0u ? SynopResult<DualTensor>.Ok(new DualTensor(raw)) : SynopResult<DualTensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor?> UnpackTangent(DualTensorView dual)
        {
            IntPtr raw = IntPtr.Zero;
            byte found = 0;
            uint st = NativeMethodsAutograd.synop_autograd_forward_dual_guard_unpack_tangent(
                _handle, dual.RawHandle, &raw, &found);
            if (st != 0u) return SynopResult<Tensor?>.FromLastError(st);
            return SynopResult<Tensor?>.Ok(found != 0 ? new Tensor(raw) : null);
        }
    }

    // ========================================================================
    // 7. Implicit Function Theorem (`ImplicitIftSolver`) & Neural ODE (`NeuralOdeAdjoint`)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopImplicitIftSolverHandle`.</summary>
    public sealed class ImplicitIftSolver : IDisposable
    {
        private IntPtr _handle;

        internal ImplicitIftSolver(IntPtr rawHandle)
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

        ~ImplicitIftSolver()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_ift_solver_free(h);
            }
        }

        public static unsafe SynopResult<ImplicitIftSolver> Create(nuint maxFwdIters = 200, double fwdTol = 1e-6)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_ift_solver_new(maxFwdIters, fwdTol, &raw);
            return st == 0u
                ? SynopResult<ImplicitIftSolver>.Ok(new ImplicitIftSolver(raw))
                : SynopResult<ImplicitIftSolver>.FromLastError(st);
        }

        /// <summary>Finds fixed point `z* = g(z*)` using an IL2CPP AOT-safe static trampoline.</summary>
        public unsafe SynopResult<FixedPointResult> SolveFixedPoint(Tensor z0, Func<Tensor, SynopResult<Tensor>> gFn)
        {
            if (z0 == null || gFn == null)
            {
                return SynopResult<FixedPointResult>.Err(SynopStatus.ErrNullPointer, "z0 or gFn is null");
            }
            GCHandle gc = GCHandle.Alloc(gFn);
            try
            {
                IntPtr outZ = IntPtr.Zero;
                SynopFixedPointInfoNative info = default;
                uint st = NativeMethodsAutograd.synop_autograd_ift_solve_fixed_point(
                    _handle,
                    z0.RawHandle,
                    AutogradCallbackTrampolines.TensorUnary,
                    GCHandle.ToIntPtr(gc),
                    &outZ,
                    &info);
                return st == 0u
                    ? SynopResult<FixedPointResult>.Ok(new FixedPointResult(new Tensor(outZ), new FixedPointInfo(info)))
                    : SynopResult<FixedPointResult>.FromLastError(st);
            }
            finally
            {
                gc.Free();
            }
        }

        public unsafe SynopResult<ImplicitVjpResult> ImplicitVjpLinear(
            Tensor zStar,
            Tensor dlDz,
            Tensor jacobianZT,
            Tensor jacobianThetaT)
        {
            if (zStar == null || dlDz == null || jacobianZT == null || jacobianThetaT == null)
            {
                return SynopResult<ImplicitVjpResult>.Err(SynopStatus.ErrNullPointer, "operand is null");
            }
            IntPtr outGt = IntPtr.Zero;
            SynopImplicitVjpInfoNative info = default;
            uint st = NativeMethodsAutograd.synop_autograd_ift_implicit_vjp_linear(
                _handle,
                zStar.RawHandle,
                dlDz.RawHandle,
                jacobianZT.RawHandle,
                jacobianThetaT.RawHandle,
                &outGt,
                &info);
            return st == 0u
                ? SynopResult<ImplicitVjpResult>.Ok(new ImplicitVjpResult(new Tensor(outGt), new ImplicitVjpInfo(info)))
                : SynopResult<ImplicitVjpResult>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopNeuralOdeAdjointHandle`.</summary>
    public sealed class NeuralOdeAdjoint : IDisposable
    {
        private IntPtr _handle;

        internal NeuralOdeAdjoint(IntPtr rawHandle)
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

        ~NeuralOdeAdjoint()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAutograd.synop_autograd_ode_adjoint_free(h);
            }
        }

        public static unsafe SynopResult<NeuralOdeAdjoint> Create(nuint numSteps = 16)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_ode_adjoint_new(numSteps, &raw);
            return st == 0u
                ? SynopResult<NeuralOdeAdjoint>.Ok(new NeuralOdeAdjoint(raw))
                : SynopResult<NeuralOdeAdjoint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> NumSteps()
        {
            nuint steps = 0;
            uint st = NativeMethodsAutograd.synop_autograd_ode_adjoint_num_steps(_handle, &steps);
            return st == 0u ? SynopResult<nuint>.Ok(steps) : SynopResult<nuint>.FromLastError(st);
        }

        /// <summary>Integrates `dz/dt = f(z, t)` via RK4 using an IL2CPP AOT-safe static trampoline.</summary>
        public unsafe SynopResult<Tensor> IntegrateRk4(
            Tensor z0,
            float t0,
            float t1,
            Func<Tensor, float, SynopResult<Tensor>> fFn)
        {
            if (z0 == null || fFn == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "z0 or fFn is null");
            }
            GCHandle gc = GCHandle.Alloc(fFn);
            try
            {
                IntPtr outZ1 = IntPtr.Zero;
                uint st = NativeMethodsAutograd.synop_autograd_ode_integrate_rk4(
                    _handle,
                    z0.RawHandle,
                    t0,
                    t1,
                    AutogradCallbackTrampolines.OdeDynamicsSingle,
                    GCHandle.ToIntPtr(gc),
                    &outZ1);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(outZ1)) : SynopResult<Tensor>.FromLastError(st);
            }
            finally
            {
                gc.Free();
            }
        }

        /// <summary>O(1)-memory backward augmented adjoint ODE (`t1 -> t0`) via IL2CPP AOT-safe static trampolines.</summary>
        public unsafe SynopResult<OdeAdjointResult> BackwardAdjoint(
            Tensor z1,
            Tensor dlDz1,
            ReadOnlySpan<long> thetaDims,
            float t0,
            float t1,
            Func<Tensor, float, SynopResult<Tensor>> fFn,
            Func<Tensor, Tensor, float, SynopResult<Tensor>> vjpZFn,
            Func<Tensor, Tensor, float, SynopResult<Tensor>> vjpThetaFn)
        {
            if (z1 == null || dlDz1 == null || fFn == null || vjpZFn == null || vjpThetaFn == null)
            {
                return SynopResult<OdeAdjointResult>.Err(SynopStatus.ErrNullPointer, "argument is null");
            }
            OdeAdjointCallbackBundle bundle = new OdeAdjointCallbackBundle(fFn, vjpZFn, vjpThetaFn);
            GCHandle gc = GCHandle.Alloc(bundle);
            try
            {
                IntPtr outZ0 = IntPtr.Zero;
                IntPtr outGz0 = IntPtr.Zero;
                IntPtr outGt = IntPtr.Zero;
                fixed (long* pThetaDims = thetaDims)
                {
                    uint st = NativeMethodsAutograd.synop_autograd_ode_backward_adjoint(
                        _handle,
                        z1.RawHandle,
                        dlDz1.RawHandle,
                        pThetaDims,
                        (nuint)thetaDims.Length,
                        t0,
                        t1,
                        AutogradCallbackTrampolines.OdeDynamicsBundle,
                        AutogradCallbackTrampolines.OdeVjpZ,
                        AutogradCallbackTrampolines.OdeVjpTheta,
                        GCHandle.ToIntPtr(gc),
                        &outZ0,
                        &outGz0,
                        &outGt);
                    return st == 0u
                        ? SynopResult<OdeAdjointResult>.Ok(
                            new OdeAdjointResult(new Tensor(outZ0), new Tensor(outGz0), new Tensor(outGt)))
                        : SynopResult<OdeAdjointResult>.FromLastError(st);
                }
            }
            finally
            {
                gc.Free();
            }
        }
    }

    // ========================================================================
    // 8. Stateless Autograd Operations, Schedulers, Higher-Order AD & Catalog
    // ========================================================================

    /// <summary>
    /// Stateless Layer 3a `synop-autograd` operations: Muon Newton-Schulz-5, gradient clipping/verification,
    /// 8 stateless LR schedulers, IL2CPP AOT-safe higher-order forward-mode AD (`Jvp`, `KthDirectionalDerivative`,
    /// `PinnPdeDerivatives`, `Hvp`, `HvpQuadratic`), and runtime catalog.
    /// </summary>
    public static class AutogradOps
    {
        public static unsafe SynopResult<float[]> MuonNewtonSchulz5(
            ReadOnlySpan<float> g,
            nuint rows,
            nuint cols,
            nuint steps = 5,
            float eps = 1e-7f)
        {
            if ((nuint)g.Length != rows * cols)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "g size must equal rows * cols");
            }
            float[] result = new float[g.Length];
            fixed (float* pg = g)
            fixed (float* po = result)
            {
                uint st = NativeMethodsAutograd.synop_autograd_muon_newton_schulz_5(
                    pg, rows, cols, steps, eps, po, (nuint)result.Length);
                return st == 0u ? SynopResult<float[]>.Ok(result) : SynopResult<float[]>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<float> ClipGradNorm(ReadOnlySpan<Tensor> grads, float maxNorm)
        {
            int count = grads.Length;
            Span<IntPtr> gBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) gBuf[i] = grads[i] != null ? grads[i].RawHandle : IntPtr.Zero;
            float total = 0f;
            fixed (IntPtr* gp = gBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_clip_grad_norm(gp, (nuint)count, maxNorm, &total);
                return st == 0u ? SynopResult<float>.Ok(total) : SynopResult<float>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<float> VerifyGrads(ReadOnlySpan<Tensor> grads)
        {
            int count = grads.Length;
            Span<IntPtr> gBuf = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++) gBuf[i] = grads[i] != null ? grads[i].RawHandle : IntPtr.Zero;
            float total = 0f;
            fixed (IntPtr* gp = gBuf)
            {
                uint st = NativeMethodsAutograd.synop_autograd_verify_grads(gp, (nuint)count, &total);
                return st == 0u ? SynopResult<float>.Ok(total) : SynopResult<float>.FromLastError(st);
            }
        }

        // --- 8 Stateless LR Schedulers ---

        public static unsafe SynopResult<float> CosineWarmupLr(
            float baseLr,
            float minLr,
            nuint warmupSteps,
            nuint totalSteps,
            nuint step)
        {
            float lr = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_cosine_warmup_lr(
                baseLr, minLr, warmupSteps, totalSteps, step, &lr);
            return st == 0u ? SynopResult<float>.Ok(lr) : SynopResult<float>.FromLastError(st);
        }

        public static unsafe SynopResult<float> StepLr(float baseLr, nuint stepSize, float gamma, nuint step)
        {
            float lr = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_step_lr(baseLr, stepSize, gamma, step, &lr);
            return st == 0u ? SynopResult<float>.Ok(lr) : SynopResult<float>.FromLastError(st);
        }

        public static unsafe SynopResult<float> MultiStepLr(
            float baseLr,
            ReadOnlySpan<nuint> milestones,
            float gamma,
            nuint step)
        {
            float lr = 0f;
            fixed (nuint* pm = milestones)
            {
                uint st = NativeMethodsAutograd.synop_autograd_multi_step_lr(
                    baseLr, pm, (nuint)milestones.Length, gamma, step, &lr);
                return st == 0u ? SynopResult<float>.Ok(lr) : SynopResult<float>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<float> ExponentialLr(float baseLr, float gamma, nuint step)
        {
            float lr = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_exponential_lr(baseLr, gamma, step, &lr);
            return st == 0u ? SynopResult<float>.Ok(lr) : SynopResult<float>.FromLastError(st);
        }

        public static unsafe SynopResult<float> LinearLr(
            float baseLr,
            float startFactor,
            float endFactor,
            nuint totalIters,
            nuint step)
        {
            float lr = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_linear_lr(
                baseLr, startFactor, endFactor, totalIters, step, &lr);
            return st == 0u ? SynopResult<float>.Ok(lr) : SynopResult<float>.FromLastError(st);
        }

        public static unsafe SynopResult<float> PolynomialLr(
            float baseLr,
            float endLr,
            nuint totalIters,
            float power,
            nuint step)
        {
            float lr = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_polynomial_lr(
                baseLr, endLr, totalIters, power, step, &lr);
            return st == 0u ? SynopResult<float>.Ok(lr) : SynopResult<float>.FromLastError(st);
        }

        public static unsafe SynopResult<float> OneCycleLr(
            float maxLr,
            nuint totalSteps,
            nuint step,
            float pctStart = 0.3f,
            float divFactor = 25.0f,
            float finalDivFactor = 1e4f)
        {
            float lr = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_one_cycle_lr(
                maxLr, totalSteps, pctStart, divFactor, finalDivFactor, step, &lr);
            return st == 0u ? SynopResult<float>.Ok(lr) : SynopResult<float>.FromLastError(st);
        }

        public static unsafe SynopResult<float> CosineWarmRestartsLr(
            float baseLr,
            nuint t0,
            nuint step,
            nuint tMult = 1,
            float etaMin = 0.0f)
        {
            float lr = 0f;
            uint st = NativeMethodsAutograd.synop_autograd_cosine_warm_restarts_lr(
                baseLr, t0, tMult, etaMin, step, &lr);
            return st == 0u ? SynopResult<float>.Ok(lr) : SynopResult<float>.FromLastError(st);
        }

        // --- Higher-Order Forward-Mode AD (IL2CPP AOT-Safe Trampolines) ---

        public static unsafe SynopResult<JvpOutput> Jvp(
            Func<DualTensorView, SynopResult<DualTensor>> func,
            Tensor primal,
            Tensor tangent)
        {
            if (func == null || primal == null || tangent == null)
            {
                return SynopResult<JvpOutput>.Err(SynopStatus.ErrNullPointer, "argument is null");
            }
            GCHandle gc = GCHandle.Alloc(func);
            try
            {
                IntPtr outP = IntPtr.Zero;
                IntPtr outT = IntPtr.Zero;
                uint st = NativeMethodsAutograd.synop_autograd_jvp(
                    AutogradCallbackTrampolines.Dual,
                    GCHandle.ToIntPtr(gc),
                    primal.RawHandle,
                    tangent.RawHandle,
                    &outP,
                    &outT);
                return st == 0u
                    ? SynopResult<JvpOutput>.Ok(new JvpOutput(new Tensor(outP), new Tensor(outT)))
                    : SynopResult<JvpOutput>.FromLastError(st);
            }
            finally
            {
                gc.Free();
            }
        }

        public static unsafe SynopResult<Tensor> KthDirectionalDerivative(
            Func<DualTensorView, SynopResult<DualTensor>> func,
            Tensor primal,
            Tensor direction,
            nuint order = 2)
        {
            if (func == null || primal == null || direction == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "argument is null");
            }
            GCHandle gc = GCHandle.Alloc(func);
            try
            {
                IntPtr outD = IntPtr.Zero;
                uint st = NativeMethodsAutograd.synop_autograd_kth_directional_derivative(
                    AutogradCallbackTrampolines.Dual,
                    GCHandle.ToIntPtr(gc),
                    primal.RawHandle,
                    direction.RawHandle,
                    order,
                    &outD);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(outD)) : SynopResult<Tensor>.FromLastError(st);
            }
            finally
            {
                gc.Free();
            }
        }

        public static unsafe SynopResult<PinnDerivatives> PinnPdeDerivatives(
            Func<DualTensorView, SynopResult<DualTensor>> func,
            Tensor coords,
            Tensor direction)
        {
            if (func == null || coords == null || direction == null)
            {
                return SynopResult<PinnDerivatives>.Err(SynopStatus.ErrNullPointer, "argument is null");
            }
            GCHandle gc = GCHandle.Alloc(func);
            try
            {
                IntPtr outU = IntPtr.Zero;
                IntPtr outD1 = IntPtr.Zero;
                IntPtr outD2 = IntPtr.Zero;
                uint st = NativeMethodsAutograd.synop_autograd_pinn_pde_derivatives(
                    AutogradCallbackTrampolines.Dual,
                    GCHandle.ToIntPtr(gc),
                    coords.RawHandle,
                    direction.RawHandle,
                    &outU,
                    &outD1,
                    &outD2);
                return st == 0u
                    ? SynopResult<PinnDerivatives>.Ok(
                        new PinnDerivatives(new Tensor(outU), new Tensor(outD1), new Tensor(outD2)))
                    : SynopResult<PinnDerivatives>.FromLastError(st);
            }
            finally
            {
                gc.Free();
            }
        }

        public static unsafe SynopResult<Tensor> Hvp(
            Func<DualTensorView, SynopResult<DualTensor>> gradFn,
            Tensor point,
            Tensor vector)
        {
            if (gradFn == null || point == null || vector == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "argument is null");
            }
            GCHandle gc = GCHandle.Alloc(gradFn);
            try
            {
                IntPtr outHv = IntPtr.Zero;
                uint st = NativeMethodsAutograd.synop_autograd_hvp(
                    AutogradCallbackTrampolines.Dual,
                    GCHandle.ToIntPtr(gc),
                    point.RawHandle,
                    vector.RawHandle,
                    &outHv);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(outHv)) : SynopResult<Tensor>.FromLastError(st);
            }
            finally
            {
                gc.Free();
            }
        }

        public static unsafe SynopResult<Tensor> HvpQuadratic(
            Tensor hessianMatrix,
            Tensor point,
            Tensor vector)
        {
            if (hessianMatrix == null || point == null || vector == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "argument is null");
            }
            IntPtr outHv = IntPtr.Zero;
            uint st = NativeMethodsAutograd.synop_autograd_hvp_quadratic(
                hessianMatrix.RawHandle, point.RawHandle, vector.RawHandle, &outHv);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(outHv)) : SynopResult<Tensor>.FromLastError(st);
        }

        // --- Live 55-Symbol Runtime Capability Catalog ---

        public static unsafe SynopResult<AutogradRuntimeCatalog> RuntimeCatalog()
        {
            SynopAutogradRuntimeCatalogNative raw = default;
            uint st = NativeMethodsAutograd.synop_autograd_runtime_catalog(&raw);
            return st == 0u
                ? SynopResult<AutogradRuntimeCatalog>.Ok(new AutogradRuntimeCatalog(raw))
                : SynopResult<AutogradRuntimeCatalog>.FromLastError(st);
        }
    }
}
