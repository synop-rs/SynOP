using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Compute
{
    // ============================================================================
    // Strongly-Typed Dispatch Enums (exact C99 tag parity with `synop_c_compute.h`)
    // ============================================================================

    public enum BinaryOp : uint
    {
        Add = 0u,
        Sub = 1u,
        Mul = 2u,
        Div = 3u,
        Max = 4u,
        Min = 5u,
    }

    public enum CmpOp : uint
    {
        Eq = 0u,
        Ne = 1u,
        Lt = 2u,
        Le = 3u,
        Gt = 4u,
        Ge = 5u,
    }

    public enum UnaryOp : uint
    {
        Exp = 0u,
        Log = 1u,
        Sqrt = 2u,
        Rsqrt = 3u,
        Abs = 4u,
        Neg = 5u,
        Sin = 6u,
        Cos = 7u,
        PowScalar = 8u,
        Clamp = 9u,
    }

    public enum ActivationOp : uint
    {
        Relu = 0u,
        Gelu = 1u,
        Silu = 2u,
        Sigmoid = 3u,
        Tanh = 4u,
        GeluExact = 5u,
        LeakyRelu = 6u,
        Elu = 7u,
        Selu = 8u,
        Celu = 9u,
        Relu6 = 10u,
        Hardswish = 11u,
        Hardsigmoid = 12u,
        Hardtanh = 13u,
        Mish = 14u,
        Softplus = 15u,
        Softsign = 16u,
        LogSigmoid = 17u,
    }

    public enum InterpolateMode : uint
    {
        Nearest = 0u,
        Bilinear = 1u,
    }

    public enum PadMode : uint
    {
        Zero = 0u,
        Reflection = 1u,
        Replication = 2u,
    }

    public enum LossReduction : uint
    {
        Mean = 0u,
        Sum = 1u,
        None = 2u,
    }

    public enum LinearAttnMode : uint
    {
        Additive = 0u,
        GatedDelta = 1u,
    }

    public enum KvCacheStorageMode : uint
    {
        F32 = 0u,
        Int8PerToken = 1u,
        Fp8E4M3PerToken = 2u,
    }

    public enum GgufScheme : uint
    {
        Q4_0 = 0u,
        Q8_0 = 1u,
        Q4_K = 2u,
        Q6_K = 3u,
    }

    public enum EvtActivationKind : uint
    {
        None = 0u,
        Relu = 1u,
        Gelu = 2u,
        Silu = 3u,
        SwiGluInterleaved = 4u,
    }

    public enum SubCubicRecursionMode : int
    {
        Auto = -1,
        Cubic = 0,
        SwLevel1 = 1,
        SwLevel2 = 2,
    }

    public enum SubCubicPrecisionMode : uint
    {
        Fp32 = 0u,
        Bf16 = 1u,
        Fp8E4m3Bf16Out = 2u,
        Fp4E2m1Bf16Out = 3u,
    }

    // ============================================================================
    // Managed POD Mirrors & Structured Multi-Tensor Outputs
    // ============================================================================

    /// <summary>Managed decoded snapshot of `SynopFlashAttnReceipt` (136B C99 POD).</summary>
    public readonly struct FlashAttnReceipt
    {
        public readonly uint SmArch;
        public readonly bool UsedExternalPort;
        public readonly string BackendName;
        public readonly string Version;
        public readonly string ArchFamily;

        internal unsafe FlashAttnReceipt(SynopFlashAttnReceiptNative* raw)
        {
            SmArch = raw->SmArch;
            UsedExternalPort = raw->UsedExternalPort != 0;
            BackendName = NativeMethodsFoundation.DecodeFixedUtf8(raw->BackendName, 48);
            Version = NativeMethodsFoundation.DecodeFixedUtf8(raw->Version, 48);
            ArchFamily = NativeMethodsFoundation.DecodeFixedUtf8(raw->ArchFamily, 32);
        }
    }

    /// <summary>Managed mirror of `SynopAelifParams` (48B C99 POD) for Adaptive Exponential LIF neurons.</summary>
    public struct AelifParams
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

        internal AelifParams(SynopAelifParamsNative raw)
        {
            CMem = raw.CMem;
            GLeak = raw.GLeak;
            ELeak = raw.ELeak;
            VThresh = raw.VThresh;
            DeltaT = raw.DeltaT;
            VPeak = raw.VPeak;
            VReset = raw.VReset;
            TauW = raw.TauW;
            ASubthresh = raw.ASubthresh;
            BSpikeAdapt = raw.BSpikeAdapt;
            Dt = raw.Dt;
            ExpClamp = raw.ExpClamp;
        }

        internal SynopAelifParamsNative ToNative()
        {
            return new SynopAelifParamsNative
            {
                CMem = CMem,
                GLeak = GLeak,
                ELeak = ELeak,
                VThresh = VThresh,
                DeltaT = DeltaT,
                VPeak = VPeak,
                VReset = VReset,
                TauW = TauW,
                ASubthresh = ASubthresh,
                BSpikeAdapt = BSpikeAdapt,
                Dt = Dt,
                ExpClamp = ExpClamp,
            };
        }
    }

    /// <summary>Blittable 16-byte complex number matching `SynopComplex64` (`double re, im`).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct Complex64
    {
        public readonly double Re;
        public readonly double Im;

        public Complex64(double re, double im)
        {
            Re = re;
            Im = im;
        }
    }

    /// <summary>Managed snapshot of `SynopComputeKernelCatalog` (48B C99 POD).</summary>
    public readonly struct ComputeKernelCatalog
    {
        public readonly uint PubUseSymbolCount;
        public readonly uint FlashAttnCudaSrcBytes;
        public readonly uint AudioVision3dCudaSrcBytes;
        public readonly uint DenseTensorBytes;
        public readonly uint QuantizedQ4_0Bytes;
        public readonly uint GeneratorBytes;
        public readonly uint GeneratorStateBytes;
        public readonly uint BroadcastPlanBytes;
        public readonly uint NumericStatusBytes;
        public readonly uint TypedTensorFiniteBytes;
        public readonly uint TypedTensorMaskSafeBytes;
        public readonly uint CachingAllocatorBytes;

        internal ComputeKernelCatalog(SynopComputeKernelCatalogNative raw)
        {
            PubUseSymbolCount = raw.PubUseSymbolCount;
            FlashAttnCudaSrcBytes = raw.FlashAttnCudaSrcBytes;
            AudioVision3dCudaSrcBytes = raw.AudioVision3dCudaSrcBytes;
            DenseTensorBytes = raw.DenseTensorBytes;
            QuantizedQ4_0Bytes = raw.QuantizedQ4_0Bytes;
            GeneratorBytes = raw.GeneratorBytes;
            GeneratorStateBytes = raw.GeneratorStateBytes;
            BroadcastPlanBytes = raw.BroadcastPlanBytes;
            NumericStatusBytes = raw.NumericStatusBytes;
            TypedTensorFiniteBytes = raw.TypedTensorFiniteBytes;
            TypedTensorMaskSafeBytes = raw.TypedTensorMaskSafeBytes;
            CachingAllocatorBytes = raw.CachingAllocatorBytes;
        }
    }

    /// <summary>Managed configuration mirroring `SynopSubCubicConfig` (40B C99 POD).</summary>
    public readonly struct SubCubicConfig
    {
        public readonly SubCubicRecursionMode RecursionMode;
        public readonly SubCubicPrecisionMode PrecisionMode;
        public readonly ulong CubicCutoffMinDim;
        public readonly ulong Sw2MinDim;
        public readonly ulong Seed;
        public readonly bool EnablePermutation;

        public SubCubicConfig(
            SubCubicRecursionMode recursionMode = SubCubicRecursionMode.Auto,
            SubCubicPrecisionMode precisionMode = SubCubicPrecisionMode.Fp32,
            ulong cubicCutoffMinDim = 256UL,
            ulong sw2MinDim = 2048UL,
            ulong seed = 0x517CC1B727220A95UL,
            bool enablePermutation = false)
        {
            RecursionMode = recursionMode;
            PrecisionMode = precisionMode;
            CubicCutoffMinDim = cubicCutoffMinDim;
            Sw2MinDim = sw2MinDim;
            Seed = seed;
            EnablePermutation = enablePermutation;
        }

        public static SubCubicConfig Default => new SubCubicConfig(SubCubicRecursionMode.Auto);

        internal SynopSubCubicConfig ToNative()
        {
            SynopSubCubicConfig raw = default;
            raw.RecursionMode = (int)RecursionMode;
            raw.PrecisionMode = (uint)PrecisionMode;
            raw.CubicCutoffMinDim = CubicCutoffMinDim;
            raw.Sw2MinDim = Sw2MinDim;
            raw.Seed = Seed;
            raw.EnablePermutation = EnablePermutation ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed execution plan mirroring `SynopSubCubicPlanResult` (32B C99 POD).</summary>
    public readonly struct SubCubicPlanResult
    {
        public readonly double TheoreticalFlopRatio;
        public readonly SubCubicRecursionMode RecursionMode;
        public readonly uint SubGemmCount;
        public readonly uint K1KernelCount;
        public readonly uint K4KernelCount;
        public readonly SubCubicPrecisionMode PrecisionMode;
        public readonly bool PreservesBf16Output;

        internal SubCubicPlanResult(SynopSubCubicPlanResult raw)
        {
            TheoreticalFlopRatio = raw.TheoreticalFlopRatio;
            RecursionMode = (SubCubicRecursionMode)(int)raw.RecursionMode;
            SubGemmCount = raw.SubGemmCount;
            K1KernelCount = raw.K1KernelCount;
            K4KernelCount = raw.K4KernelCount;
            PrecisionMode = (SubCubicPrecisionMode)raw.PrecisionMode;
            PreservesBf16Output = raw.PreservesBf16Output != 0;
        }
    }

    public readonly struct LossGradOutput : IDisposable
    {
        public readonly float Loss;
        public readonly Tensor Grad;

        public LossGradOutput(float loss, Tensor grad)
        {
            Loss = loss;
            Grad = grad;
        }

        public void Dispose()
        {
            Grad?.Dispose();
        }
    }

    public readonly struct FlashAttnOutput : IDisposable
    {
        public readonly Tensor Output;
        public readonly Tensor Lse;
        public readonly FlashAttnReceipt Receipt;

        public FlashAttnOutput(Tensor output, Tensor lse, FlashAttnReceipt receipt)
        {
            Output = output;
            Lse = lse;
            Receipt = receipt;
        }

        public void Dispose()
        {
            Output?.Dispose();
            Lse?.Dispose();
        }
    }

    public readonly struct RmsNormOutput : IDisposable
    {
        public readonly Tensor Y;
        public readonly Tensor Rstd;

        public RmsNormOutput(Tensor y, Tensor rstd)
        {
            Y = y;
            Rstd = rstd;
        }

        public void Dispose()
        {
            Y?.Dispose();
            Rstd?.Dispose();
        }
    }

    public readonly struct Fp8QuantizedWeight : IDisposable
    {
        public readonly Tensor WeightFp8;
        public readonly Tensor Scale;

        public Fp8QuantizedWeight(Tensor weightFp8, Tensor scale)
        {
            WeightFp8 = weightFp8;
            Scale = scale;
        }

        public void Dispose()
        {
            WeightFp8?.Dispose();
            Scale?.Dispose();
        }
    }

    public readonly struct FusedResidualRmsNormOutput : IDisposable
    {
        public readonly Tensor Residual;
        public readonly Tensor Normed;

        public FusedResidualRmsNormOutput(Tensor residual, Tensor normed)
        {
            Residual = residual;
            Normed = normed;
        }

        public void Dispose()
        {
            Residual?.Dispose();
            Normed?.Dispose();
        }
    }

    public readonly struct GroupInt4PackedWeight : IDisposable
    {
        public readonly Tensor QWeight;
        public readonly Tensor Scales;
        public readonly Tensor? QZeros;

        public GroupInt4PackedWeight(Tensor qweight, Tensor scales, Tensor? qzeros)
        {
            QWeight = qweight;
            Scales = scales;
            QZeros = qzeros;
        }

        public void Dispose()
        {
            QWeight?.Dispose();
            Scales?.Dispose();
            QZeros?.Dispose();
        }
    }

    public readonly struct LayerNormOutput : IDisposable
    {
        public readonly Tensor Y;
        public readonly Tensor Mean;
        public readonly Tensor Rstd;

        public LayerNormOutput(Tensor y, Tensor mean, Tensor rstd)
        {
            Y = y;
            Mean = mean;
            Rstd = rstd;
        }

        public void Dispose()
        {
            Y?.Dispose();
            Mean?.Dispose();
            Rstd?.Dispose();
        }
    }

    public readonly struct GroupNormOutput : IDisposable
    {
        public readonly Tensor Y;
        public readonly Tensor Mean;
        public readonly Tensor Rstd;

        public GroupNormOutput(Tensor y, Tensor mean, Tensor rstd)
        {
            Y = y;
            Mean = mean;
            Rstd = rstd;
        }

        public void Dispose()
        {
            Y?.Dispose();
            Mean?.Dispose();
            Rstd?.Dispose();
        }
    }

    public readonly struct BatchNorm2dOutput : IDisposable
    {
        public readonly Tensor Y;
        public readonly Tensor SavedMean;
        public readonly Tensor SavedRstd;
        public readonly Tensor NewRunningMean;
        public readonly Tensor NewRunningVar;

        public BatchNorm2dOutput(
            Tensor y,
            Tensor savedMean,
            Tensor savedRstd,
            Tensor newRunningMean,
            Tensor newRunningVar)
        {
            Y = y;
            SavedMean = savedMean;
            SavedRstd = savedRstd;
            NewRunningMean = newRunningMean;
            NewRunningVar = newRunningVar;
        }

        public void Dispose()
        {
            Y?.Dispose();
            SavedMean?.Dispose();
            SavedRstd?.Dispose();
            NewRunningMean?.Dispose();
            NewRunningVar?.Dispose();
        }
    }

    public readonly struct TopkOutput : IDisposable
    {
        public readonly Tensor Values;
        public readonly Tensor Indices;

        public TopkOutput(Tensor values, Tensor indices)
        {
            Values = values;
            Indices = indices;
        }

        public void Dispose()
        {
            Values?.Dispose();
            Indices?.Dispose();
        }
    }

    public readonly struct MaxPool2dOutput : IDisposable
    {
        public readonly Tensor Y;
        public readonly Tensor Argmax;

        public MaxPool2dOutput(Tensor y, Tensor argmax)
        {
            Y = y;
            Argmax = argmax;
        }

        public void Dispose()
        {
            Y?.Dispose();
            Argmax?.Dispose();
        }
    }

    public readonly struct SdpaOutput : IDisposable
    {
        public readonly Tensor Output;
        public readonly Tensor Lse;

        public SdpaOutput(Tensor output, Tensor lse)
        {
            Output = output;
            Lse = lse;
        }

        public void Dispose()
        {
            Output?.Dispose();
            Lse?.Dispose();
        }
    }

    public readonly struct SsmScanOutput : IDisposable
    {
        public readonly Tensor Y;
        public readonly Tensor H;

        public SsmScanOutput(Tensor y, Tensor h)
        {
            Y = y;
            H = h;
        }

        public void Dispose()
        {
            Y?.Dispose();
            H?.Dispose();
        }
    }

    public readonly struct LifStepOutput : IDisposable
    {
        public readonly Tensor Spikes;
        public readonly Tensor VNext;
        public readonly Tensor VPre;

        public LifStepOutput(Tensor spikes, Tensor vNext, Tensor vPre)
        {
            Spikes = spikes;
            VNext = vNext;
            VPre = vPre;
        }

        public void Dispose()
        {
            Spikes?.Dispose();
            VNext?.Dispose();
            VPre?.Dispose();
        }
    }

    public readonly struct AelifStepOutput : IDisposable
    {
        public readonly Tensor Spikes;
        public readonly Tensor VNext;
        public readonly Tensor WNext;
        public readonly Tensor VPre;

        public AelifStepOutput(Tensor spikes, Tensor vNext, Tensor wNext, Tensor vPre)
        {
            Spikes = spikes;
            VNext = vNext;
            WNext = wNext;
            VPre = vPre;
        }

        public void Dispose()
        {
            Spikes?.Dispose();
            VNext?.Dispose();
            WNext?.Dispose();
            VPre?.Dispose();
        }
    }

    public readonly struct TttInnerStepOutput : IDisposable
    {
        public readonly Tensor Y;
        public readonly Tensor WNext;
        public readonly Tensor BNext;

        public TttInnerStepOutput(Tensor y, Tensor wNext, Tensor bNext)
        {
            Y = y;
            WNext = wNext;
            BNext = bNext;
        }

        public void Dispose()
        {
            Y?.Dispose();
            WNext?.Dispose();
            BNext?.Dispose();
        }
    }

    public readonly struct LayerNormBwdOutput : IDisposable
    {
        public readonly Tensor Dx;
        public readonly Tensor Dgamma;
        public readonly Tensor Dbeta;

        public LayerNormBwdOutput(Tensor dx, Tensor dgamma, Tensor dbeta)
        {
            Dx = dx;
            Dgamma = dgamma;
            Dbeta = dbeta;
        }

        public void Dispose()
        {
            Dx?.Dispose();
            Dgamma?.Dispose();
            Dbeta?.Dispose();
        }
    }

    public readonly struct SdpaBwdOutput : IDisposable
    {
        public readonly Tensor Dq;
        public readonly Tensor Dk;
        public readonly Tensor Dv;

        public SdpaBwdOutput(Tensor dq, Tensor dk, Tensor dv)
        {
            Dq = dq;
            Dk = dk;
            Dv = dv;
        }

        public void Dispose()
        {
            Dq?.Dispose();
            Dk?.Dispose();
            Dv?.Dispose();
        }
    }

    public readonly struct LossDualGradOutput : IDisposable
    {
        public readonly float Loss;
        public readonly Tensor Dx1;
        public readonly Tensor Dx2;

        public LossDualGradOutput(float loss, Tensor dx1, Tensor dx2)
        {
            Loss = loss;
            Dx1 = dx1;
            Dx2 = dx2;
        }

        public void Dispose()
        {
            Dx1?.Dispose();
            Dx2?.Dispose();
        }
    }

    public readonly struct TripletLossGradOutput : IDisposable
    {
        public readonly float Loss;
        public readonly Tensor DAnchor;
        public readonly Tensor DPositive;
        public readonly Tensor DNegative;

        public TripletLossGradOutput(float loss, Tensor dAnchor, Tensor dPositive, Tensor dNegative)
        {
            Loss = loss;
            DAnchor = dAnchor;
            DPositive = dPositive;
            DNegative = dNegative;
        }

        public void Dispose()
        {
            DAnchor?.Dispose();
            DPositive?.Dispose();
            DNegative?.Dispose();
        }
    }

    public readonly struct MaxMinOutput : IDisposable
    {
        public readonly Tensor Values;
        public readonly Tensor Indices;

        public MaxMinOutput(Tensor values, Tensor indices)
        {
            Values = values;
            Indices = indices;
        }

        public void Dispose()
        {
            Values?.Dispose();
            Indices?.Dispose();
        }
    }

    public readonly struct LinearAttnOutput : IDisposable
    {
        public readonly Tensor Y;
        public readonly Tensor FinalState;

        public LinearAttnOutput(Tensor y, Tensor finalState)
        {
            Y = y;
            FinalState = finalState;
        }

        public void Dispose()
        {
            Y?.Dispose();
            FinalState?.Dispose();
        }
    }

    public readonly struct SparseAttnOutput : IDisposable
    {
        public readonly Tensor Output;
        public readonly float Density;

        public SparseAttnOutput(Tensor output, float density)
        {
            Output = output;
            Density = density;
        }

        public void Dispose()
        {
            Output?.Dispose();
        }
    }

    public readonly struct TdtDecodeOutput
    {
        public readonly uint[] Tokens;
        public readonly nuint[] Timestamps;
        public readonly nuint FramesSkipped;

        public TdtDecodeOutput(uint[] tokens, nuint[] timestamps, nuint framesSkipped)
        {
            Tokens = tokens;
            Timestamps = timestamps;
            FramesSkipped = framesSkipped;
        }
    }

    public readonly struct FastDctEncodeOutput : IDisposable
    {
        public readonly Tensor TokensI32;
        public readonly Tensor? CoeffsF32;

        public FastDctEncodeOutput(Tensor tokensI32, Tensor? coeffsF32)
        {
            TokensI32 = tokensI32;
            CoeffsF32 = coeffsF32;
        }

        public void Dispose()
        {
            TokensI32?.Dispose();
            CoeffsF32?.Dispose();
        }
    }

    public readonly struct GumbelSampleOutput
    {
        public readonly uint Token;
        public readonly float Prob;

        public GumbelSampleOutput(uint token, float prob)
        {
            Token = token;
            Prob = prob;
        }
    }

    public readonly struct BinaryBwdOutput : IDisposable
    {
        public readonly Tensor Da;
        public readonly Tensor Db;

        public BinaryBwdOutput(Tensor da, Tensor db)
        {
            Da = da;
            Db = db;
        }

        public void Dispose()
        {
            Da?.Dispose();
            Db?.Dispose();
        }
    }

    public readonly struct ConvBwdOutput : IDisposable
    {
        public readonly Tensor Dx;
        public readonly Tensor Dw;
        public readonly Tensor? Db;

        public ConvBwdOutput(Tensor dx, Tensor dw, Tensor? db)
        {
            Dx = dx;
            Dw = dw;
            Db = db;
        }

        public void Dispose()
        {
            Dx?.Dispose();
            Dw?.Dispose();
            Db?.Dispose();
        }
    }

    public readonly struct RmsNormBwdOutput : IDisposable
    {
        public readonly Tensor Dx;
        public readonly Tensor Dweight;

        public RmsNormBwdOutput(Tensor dx, Tensor dweight)
        {
            Dx = dx;
            Dweight = dweight;
        }

        public void Dispose()
        {
            Dx?.Dispose();
            Dweight?.Dispose();
        }
    }

    public readonly struct GroupNormBwdOutput : IDisposable
    {
        public readonly Tensor Dx;
        public readonly Tensor Dgamma;
        public readonly Tensor Dbeta;

        public GroupNormBwdOutput(Tensor dx, Tensor dgamma, Tensor dbeta)
        {
            Dx = dx;
            Dgamma = dgamma;
            Dbeta = dbeta;
        }

        public void Dispose()
        {
            Dx?.Dispose();
            Dgamma?.Dispose();
            Dbeta?.Dispose();
        }
    }

    public readonly struct GatedBwdOutput : IDisposable
    {
        public readonly Tensor Dgate;
        public readonly Tensor Dup;

        public GatedBwdOutput(Tensor dgate, Tensor dup)
        {
            Dgate = dgate;
            Dup = dup;
        }

        public void Dispose()
        {
            Dgate?.Dispose();
            Dup?.Dispose();
        }
    }

    public readonly struct SsmScanBwdOutput : IDisposable
    {
        public readonly Tensor Dx;
        public readonly Tensor Da;
        public readonly Tensor Db;
        public readonly Tensor Dc;

        public SsmScanBwdOutput(Tensor dx, Tensor da, Tensor db, Tensor dc)
        {
            Dx = dx;
            Da = da;
            Db = db;
            Dc = dc;
        }

        public void Dispose()
        {
            Dx?.Dispose();
            Da?.Dispose();
            Db?.Dispose();
            Dc?.Dispose();
        }
    }

    // ============================================================================
    // Deterministic Philox `Generator` (`SynopGeneratorHandle` RAII Wrapper)
    // ============================================================================

    /// <summary>
    /// Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopGeneratorHandle`.
    /// Thread-safe idempotent disposal via `Interlocked.Exchange` + finalizer.
    /// </summary>
    public sealed class Generator : IDisposable
    {
        private IntPtr _handle;

        internal Generator(IntPtr rawHandle)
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

        ~Generator()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsCompute.synop_generator_free(h);
            }
        }

        public static unsafe SynopResult<Generator> Create(ulong seed)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_generator_new(seed, &raw);
            return st == 0u
                ? SynopResult<Generator>.Ok(new Generator(raw))
                : SynopResult<Generator>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> Seed()
        {
            ulong s = 0;
            uint st = NativeMethodsCompute.synop_generator_seed(_handle, &s);
            return st == 0u ? SynopResult<ulong>.Ok(s) : SynopResult<ulong>.FromLastError(st);
        }

        public SynopUnitResult Reseed(ulong newSeed)
        {
            uint st = NativeMethodsCompute.synop_generator_reseed(_handle, newSeed);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<Generator> Fork(ulong tag)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_generator_fork(_handle, tag, &raw);
            return st == 0u
                ? SynopResult<Generator>.Ok(new Generator(raw))
                : SynopResult<Generator>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> UniformF32(ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (long* pDims = dims)
            {
                uint st = NativeMethodsCompute.synop_generator_uniform_f32(_handle, pDims, (nuint)dims.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor> RandnF32(ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (long* pDims = dims)
            {
                uint st = NativeMethodsCompute.synop_generator_randn_f32(_handle, pDims, (nuint)dims.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor> BernoulliF32(Tensor probs)
        {
            if (probs == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "probs is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_generator_bernoulli_f32(_handle, probs.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        /// <summary>Zero-GC multinomial row sampling into caller-supplied output span.</summary>
        public unsafe SynopUnitResult MultinomialRowsInto(
            ReadOnlySpan<float> probs2d,
            nuint rows,
            nuint cols,
            nuint numSamples,
            Span<uint> outIndices,
            bool replacement = true)
        {
            fixed (float* pProbs = probs2d)
            fixed (uint* pOut = outIndices)
            {
                uint st = NativeMethodsCompute.synop_generator_multinomial_rows(
                    _handle,
                    pProbs,
                    (nuint)probs2d.Length,
                    rows,
                    cols,
                    numSamples,
                    replacement,
                    pOut,
                    (nuint)outIndices.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public SynopResult<uint[]> MultinomialRows(
            ReadOnlySpan<float> probs2d,
            nuint rows,
            nuint cols,
            nuint numSamples,
            bool replacement = true)
        {
            uint[] buf = new uint[checked((int)(rows * numSamples))];
            SynopUnitResult st = MultinomialRowsInto(probs2d, rows, cols, numSamples, buf, replacement);
            return st.IsOk ? SynopResult<uint[]>.Ok(buf) : SynopResult<uint[]>.Err(st.Error);
        }
    }

    // ============================================================================
    // Layer 1 Compute Managed API (`synop-compute`, 100% C99 ABI Parity)
    // ============================================================================

    public static class SynopCompute
    {
        // ========================================================================
        // 1. Integer Tensor Ingress / Readback Helpers (`U32` & `I32`)
        // ========================================================================

        public static unsafe SynopResult<Tensor> TensorFromU32(ReadOnlySpan<uint> data, ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* pData = data)
            fixed (long* pDims = dims)
            {
                uint st = NativeMethodsCompute.synop_compute_tensor_from_u32(
                    pData,
                    (nuint)data.Length,
                    pDims,
                    (nuint)dims.Length,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> TensorFromI32(ReadOnlySpan<int> data, ReadOnlySpan<long> dims)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (int* pData = data)
            fixed (long* pDims = dims)
            {
                uint st = NativeMethodsCompute.synop_compute_tensor_from_i32(
                    pData,
                    (nuint)data.Length,
                    pDims,
                    (nuint)dims.Length,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        /// <summary>Zero-GC U32 readback into caller-supplied span.</summary>
        public static unsafe SynopUnitResult TensorCopyU32To(Tensor tensor, Span<uint> destination)
        {
            if (tensor == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "tensor is null"));
            fixed (uint* pDst = destination)
            {
                uint st = NativeMethodsCompute.synop_compute_tensor_copy_u32(
                    tensor.RawHandle,
                    pDst,
                    (nuint)destination.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        /// <summary>Zero-GC I32 readback into caller-supplied span.</summary>
        public static unsafe SynopUnitResult TensorCopyI32To(Tensor tensor, Span<int> destination)
        {
            if (tensor == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "tensor is null"));
            fixed (int* pDst = destination)
            {
                uint st = NativeMethodsCompute.synop_compute_tensor_copy_i32(
                    tensor.RawHandle,
                    pDst,
                    (nuint)destination.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<uint[]> TensorToU32Array(Tensor tensor)
        {
            if (tensor == null) return SynopResult<uint[]>.Err(SynopStatus.ErrNullPointer, "tensor is null");
            SynopResult<nuint> n = tensor.Numel();
            if (n.IsErr) return SynopResult<uint[]>.Err(n.Error);
            uint[] buf = new uint[checked((int)n.Value)];
            SynopUnitResult st = TensorCopyU32To(tensor, buf);
            return st.IsOk ? SynopResult<uint[]>.Ok(buf) : SynopResult<uint[]>.Err(st.Error);
        }

        public static SynopResult<int[]> TensorToI32Array(Tensor tensor)
        {
            if (tensor == null) return SynopResult<int[]>.Err(SynopStatus.ErrNullPointer, "tensor is null");
            SynopResult<nuint> n = tensor.Numel();
            if (n.IsErr) return SynopResult<int[]>.Err(n.Error);
            int[] buf = new int[checked((int)n.Value)];
            SynopUnitResult st = TensorCopyI32To(tensor, buf);
            return st.IsOk ? SynopResult<int[]>.Ok(buf) : SynopResult<int[]>.Err(st.Error);
        }

        // ========================================================================
        // 3. Dtype Promotion & FlashAttention Dispatch
        // ========================================================================

        public static unsafe SynopResult<string> PromoteDtypes(string dtypeA, string dtypeB)
        {
            if (dtypeA == null) return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "dtypeA is null");
            if (dtypeB == null) return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "dtypeB is null");

            int aLen = Encoding.UTF8.GetByteCount(dtypeA);
            Span<byte> aBuf = aLen < 64 ? stackalloc byte[aLen + 1] : new byte[aLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(dtypeA, aBuf);

            int bLen = Encoding.UTF8.GetByteCount(dtypeB);
            Span<byte> bBuf = bLen < 64 ? stackalloc byte[bLen + 1] : new byte[bLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(dtypeB, bBuf);

            byte* outBuf = stackalloc byte[64];
            nuint outLen = 0;
            fixed (byte* pA = aBuf)
            fixed (byte* pB = bBuf)
            {
                uint st = NativeMethodsCompute.synop_compute_promote_dtypes(pA, pB, outBuf, 64, &outLen);
                if (st != 0u) return SynopResult<string>.FromLastError(st);
                return SynopResult<string>.Ok(
                    outLen > 0 ? Encoding.UTF8.GetString(outBuf, checked((int)outLen)) : string.Empty
                );
            }
        }

        public static unsafe SynopResult<string> ResolveFlashAttnVersion(
            uint smMajor,
            uint smMinor,
            string? requested = null)
        {
            int reqBytes = (requested != null && requested.Length > 0)
                ? Encoding.UTF8.GetByteCount(requested)
                : 0;
            Span<byte> reqBuf = reqBytes < 64 ? stackalloc byte[reqBytes + 1] : new byte[reqBytes + 1];
            if (requested != null && requested.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(requested, reqBuf);
            }

            byte* outBuf = stackalloc byte[64];
            nuint outLen = 0;
            fixed (byte* pReqBuf = reqBuf)
            {
                byte* pReq = reqBytes > 0 ? pReqBuf : null;
                uint st = NativeMethodsCompute.synop_compute_resolve_flash_attn_version(
                    smMajor,
                    smMinor,
                    pReq,
                    outBuf,
                    64,
                    &outLen
                );
                if (st != 0u) return SynopResult<string>.FromLastError(st);
                return SynopResult<string>.Ok(
                    outLen > 0 ? Encoding.UTF8.GetString(outBuf, checked((int)outLen)) : string.Empty
                );
            }
        }

        public static unsafe SynopResult<FlashAttnOutput> DispatchFlashAttn(
            Tensor q,
            Tensor k,
            Tensor v,
            bool isCausal = false,
            float scale = 0.0f,
            nuint slidingWindow = 0,
            float? logitSoftcap = null,
            string? requestedVersion = null)
        {
            if (q == null) return SynopResult<FlashAttnOutput>.Err(SynopStatus.ErrNullPointer, "q is null");
            if (k == null) return SynopResult<FlashAttnOutput>.Err(SynopStatus.ErrNullPointer, "k is null");
            if (v == null) return SynopResult<FlashAttnOutput>.Err(SynopStatus.ErrNullPointer, "v is null");

            int reqBytes = (requestedVersion != null && requestedVersion.Length > 0)
                ? Encoding.UTF8.GetByteCount(requestedVersion)
                : 0;
            Span<byte> reqBuf = reqBytes < 64 ? stackalloc byte[reqBytes + 1] : new byte[reqBytes + 1];
            if (requestedVersion != null && requestedVersion.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(requestedVersion, reqBuf);
            }

            IntPtr rawO = IntPtr.Zero;
            IntPtr rawLse = IntPtr.Zero;
            SynopFlashAttnReceiptNative rcpt = default;
            fixed (byte* pReqBuf = reqBuf)
            {
                byte* pReq = reqBytes > 0 ? pReqBuf : null;
                uint st = NativeMethodsCompute.synop_compute_dispatch_flash_attn(
                    q.RawHandle,
                    k.RawHandle,
                    v.RawHandle,
                    isCausal,
                    scale,
                    slidingWindow,
                    logitSoftcap.GetValueOrDefault(0.0f),
                    logitSoftcap.HasValue,
                    pReq,
                    &rawO,
                    &rawLse,
                    &rcpt
                );
                if (st != 0u) return SynopResult<FlashAttnOutput>.FromLastError(st);
                return SynopResult<FlashAttnOutput>.Ok(
                    new FlashAttnOutput(new Tensor(rawO), new Tensor(rawLse), new FlashAttnReceipt(&rcpt))
                );
            }
        }

        // ========================================================================
        // 4. Core Tensor Ops, Broadcast, Cmp, Activations, Unary Math & MaskSafe Ops
        // ========================================================================

        public static unsafe SynopResult<Tensor> BinaryBroadcast(Tensor a, Tensor b, BinaryOp op)
        {
            if (a == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            if (b == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "b is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_binary_broadcast(a.RawHandle, b.RawHandle, (uint)op, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> CmpBroadcast(Tensor a, Tensor b, CmpOp op)
        {
            if (a == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            if (b == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "b is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_cmp_broadcast(a.RawHandle, b.RawHandle, (uint)op, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> MaskedFill(Tensor x, Tensor mask, float value)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (mask == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "mask is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_masked_fill(x.RawHandle, mask.RawHandle, value, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Activation(
            Tensor x,
            ActivationOp op,
            float param1 = 0.0f,
            float param2 = 0.0f)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_activation(x.RawHandle, (uint)op, param1, param2, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> UnaryMath(
            Tensor x,
            UnaryOp op,
            float param1 = 0.0f,
            float param2 = 0.0f)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_unary_math(x.RawHandle, (uint)op, param1, param2, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Swiglu(Tensor gate, Tensor up)
        {
            if (gate == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "gate is null");
            if (up == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "up is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_swiglu(gate.RawHandle, up.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Geglu(Tensor gate, Tensor up)
        {
            if (gate == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "gate is null");
            if (up == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "up is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_geglu(gate.RawHandle, up.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Prelu(Tensor x, Tensor weight)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (weight == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "weight is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_prelu(x.RawHandle, weight.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Embedding(Tensor table, Tensor ids)
        {
            if (table == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "table is null");
            if (ids == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "ids is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_embedding(table.RawHandle, ids.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> AddBias(Tensor x, Tensor bias, nuint axis)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (bias == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "bias is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_add_bias(x.RawHandle, bias.RawHandle, axis, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Dropout(Tensor x, float p, ulong seed)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_dropout(x.RawHandle, p, seed, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> ApplyAdditiveMask(Tensor scores, Tensor mask)
        {
            if (scores == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "scores is null");
            if (mask == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "mask is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_apply_additive_mask(scores.RawHandle, mask.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> LogSoftmaxMaskSafe(Tensor logits)
        {
            if (logits == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "logits is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_log_softmax_mask_safe(logits.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        // ========================================================================
        // 5. Normalization Ops
        // ========================================================================

        public static unsafe SynopResult<RmsNormOutput> RmsNorm(Tensor x, Tensor weight, float eps = 1e-6f)
        {
            if (x == null) return SynopResult<RmsNormOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (weight == null) return SynopResult<RmsNormOutput>.Err(SynopStatus.ErrNullPointer, "weight is null");
            IntPtr rawY = IntPtr.Zero;
            IntPtr rawRstd = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_rmsnorm(x.RawHandle, weight.RawHandle, eps, &rawY, &rawRstd);
            return st == 0u
                ? SynopResult<RmsNormOutput>.Ok(new RmsNormOutput(new Tensor(rawY), new Tensor(rawRstd)))
                : SynopResult<RmsNormOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<LayerNormOutput> LayerNorm(
            Tensor x,
            Tensor gamma,
            Tensor beta,
            float eps = 1e-5f)
        {
            if (x == null) return SynopResult<LayerNormOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (gamma == null) return SynopResult<LayerNormOutput>.Err(SynopStatus.ErrNullPointer, "gamma is null");
            if (beta == null) return SynopResult<LayerNormOutput>.Err(SynopStatus.ErrNullPointer, "beta is null");
            IntPtr rawY = IntPtr.Zero;
            IntPtr rawMean = IntPtr.Zero;
            IntPtr rawRstd = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_layernorm(
                x.RawHandle,
                gamma.RawHandle,
                beta.RawHandle,
                eps,
                &rawY,
                &rawMean,
                &rawRstd
            );
            return st == 0u
                ? SynopResult<LayerNormOutput>.Ok(
                    new LayerNormOutput(new Tensor(rawY), new Tensor(rawMean), new Tensor(rawRstd))
                )
                : SynopResult<LayerNormOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<GroupNormOutput> GroupNorm(
            Tensor x,
            Tensor gamma,
            Tensor beta,
            nuint numGroups,
            float eps = 1e-5f)
        {
            if (x == null) return SynopResult<GroupNormOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (gamma == null) return SynopResult<GroupNormOutput>.Err(SynopStatus.ErrNullPointer, "gamma is null");
            if (beta == null) return SynopResult<GroupNormOutput>.Err(SynopStatus.ErrNullPointer, "beta is null");
            IntPtr rawY = IntPtr.Zero;
            IntPtr rawMean = IntPtr.Zero;
            IntPtr rawRstd = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_groupnorm(
                x.RawHandle,
                gamma.RawHandle,
                beta.RawHandle,
                numGroups,
                eps,
                &rawY,
                &rawMean,
                &rawRstd
            );
            return st == 0u
                ? SynopResult<GroupNormOutput>.Ok(
                    new GroupNormOutput(new Tensor(rawY), new Tensor(rawMean), new Tensor(rawRstd))
                )
                : SynopResult<GroupNormOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<BatchNorm2dOutput> BatchNorm2d(
            Tensor x,
            Tensor gamma,
            Tensor beta,
            Tensor runningMean,
            Tensor runningVar,
            bool isTrain = true,
            float momentum = 0.1f,
            float eps = 1e-5f)
        {
            if (x == null) return SynopResult<BatchNorm2dOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (gamma == null) return SynopResult<BatchNorm2dOutput>.Err(SynopStatus.ErrNullPointer, "gamma is null");
            if (beta == null) return SynopResult<BatchNorm2dOutput>.Err(SynopStatus.ErrNullPointer, "beta is null");
            if (runningMean == null) return SynopResult<BatchNorm2dOutput>.Err(SynopStatus.ErrNullPointer, "runningMean is null");
            if (runningVar == null) return SynopResult<BatchNorm2dOutput>.Err(SynopStatus.ErrNullPointer, "runningVar is null");

            IntPtr rawY = IntPtr.Zero;
            IntPtr rawSm = IntPtr.Zero;
            IntPtr rawSr = IntPtr.Zero;
            IntPtr rawNrm = IntPtr.Zero;
            IntPtr rawNrv = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_batchnorm2d(
                x.RawHandle,
                gamma.RawHandle,
                beta.RawHandle,
                runningMean.RawHandle,
                runningVar.RawHandle,
                isTrain,
                momentum,
                eps,
                &rawY,
                &rawSm,
                &rawSr,
                &rawNrm,
                &rawNrv
            );
            return st == 0u
                ? SynopResult<BatchNorm2dOutput>.Ok(
                    new BatchNorm2dOutput(
                        new Tensor(rawY),
                        new Tensor(rawSm),
                        new Tensor(rawSr),
                        new Tensor(rawNrm),
                        new Tensor(rawNrv)
                    )
                )
                : SynopResult<BatchNorm2dOutput>.FromLastError(st);
        }

        // ========================================================================
        // 6. Reductions & Shape / Index Ops
        // ========================================================================

        public static unsafe SynopResult<Tensor> SumDim(Tensor x, nuint dim, bool keepdim = false)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_sum_dim(x.RawHandle, dim, keepdim, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> MeanDim(Tensor x, nuint dim, bool keepdim = false)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_mean_dim(x.RawHandle, dim, keepdim, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> VarDim(
            Tensor x,
            nuint dim,
            bool unbiased = true,
            bool keepdim = false)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_var_dim(x.RawHandle, dim, unbiased, keepdim, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> LogSumExpDim(Tensor x, nuint dim, bool keepdim = false)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_logsumexp_dim(x.RawHandle, dim, keepdim, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> ArgmaxDim(Tensor x, nuint dim)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_argmax_dim(x.RawHandle, dim, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> CumsumDim(Tensor x, nuint dim, bool reverse = false)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_cumsum_dim(x.RawHandle, dim, reverse, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<TopkOutput> TopkDim(
            Tensor x,
            nuint k,
            nuint dim,
            bool largest = true)
        {
            if (x == null) return SynopResult<TopkOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr rawV = IntPtr.Zero;
            IntPtr rawI = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_topk_dim(x.RawHandle, k, dim, largest, &rawV, &rawI);
            return st == 0u
                ? SynopResult<TopkOutput>.Ok(new TopkOutput(new Tensor(rawV), new Tensor(rawI)))
                : SynopResult<TopkOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> CatDim(ReadOnlySpan<Tensor> tensors, nuint dim)
        {
            int count = tensors.Length;
            Span<IntPtr> rawPtrs = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawPtrs[i] = tensors[i] != null ? tensors[i].RawHandle : IntPtr.Zero;
            }
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pTensors = rawPtrs)
            {
                uint st = NativeMethodsCompute.synop_compute_cat_dim(pTensors, (nuint)count, dim, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> StackDim(ReadOnlySpan<Tensor> tensors, nuint dim)
        {
            int count = tensors.Length;
            Span<IntPtr> rawPtrs = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawPtrs[i] = tensors[i] != null ? tensors[i].RawHandle : IntPtr.Zero;
            }
            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pTensors = rawPtrs)
            {
                uint st = NativeMethodsCompute.synop_compute_stack_dim(pTensors, (nuint)count, dim, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> SliceDim(Tensor x, nuint dim, nuint start, nuint end)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_slice_dim(x.RawHandle, dim, start, end, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> PermuteNd(Tensor x, ReadOnlySpan<nuint> perm)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            fixed (nuint* pPerm = perm)
            {
                uint st = NativeMethodsCompute.synop_compute_permute_nd(x.RawHandle, pPerm, (nuint)perm.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> IndexSelect(Tensor x, nuint dim, Tensor indices)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (indices == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "indices is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_index_select(x.RawHandle, dim, indices.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> WhereSelect(Tensor mask, Tensor x, Tensor y)
        {
            if (mask == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "mask is null");
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (y == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "y is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_where_select(mask.RawHandle, x.RawHandle, y.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> TrilTriu(Tensor x, int diagonal = 0, bool upper = false)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_tril_triu(x.RawHandle, diagonal, upper, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        // ========================================================================
        // 7. Conv / Pool / Vision Ops
        // ========================================================================

        public static unsafe SynopResult<Tensor> Conv1d(
            Tensor x,
            Tensor w,
            Tensor? bias = null,
            nuint stride = 1,
            nuint padding = 0,
            nuint dilation = 1,
            nuint groups = 1)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (w == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "w is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_conv1d(
                x.RawHandle,
                w.RawHandle,
                bias != null ? bias.RawHandle : IntPtr.Zero,
                stride,
                padding,
                dilation,
                groups,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Conv2d(
            Tensor x,
            Tensor w,
            Tensor? bias = null,
            nuint strideH = 1,
            nuint strideW = 1,
            nuint padH = 0,
            nuint padW = 0,
            nuint dilH = 1,
            nuint dilW = 1,
            nuint groups = 1)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (w == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "w is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_conv2d(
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
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<MaxPool2dOutput> MaxPool2d(
            Tensor x,
            nuint kernelH,
            nuint kernelW,
            nuint strideH,
            nuint strideW,
            nuint padH = 0,
            nuint padW = 0)
        {
            if (x == null) return SynopResult<MaxPool2dOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr rawY = IntPtr.Zero;
            IntPtr rawArg = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_max_pool2d(
                x.RawHandle,
                kernelH,
                kernelW,
                strideH,
                strideW,
                padH,
                padW,
                &rawY,
                &rawArg
            );
            return st == 0u
                ? SynopResult<MaxPool2dOutput>.Ok(new MaxPool2dOutput(new Tensor(rawY), new Tensor(rawArg)))
                : SynopResult<MaxPool2dOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> AvgPool2d(
            Tensor x,
            nuint kernelH,
            nuint kernelW,
            nuint strideH,
            nuint strideW,
            nuint padH = 0,
            nuint padW = 0)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_avg_pool2d(
                x.RawHandle,
                kernelH,
                kernelW,
                strideH,
                strideW,
                padH,
                padW,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> AdaptiveAvgPool2d(Tensor x, nuint outH, nuint outW)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_adaptive_avg_pool2d(x.RawHandle, outH, outW, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Interpolate2d(
            Tensor x,
            nuint outH,
            nuint outW,
            InterpolateMode mode = InterpolateMode.Bilinear,
            bool alignCorners = false)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_interpolate_2d(
                x.RawHandle,
                outH,
                outW,
                (uint)mode,
                alignCorners,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Pad2d(
            Tensor x,
            nuint padLeft,
            nuint padRight,
            nuint padTop,
            nuint padBottom,
            PadMode mode = PadMode.Zero)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_pad_2d(
                x.RawHandle,
                padLeft,
                padRight,
                padTop,
                padBottom,
                (uint)mode,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        // ========================================================================
        // 8. Attention / RoPE / SSM / Quant / MoE / SNN / Spectral
        // ========================================================================

        public static unsafe SynopResult<SdpaOutput> Sdpa(
            Tensor q,
            Tensor k,
            Tensor v,
            bool isCausal = false)
        {
            if (q == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "q is null");
            if (k == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "k is null");
            if (v == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "v is null");
            IntPtr rawO = IntPtr.Zero;
            IntPtr rawLse = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_sdpa(
                q.RawHandle,
                k.RawHandle,
                v.RawHandle,
                isCausal,
                &rawO,
                &rawLse
            );
            return st == 0u
                ? SynopResult<SdpaOutput>.Ok(new SdpaOutput(new Tensor(rawO), new Tensor(rawLse)))
                : SynopResult<SdpaOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Rope(Tensor x, float theta = 10000.0f, nuint posOffset = 0)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_rope(x.RawHandle, theta, posOffset, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<SsmScanOutput> SsmScan(Tensor x, Tensor a, Tensor bIn, Tensor cOut)
        {
            if (x == null) return SynopResult<SsmScanOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (a == null) return SynopResult<SsmScanOutput>.Err(SynopStatus.ErrNullPointer, "a is null");
            if (bIn == null) return SynopResult<SsmScanOutput>.Err(SynopStatus.ErrNullPointer, "bIn is null");
            if (cOut == null) return SynopResult<SsmScanOutput>.Err(SynopStatus.ErrNullPointer, "cOut is null");
            IntPtr rawY = IntPtr.Zero;
            IntPtr rawH = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_ssm_scan(
                x.RawHandle,
                a.RawHandle,
                bIn.RawHandle,
                cOut.RawHandle,
                &rawY,
                &rawH
            );
            return st == 0u
                ? SynopResult<SsmScanOutput>.Ok(new SsmScanOutput(new Tensor(rawY), new Tensor(rawH)))
                : SynopResult<SsmScanOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> QuantizedLinearQ4_0(
            Tensor x,
            ReadOnlySpan<float> weightsF32,
            nuint outFeatures,
            nuint inFeatures)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            fixed (float* pWeights = weightsF32)
            {
                uint st = NativeMethodsCompute.synop_compute_quantized_linear_q4_0(
                    x.RawHandle,
                    pWeights,
                    (nuint)weightsF32.Length,
                    outFeatures,
                    inFeatures,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<LifStepOutput> LifStep(
            Tensor x,
            Tensor vPrev,
            float beta,
            float threshold)
        {
            if (x == null) return SynopResult<LifStepOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (vPrev == null) return SynopResult<LifStepOutput>.Err(SynopStatus.ErrNullPointer, "vPrev is null");
            IntPtr rawSpikes = IntPtr.Zero;
            IntPtr rawVNext = IntPtr.Zero;
            IntPtr rawVPre = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_lif_step(
                x.RawHandle,
                vPrev.RawHandle,
                beta,
                threshold,
                &rawSpikes,
                &rawVNext,
                &rawVPre
            );
            return st == 0u
                ? SynopResult<LifStepOutput>.Ok(
                    new LifStepOutput(new Tensor(rawSpikes), new Tensor(rawVNext), new Tensor(rawVPre))
                )
                : SynopResult<LifStepOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<AelifParams> DefaultAelifParams()
        {
            SynopAelifParamsNative raw = default;
            uint st = NativeMethodsCompute.synop_compute_aelif_params_default(&raw);
            return st == 0u
                ? SynopResult<AelifParams>.Ok(new AelifParams(raw))
                : SynopResult<AelifParams>.FromLastError(st);
        }

        public static unsafe SynopResult<AelifStepOutput> AelifStep(
            Tensor current,
            Tensor vPrev,
            Tensor wPrev,
            AelifParams parameters)
        {
            if (current == null) return SynopResult<AelifStepOutput>.Err(SynopStatus.ErrNullPointer, "current is null");
            if (vPrev == null) return SynopResult<AelifStepOutput>.Err(SynopStatus.ErrNullPointer, "vPrev is null");
            if (wPrev == null) return SynopResult<AelifStepOutput>.Err(SynopStatus.ErrNullPointer, "wPrev is null");

            SynopAelifParamsNative nativeParams = parameters.ToNative();
            IntPtr rawSpikes = IntPtr.Zero;
            IntPtr rawVNext = IntPtr.Zero;
            IntPtr rawWNext = IntPtr.Zero;
            IntPtr rawVPre = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_aelif_step(
                current.RawHandle,
                vPrev.RawHandle,
                wPrev.RawHandle,
                &nativeParams,
                &rawSpikes,
                &rawVNext,
                &rawWNext,
                &rawVPre
            );
            return st == 0u
                ? SynopResult<AelifStepOutput>.Ok(
                    new AelifStepOutput(
                        new Tensor(rawSpikes),
                        new Tensor(rawVNext),
                        new Tensor(rawWNext),
                        new Tensor(rawVPre)
                    )
                )
                : SynopResult<AelifStepOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> MoeTopkPermute(Tensor x, Tensor srcTokens)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (srcTokens == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "srcTokens is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_moe_topk_permute(x.RawHandle, srcTokens.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> MoeUnpermuteCombine(
            Tensor expertOut,
            Tensor srcTokens,
            Tensor weights,
            nuint numTokens)
        {
            if (expertOut == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "expertOut is null");
            if (srcTokens == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "srcTokens is null");
            if (weights == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "weights is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_moe_unpermute_combine(
                expertOut.RawHandle,
                srcTokens.RawHandle,
                weights.RawHandle,
                numTokens,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        /// <summary>Zero-GC 1D FFT into caller-supplied Complex64 output span.</summary>
        public static unsafe SynopUnitResult Fft1dInto(
            ReadOnlySpan<Complex64> input,
            Span<Complex64> output,
            bool inverse = false)
        {
            fixed (Complex64* pIn = input)
            fixed (Complex64* pOut = output)
            {
                uint st = NativeMethodsCompute.synop_compute_fft_1d(
                    (SynopComplex64Native*)pIn,
                    (nuint)input.Length,
                    inverse,
                    (SynopComplex64Native*)pOut,
                    (nuint)output.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<Complex64[]> Fft1d(ReadOnlySpan<Complex64> input, bool inverse = false)
        {
            Complex64[] buf = new Complex64[input.Length];
            SynopUnitResult st = Fft1dInto(input, buf, inverse);
            return st.IsOk ? SynopResult<Complex64[]>.Ok(buf) : SynopResult<Complex64[]>.Err(st.Error);
        }

        public static unsafe SynopResult<TttInnerStepOutput> TttLinearInnerStep(
            Tensor xk,
            Tensor xv,
            Tensor xq,
            Tensor wFast,
            Tensor bFast,
            ReadOnlySpan<float> eta,
            float eps = 1e-5f)
        {
            if (xk == null) return SynopResult<TttInnerStepOutput>.Err(SynopStatus.ErrNullPointer, "xk is null");
            if (xv == null) return SynopResult<TttInnerStepOutput>.Err(SynopStatus.ErrNullPointer, "xv is null");
            if (xq == null) return SynopResult<TttInnerStepOutput>.Err(SynopStatus.ErrNullPointer, "xq is null");
            if (wFast == null) return SynopResult<TttInnerStepOutput>.Err(SynopStatus.ErrNullPointer, "wFast is null");
            if (bFast == null) return SynopResult<TttInnerStepOutput>.Err(SynopStatus.ErrNullPointer, "bFast is null");

            IntPtr rawY = IntPtr.Zero;
            IntPtr rawWn = IntPtr.Zero;
            IntPtr rawBn = IntPtr.Zero;
            fixed (float* pEta = eta)
            {
                uint st = NativeMethodsCompute.synop_compute_ttt_linear_inner_step(
                    xk.RawHandle,
                    xv.RawHandle,
                    xq.RawHandle,
                    wFast.RawHandle,
                    bFast.RawHandle,
                    pEta,
                    (nuint)eta.Length,
                    eps,
                    &rawY,
                    &rawWn,
                    &rawBn
                );
                return st == 0u
                    ? SynopResult<TttInnerStepOutput>.Ok(
                        new TttInnerStepOutput(new Tensor(rawY), new Tensor(rawWn), new Tensor(rawBn))
                    )
                    : SynopResult<TttInnerStepOutput>.FromLastError(st);
            }
        }

        // ========================================================================
        // 9. Loss Forward + Backward
        // ========================================================================

        public static unsafe SynopResult<LossGradOutput> CrossEntropyFwdBwd(Tensor logits, Tensor targets)
        {
            if (logits == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "logits is null");
            if (targets == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "targets is null");
            float loss = 0.0f;
            IntPtr rawGrad = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_cross_entropy_fwd_bwd(
                logits.RawHandle,
                targets.RawHandle,
                &loss,
                &rawGrad
            );
            return st == 0u
                ? SynopResult<LossGradOutput>.Ok(new LossGradOutput(loss, new Tensor(rawGrad)))
                : SynopResult<LossGradOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<LossGradOutput> MseLossFwdBwd(Tensor pred, Tensor target)
        {
            if (pred == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "pred is null");
            if (target == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "target is null");
            float loss = 0.0f;
            IntPtr rawGrad = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_mse_loss_fwd_bwd(
                pred.RawHandle,
                target.RawHandle,
                &loss,
                &rawGrad
            );
            return st == 0u
                ? SynopResult<LossGradOutput>.Ok(new LossGradOutput(loss, new Tensor(rawGrad)))
                : SynopResult<LossGradOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<LossGradOutput> L1LossFwdBwd(Tensor pred, Tensor target)
        {
            if (pred == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "pred is null");
            if (target == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "target is null");
            float loss = 0.0f;
            IntPtr rawGrad = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_l1_loss_fwd_bwd(
                pred.RawHandle,
                target.RawHandle,
                &loss,
                &rawGrad
            );
            return st == 0u
                ? SynopResult<LossGradOutput>.Ok(new LossGradOutput(loss, new Tensor(rawGrad)))
                : SynopResult<LossGradOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<LossGradOutput> HuberLossFwdBwd(
            Tensor pred,
            Tensor target,
            float delta = 1.0f)
        {
            if (pred == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "pred is null");
            if (target == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "target is null");
            float loss = 0.0f;
            IntPtr rawGrad = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_huber_loss_fwd_bwd(
                pred.RawHandle,
                target.RawHandle,
                delta,
                &loss,
                &rawGrad
            );
            return st == 0u
                ? SynopResult<LossGradOutput>.Ok(new LossGradOutput(loss, new Tensor(rawGrad)))
                : SynopResult<LossGradOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<LossGradOutput> BceWithLogitsFwdBwd(Tensor logits, Tensor targets)
        {
            if (logits == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "logits is null");
            if (targets == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "targets is null");
            float loss = 0.0f;
            IntPtr rawGrad = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_bce_with_logits_fwd_bwd(
                logits.RawHandle,
                targets.RawHandle,
                &loss,
                &rawGrad
            );
            return st == 0u
                ? SynopResult<LossGradOutput>.Ok(new LossGradOutput(loss, new Tensor(rawGrad)))
                : SynopResult<LossGradOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<LossGradOutput> KlDivFwdBwd(Tensor logProbs, Tensor targetProbs)
        {
            if (logProbs == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "logProbs is null");
            if (targetProbs == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "targetProbs is null");
            float loss = 0.0f;
            IntPtr rawGrad = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_kl_div_fwd_bwd(
                logProbs.RawHandle,
                targetProbs.RawHandle,
                &loss,
                &rawGrad
            );
            return st == 0u
                ? SynopResult<LossGradOutput>.Ok(new LossGradOutput(loss, new Tensor(rawGrad)))
                : SynopResult<LossGradOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<LossGradOutput> SmoothL1LossFwdBwd(
            Tensor pred,
            Tensor target,
            float beta = 1.0f,
            LossReduction reduction = LossReduction.Mean)
        {
            if (pred == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "pred is null");
            if (target == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "target is null");
            float loss = 0.0f;
            IntPtr rawGrad = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_smooth_l1_loss_fwd_bwd(
                pred.RawHandle,
                target.RawHandle,
                beta,
                (uint)reduction,
                &loss,
                &rawGrad
            );
            return st == 0u
                ? SynopResult<LossGradOutput>.Ok(new LossGradOutput(loss, new Tensor(rawGrad)))
                : SynopResult<LossGradOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<LossGradOutput> NllLossFwdBwd(
            Tensor logProbs,
            Tensor targets,
            long ignoreIndex = -100,
            LossReduction reduction = LossReduction.Mean)
        {
            if (logProbs == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "logProbs is null");
            if (targets == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "targets is null");
            float loss = 0.0f;
            IntPtr rawGrad = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_nll_loss_fwd_bwd(
                logProbs.RawHandle,
                targets.RawHandle,
                ignoreIndex,
                (uint)reduction,
                &loss,
                &rawGrad
            );
            return st == 0u
                ? SynopResult<LossGradOutput>.Ok(new LossGradOutput(loss, new Tensor(rawGrad)))
                : SynopResult<LossGradOutput>.FromLastError(st);
        }

        // ========================================================================
        // 10. Standalone Backward & Fused Optimizers
        // ========================================================================

        public static unsafe SynopResult<Tensor> UnaryMathBwd(
            Tensor dy,
            Tensor x,
            UnaryOp op,
            float param1 = 0.0f,
            float param2 = 0.0f)
        {
            if (dy == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_unary_math_bwd(
                dy.RawHandle,
                x.RawHandle,
                (uint)op,
                param1,
                param2,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<LayerNormBwdOutput> LayerNormBwd(
            Tensor dy,
            Tensor x,
            Tensor gamma,
            Tensor mean,
            Tensor rstd)
        {
            if (dy == null) return SynopResult<LayerNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (x == null) return SynopResult<LayerNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (gamma == null) return SynopResult<LayerNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "gamma is null");
            if (mean == null) return SynopResult<LayerNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "mean is null");
            if (rstd == null) return SynopResult<LayerNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "rstd is null");

            IntPtr rawDx = IntPtr.Zero;
            IntPtr rawDg = IntPtr.Zero;
            IntPtr rawDb = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_layernorm_bwd(
                dy.RawHandle,
                x.RawHandle,
                gamma.RawHandle,
                mean.RawHandle,
                rstd.RawHandle,
                &rawDx,
                &rawDg,
                &rawDb
            );
            return st == 0u
                ? SynopResult<LayerNormBwdOutput>.Ok(
                    new LayerNormBwdOutput(new Tensor(rawDx), new Tensor(rawDg), new Tensor(rawDb))
                )
                : SynopResult<LayerNormBwdOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<SdpaBwdOutput> SdpaBwd(
            Tensor doT,
            Tensor q,
            Tensor k,
            Tensor v,
            Tensor o,
            Tensor lse,
            bool isCausal = false)
        {
            if (doT == null) return SynopResult<SdpaBwdOutput>.Err(SynopStatus.ErrNullPointer, "doT is null");
            if (q == null) return SynopResult<SdpaBwdOutput>.Err(SynopStatus.ErrNullPointer, "q is null");
            if (k == null) return SynopResult<SdpaBwdOutput>.Err(SynopStatus.ErrNullPointer, "k is null");
            if (v == null) return SynopResult<SdpaBwdOutput>.Err(SynopStatus.ErrNullPointer, "v is null");
            if (o == null) return SynopResult<SdpaBwdOutput>.Err(SynopStatus.ErrNullPointer, "o is null");
            if (lse == null) return SynopResult<SdpaBwdOutput>.Err(SynopStatus.ErrNullPointer, "lse is null");

            IntPtr rawDq = IntPtr.Zero;
            IntPtr rawDk = IntPtr.Zero;
            IntPtr rawDv = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_sdpa_bwd(
                doT.RawHandle,
                q.RawHandle,
                k.RawHandle,
                v.RawHandle,
                o.RawHandle,
                lse.RawHandle,
                isCausal,
                &rawDq,
                &rawDk,
                &rawDv
            );
            return st == 0u
                ? SynopResult<SdpaBwdOutput>.Ok(
                    new SdpaBwdOutput(new Tensor(rawDq), new Tensor(rawDk), new Tensor(rawDv))
                )
                : SynopResult<SdpaBwdOutput>.FromLastError(st);
        }

        public static SynopUnitResult AdamwStep(
            Tensor param,
            Tensor grad,
            Tensor m,
            Tensor v,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            uint step)
        {
            if (param == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "param is null"));
            if (grad == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            if (m == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "m is null"));
            if (v == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "v is null"));

            uint st = NativeMethodsCompute.synop_compute_adamw_step(
                param.RawHandle,
                grad.RawHandle,
                m.RawHandle,
                v.RawHandle,
                lr,
                beta1,
                beta2,
                eps,
                weightDecay,
                step
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public static SynopUnitResult AdamFusedStep(
            Tensor param,
            Tensor grad,
            Tensor m,
            Tensor v,
            Tensor? vMax,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            bool decoupledWd,
            uint step)
        {
            if (param == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "param is null"));
            if (grad == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            if (m == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "m is null"));
            if (v == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "v is null"));

            uint st = NativeMethodsCompute.synop_compute_adam_fused_step(
                param.RawHandle,
                grad.RawHandle,
                m.RawHandle,
                v.RawHandle,
                vMax != null ? vMax.RawHandle : IntPtr.Zero,
                lr,
                beta1,
                beta2,
                eps,
                weightDecay,
                decoupledWd,
                step
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public static SynopUnitResult SgdFusedStep(
            Tensor param,
            Tensor grad,
            Tensor vel,
            float lr,
            float momentum,
            float dampening,
            float weightDecay,
            bool nesterov,
            uint step)
        {
            if (param == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "param is null"));
            if (grad == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            if (vel == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "vel is null"));

            uint st = NativeMethodsCompute.synop_compute_sgd_fused_step(
                param.RawHandle,
                grad.RawHandle,
                vel.RawHandle,
                lr,
                momentum,
                dampening,
                weightDecay,
                nesterov,
                step
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public static unsafe SynopResult<double> L2NormSqF32(Tensor x)
        {
            if (x == null) return SynopResult<double>.Err(SynopStatus.ErrNullPointer, "x is null");
            double normSq = 0.0;
            uint st = NativeMethodsCompute.synop_compute_l2_norm_sq_f32(x.RawHandle, &normSq);
            return st == 0u ? SynopResult<double>.Ok(normSq) : SynopResult<double>.FromLastError(st);
        }

        public static SynopUnitResult ScaleInplaceF32(Tensor dst, float scale)
        {
            if (dst == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "dst is null"));
            uint st = NativeMethodsCompute.synop_compute_scale_inplace_f32(dst.RawHandle, scale);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        // ========================================================================
        // 10b. Additional Fused Optimizers
        // ========================================================================

        public static SynopUnitResult RmspropFusedStep(
            Tensor param,
            Tensor grad,
            Tensor v,
            Tensor buf,
            Tensor gAvg,
            float lr,
            float alpha = 0.99f,
            float eps = 1e-8f,
            float weightDecay = 0.0f,
            float momentum = 0.0f,
            bool centered = false)
        {
            if (param == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "param is null"));
            if (grad == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            if (v == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "v is null"));
            if (buf == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "buf is null"));
            if (gAvg == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "gAvg is null"));

            uint st = NativeMethodsCompute.synop_compute_rmsprop_fused_step(
                param.RawHandle,
                grad.RawHandle,
                v.RawHandle,
                buf.RawHandle,
                gAvg.RawHandle,
                lr,
                alpha,
                eps,
                weightDecay,
                momentum,
                centered
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public static SynopUnitResult AdagradFusedStep(
            Tensor param,
            Tensor grad,
            Tensor sumSq,
            float lr,
            float lrDecay,
            float weightDecay,
            float eps,
            uint step)
        {
            if (param == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "param is null"));
            if (grad == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            if (sumSq == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "sumSq is null"));

            uint st = NativeMethodsCompute.synop_compute_adagrad_fused_step(
                param.RawHandle,
                grad.RawHandle,
                sumSq.RawHandle,
                lr,
                lrDecay,
                weightDecay,
                eps,
                step
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public static SynopUnitResult AdadeltaFusedStep(
            Tensor param,
            Tensor grad,
            Tensor sqAvg,
            Tensor accDelta,
            float lr,
            float rho = 0.9f,
            float eps = 1e-6f,
            float weightDecay = 0.0f)
        {
            if (param == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "param is null"));
            if (grad == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            if (sqAvg == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "sqAvg is null"));
            if (accDelta == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "accDelta is null"));

            uint st = NativeMethodsCompute.synop_compute_adadelta_fused_step(
                param.RawHandle,
                grad.RawHandle,
                sqAvg.RawHandle,
                accDelta.RawHandle,
                lr,
                rho,
                eps,
                weightDecay
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public static SynopUnitResult NadamFusedStep(
            Tensor param,
            Tensor grad,
            Tensor m,
            Tensor v,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            float muT,
            float muNext,
            float prodMuT,
            float prodMuNext,
            uint step)
        {
            if (param == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "param is null"));
            if (grad == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            if (m == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "m is null"));
            if (v == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "v is null"));

            uint st = NativeMethodsCompute.synop_compute_nadam_fused_step(
                param.RawHandle,
                grad.RawHandle,
                m.RawHandle,
                v.RawHandle,
                lr,
                beta1,
                beta2,
                eps,
                weightDecay,
                muT,
                muNext,
                prodMuT,
                prodMuNext,
                step
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public static SynopUnitResult RadamFusedStep(
            Tensor param,
            Tensor grad,
            Tensor m,
            Tensor v,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            uint step)
        {
            if (param == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "param is null"));
            if (grad == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            if (m == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "m is null"));
            if (v == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "v is null"));

            uint st = NativeMethodsCompute.synop_compute_radam_fused_step(
                param.RawHandle,
                grad.RawHandle,
                m.RawHandle,
                v.RawHandle,
                lr,
                beta1,
                beta2,
                eps,
                weightDecay,
                step
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public static SynopUnitResult LionFusedStep(
            Tensor param,
            Tensor grad,
            Tensor m,
            float lr,
            float beta1 = 0.9f,
            float beta2 = 0.99f,
            float weightDecay = 0.0f)
        {
            if (param == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "param is null"));
            if (grad == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            if (m == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "m is null"));

            uint st = NativeMethodsCompute.synop_compute_lion_fused_step(
                param.RawHandle,
                grad.RawHandle,
                m.RawHandle,
                lr,
                beta1,
                beta2,
                weightDecay
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public static SynopUnitResult AdafactorStep(
            Tensor param,
            Tensor grad,
            Tensor vRow,
            Tensor? vCol,
            float lr,
            float beta2T,
            float eps1 = 1e-30f,
            float clipThreshold = 1.0f,
            float weightDecay = 0.0f)
        {
            if (param == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "param is null"));
            if (grad == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            if (vRow == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "vRow is null"));

            uint st = NativeMethodsCompute.synop_compute_adafactor_step(
                param.RawHandle,
                grad.RawHandle,
                vRow.RawHandle,
                vCol != null ? vCol.RawHandle : IntPtr.Zero,
                lr,
                beta2T,
                eps1,
                clipThreshold,
                weightDecay
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        // ========================================================================
        // 10c. Additional Math / Shape / Reduction / Cast / FFT / Conv / Losses
        // ========================================================================

        public static unsafe SynopResult<Tensor> GatherDim(Tensor x, nuint dim, Tensor indices)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (indices == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "indices is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_gather_dim(x.RawHandle, dim, indices.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> ScatterAddDim(
            ReadOnlySpan<long> outDims,
            nuint dim,
            Tensor indices,
            Tensor src)
        {
            if (indices == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "indices is null");
            if (src == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "src is null");
            IntPtr raw = IntPtr.Zero;
            fixed (long* pDims = outDims)
            {
                uint st = NativeMethodsCompute.synop_compute_scatter_add_dim(
                    pDims,
                    (nuint)outDims.Length,
                    dim,
                    indices.RawHandle,
                    src.RawHandle,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<MaxMinOutput> MaxMinDim(
            Tensor x,
            nuint dim,
            bool isMax = true,
            bool keepdim = false)
        {
            if (x == null) return SynopResult<MaxMinOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr rawV = IntPtr.Zero;
            IntPtr rawI = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_max_min_dim(
                x.RawHandle,
                dim,
                isMax,
                keepdim,
                &rawV,
                &rawI
            );
            return st == 0u
                ? SynopResult<MaxMinOutput>.Ok(new MaxMinOutput(new Tensor(rawV), new Tensor(rawI)))
                : SynopResult<MaxMinOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Transpose12(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_transpose_12(x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        /// <summary>Zero-GC 2D FFT into caller-supplied Complex64 output span.</summary>
        public static unsafe SynopUnitResult Fft2dInto(
            ReadOnlySpan<Complex64> input,
            nuint rows,
            nuint cols,
            Span<Complex64> output,
            bool inverse = false)
        {
            fixed (Complex64* pIn = input)
            fixed (Complex64* pOut = output)
            {
                uint st = NativeMethodsCompute.synop_compute_fft_2d(
                    (SynopComplex64Native*)pIn,
                    (nuint)input.Length,
                    rows,
                    cols,
                    inverse,
                    (SynopComplex64Native*)pOut,
                    (nuint)output.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<Complex64[]> Fft2d(
            ReadOnlySpan<Complex64> input,
            nuint rows,
            nuint cols,
            bool inverse = false)
        {
            Complex64[] buf = new Complex64[input.Length];
            SynopUnitResult st = Fft2dInto(input, rows, cols, buf, inverse);
            return st.IsOk ? SynopResult<Complex64[]>.Ok(buf) : SynopResult<Complex64[]>.Err(st.Error);
        }

        public static unsafe SynopResult<Tensor> CastF32ToBf16(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_cast_f32_to_bf16(x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> CastBf16ToF32(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_cast_bf16_to_f32(x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> LogSoftmax(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_log_softmax(x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Conv3d(
            Tensor x,
            Tensor w,
            Tensor? bias = null,
            nuint strideD = 1,
            nuint strideH = 1,
            nuint strideW = 1,
            nuint padD = 0,
            nuint padH = 0,
            nuint padW = 0)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (w == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "w is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_conv3d(
                x.RawHandle,
                w.RawHandle,
                bias != null ? bias.RawHandle : IntPtr.Zero,
                strideD,
                strideH,
                strideW,
                padD,
                padH,
                padW,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> ConvTranspose2d(
            Tensor x,
            Tensor w,
            Tensor? bias = null,
            nuint strideH = 1,
            nuint strideW = 1,
            nuint padH = 0,
            nuint padW = 0)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (w == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "w is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_conv_transpose2d(
                x.RawHandle,
                w.RawHandle,
                bias != null ? bias.RawHandle : IntPtr.Zero,
                strideH,
                strideW,
                padH,
                padW,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<LossGradOutput> CtcLossFwdBwd(
            Tensor logits,
            ReadOnlySpan<uint> targetsFlat,
            ReadOnlySpan<nuint> targetLengths,
            uint blank = 0u)
        {
            if (logits == null) return SynopResult<LossGradOutput>.Err(SynopStatus.ErrNullPointer, "logits is null");
            float loss = 0.0f;
            IntPtr rawGrad = IntPtr.Zero;
            fixed (uint* pTargets = targetsFlat)
            fixed (nuint* pLens = targetLengths)
            {
                uint st = NativeMethodsCompute.synop_compute_ctc_loss_fwd_bwd(
                    logits.RawHandle,
                    pTargets,
                    (nuint)targetsFlat.Length,
                    pLens,
                    (nuint)targetLengths.Length,
                    blank,
                    &loss,
                    &rawGrad
                );
                return st == 0u
                    ? SynopResult<LossGradOutput>.Ok(new LossGradOutput(loss, new Tensor(rawGrad)))
                    : SynopResult<LossGradOutput>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<LossDualGradOutput> CosineEmbeddingLossFwdBwd(
            Tensor x1,
            Tensor x2,
            Tensor ySign,
            float margin = 0.0f,
            float eps = 1e-8f)
        {
            if (x1 == null) return SynopResult<LossDualGradOutput>.Err(SynopStatus.ErrNullPointer, "x1 is null");
            if (x2 == null) return SynopResult<LossDualGradOutput>.Err(SynopStatus.ErrNullPointer, "x2 is null");
            if (ySign == null) return SynopResult<LossDualGradOutput>.Err(SynopStatus.ErrNullPointer, "ySign is null");

            float loss = 0.0f;
            IntPtr rawDx1 = IntPtr.Zero;
            IntPtr rawDx2 = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_cosine_embedding_loss_fwd_bwd(
                x1.RawHandle,
                x2.RawHandle,
                ySign.RawHandle,
                margin,
                eps,
                &loss,
                &rawDx1,
                &rawDx2
            );
            return st == 0u
                ? SynopResult<LossDualGradOutput>.Ok(
                    new LossDualGradOutput(loss, new Tensor(rawDx1), new Tensor(rawDx2))
                )
                : SynopResult<LossDualGradOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<LossDualGradOutput> MarginRankingLossFwdBwd(
            Tensor x1,
            Tensor x2,
            Tensor ySign,
            float margin = 0.0f)
        {
            if (x1 == null) return SynopResult<LossDualGradOutput>.Err(SynopStatus.ErrNullPointer, "x1 is null");
            if (x2 == null) return SynopResult<LossDualGradOutput>.Err(SynopStatus.ErrNullPointer, "x2 is null");
            if (ySign == null) return SynopResult<LossDualGradOutput>.Err(SynopStatus.ErrNullPointer, "ySign is null");

            float loss = 0.0f;
            IntPtr rawDx1 = IntPtr.Zero;
            IntPtr rawDx2 = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_margin_ranking_loss_fwd_bwd(
                x1.RawHandle,
                x2.RawHandle,
                ySign.RawHandle,
                margin,
                &loss,
                &rawDx1,
                &rawDx2
            );
            return st == 0u
                ? SynopResult<LossDualGradOutput>.Ok(
                    new LossDualGradOutput(loss, new Tensor(rawDx1), new Tensor(rawDx2))
                )
                : SynopResult<LossDualGradOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<TripletLossGradOutput> TripletMarginLossFwdBwd(
            Tensor anchor,
            Tensor positive,
            Tensor negative,
            float margin = 1.0f,
            float eps = 1e-6f)
        {
            if (anchor == null) return SynopResult<TripletLossGradOutput>.Err(SynopStatus.ErrNullPointer, "anchor is null");
            if (positive == null) return SynopResult<TripletLossGradOutput>.Err(SynopStatus.ErrNullPointer, "positive is null");
            if (negative == null) return SynopResult<TripletLossGradOutput>.Err(SynopStatus.ErrNullPointer, "negative is null");

            float loss = 0.0f;
            IntPtr rawDa = IntPtr.Zero;
            IntPtr rawDp = IntPtr.Zero;
            IntPtr rawDn = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_triplet_margin_loss_fwd_bwd(
                anchor.RawHandle,
                positive.RawHandle,
                negative.RawHandle,
                margin,
                eps,
                &loss,
                &rawDa,
                &rawDp,
                &rawDn
            );
            return st == 0u
                ? SynopResult<TripletLossGradOutput>.Ok(
                    new TripletLossGradOutput(loss, new Tensor(rawDa), new Tensor(rawDp), new Tensor(rawDn))
                )
                : SynopResult<TripletLossGradOutput>.FromLastError(st);
        }

        // ========================================================================
        // 10d. Additional Attention / Sequence / RNG Kernels
        // ========================================================================

        public static unsafe SynopResult<LinearAttnOutput> LinearAttentionRecurrence(
            Tensor q,
            Tensor k,
            Tensor? kErase,
            Tensor v,
            Tensor alpha,
            Tensor beta,
            Tensor? initState = null,
            LinearAttnMode mode = LinearAttnMode.Additive)
        {
            if (q == null) return SynopResult<LinearAttnOutput>.Err(SynopStatus.ErrNullPointer, "q is null");
            if (k == null) return SynopResult<LinearAttnOutput>.Err(SynopStatus.ErrNullPointer, "k is null");
            if (v == null) return SynopResult<LinearAttnOutput>.Err(SynopStatus.ErrNullPointer, "v is null");
            if (alpha == null) return SynopResult<LinearAttnOutput>.Err(SynopStatus.ErrNullPointer, "alpha is null");
            if (beta == null) return SynopResult<LinearAttnOutput>.Err(SynopStatus.ErrNullPointer, "beta is null");

            IntPtr rawY = IntPtr.Zero;
            IntPtr rawState = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_linear_attention_recurrence(
                q.RawHandle,
                k.RawHandle,
                kErase != null ? kErase.RawHandle : IntPtr.Zero,
                v.RawHandle,
                alpha.RawHandle,
                beta.RawHandle,
                initState != null ? initState.RawHandle : IntPtr.Zero,
                (uint)mode,
                &rawY,
                &rawState
            );
            return st == 0u
                ? SynopResult<LinearAttnOutput>.Ok(new LinearAttnOutput(new Tensor(rawY), new Tensor(rawState)))
                : SynopResult<LinearAttnOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<SdpaOutput> FlashAttnVarlen(
            Tensor q,
            Tensor k,
            Tensor v,
            Tensor cuSeqlensQ,
            Tensor cuSeqlensK,
            float scale = 0.0f,
            bool isCausal = false,
            nuint slidingWindow = 0,
            float? logitSoftcap = null)
        {
            if (q == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "q is null");
            if (k == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "k is null");
            if (v == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "v is null");
            if (cuSeqlensQ == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "cuSeqlensQ is null");
            if (cuSeqlensK == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "cuSeqlensK is null");

            IntPtr rawO = IntPtr.Zero;
            IntPtr rawLse = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_flash_attn_varlen(
                q.RawHandle,
                k.RawHandle,
                v.RawHandle,
                cuSeqlensQ.RawHandle,
                cuSeqlensK.RawHandle,
                scale,
                isCausal,
                slidingWindow,
                logitSoftcap.GetValueOrDefault(0.0f),
                logitSoftcap.HasValue,
                &rawO,
                &rawLse
            );
            return st == 0u
                ? SynopResult<SdpaOutput>.Ok(new SdpaOutput(new Tensor(rawO), new Tensor(rawLse)))
                : SynopResult<SdpaOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<SdpaOutput> PagedAttentionSplitK(
            Tensor q,
            Tensor kCache,
            Tensor vCache,
            Tensor blockTables,
            Tensor contextLens,
            Tensor? kScales = null,
            Tensor? vScales = null,
            float scale = 0.0f,
            nuint numSplits = 1,
            KvCacheStorageMode kvMode = KvCacheStorageMode.F32,
            nuint slidingWindow = 0,
            float? logitSoftcap = null)
        {
            if (q == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "q is null");
            if (kCache == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "kCache is null");
            if (vCache == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "vCache is null");
            if (blockTables == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "blockTables is null");
            if (contextLens == null) return SynopResult<SdpaOutput>.Err(SynopStatus.ErrNullPointer, "contextLens is null");

            IntPtr rawO = IntPtr.Zero;
            IntPtr rawLse = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_paged_attention_splitk(
                q.RawHandle,
                kCache.RawHandle,
                vCache.RawHandle,
                kScales != null ? kScales.RawHandle : IntPtr.Zero,
                vScales != null ? vScales.RawHandle : IntPtr.Zero,
                blockTables.RawHandle,
                contextLens.RawHandle,
                scale,
                numSplits,
                (uint)kvMode,
                slidingWindow,
                logitSoftcap.GetValueOrDefault(0.0f),
                logitSoftcap.HasValue,
                &rawO,
                &rawLse
            );
            return st == 0u
                ? SynopResult<SdpaOutput>.Ok(new SdpaOutput(new Tensor(rawO), new Tensor(rawLse)))
                : SynopResult<SdpaOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> ParallelAssociativeScan(Tensor a, Tensor b)
        {
            if (a == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            if (b == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "b is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_parallel_associative_scan(a.RawHandle, b.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> RandTensor(
            ReadOnlySpan<long> dims,
            Generator? gen = null,
            ulong defaultSeed = 42ul)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (long* pDims = dims)
            {
                uint st = NativeMethodsCompute.synop_compute_rand_tensor(
                    gen != null ? gen.RawHandle : IntPtr.Zero,
                    defaultSeed,
                    pDims,
                    (nuint)dims.Length,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> RandnTensor(
            ReadOnlySpan<long> dims,
            Generator? gen = null,
            ulong defaultSeed = 42ul)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (long* pDims = dims)
            {
                uint st = NativeMethodsCompute.synop_compute_randn_tensor(
                    gen != null ? gen.RawHandle : IntPtr.Zero,
                    defaultSeed,
                    pDims,
                    (nuint)dims.Length,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> BernoulliTensor(
            Tensor probs,
            Generator? gen = null,
            ulong defaultSeed = 42ul)
        {
            if (probs == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "probs is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_bernoulli_tensor(
                gen != null ? gen.RawHandle : IntPtr.Zero,
                defaultSeed,
                probs.RawHandle,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        /// <summary>Zero-GC multinomial row sampling into caller-supplied span (optional Generator).</summary>
        public static unsafe SynopUnitResult MultinomialRowsInto(
            ReadOnlySpan<float> probs2d,
            nuint rows,
            nuint cols,
            nuint numSamples,
            Span<uint> outIndices,
            bool replacement = true,
            Generator? gen = null,
            ulong defaultSeed = 42ul)
        {
            fixed (float* pProbs = probs2d)
            fixed (uint* pOut = outIndices)
            {
                uint st = NativeMethodsCompute.synop_compute_multinomial_rows(
                    gen != null ? gen.RawHandle : IntPtr.Zero,
                    defaultSeed,
                    pProbs,
                    (nuint)probs2d.Length,
                    rows,
                    cols,
                    numSamples,
                    replacement,
                    pOut,
                    (nuint)outIndices.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<uint[]> MultinomialRows(
            ReadOnlySpan<float> probs2d,
            nuint rows,
            nuint cols,
            nuint numSamples,
            bool replacement = true,
            Generator? gen = null,
            ulong defaultSeed = 42ul)
        {
            uint[] buf = new uint[checked((int)(rows * numSamples))];
            SynopUnitResult st = MultinomialRowsInto(
                probs2d,
                rows,
                cols,
                numSamples,
                buf,
                replacement,
                gen,
                defaultSeed
            );
            return st.IsOk ? SynopResult<uint[]>.Ok(buf) : SynopResult<uint[]>.Err(st.Error);
        }

        public static unsafe SynopResult<GumbelSampleOutput> SampleGumbelMaxLogits(
            ReadOnlySpan<float> logits,
            float temperature = 1.0f,
            uint? forbiddenToken = null,
            ulong seed = 42ul)
        {
            uint token = 0u;
            float prob = 0.0f;
            fixed (float* pLogits = logits)
            {
                uint st = NativeMethodsCompute.synop_compute_sample_gumbel_max_logits(
                    pLogits,
                    (nuint)logits.Length,
                    temperature,
                    forbiddenToken.HasValue,
                    forbiddenToken.GetValueOrDefault(0u),
                    seed,
                    &token,
                    &prob
                );
                return st == 0u
                    ? SynopResult<GumbelSampleOutput>.Ok(new GumbelSampleOutput(token, prob))
                    : SynopResult<GumbelSampleOutput>.FromLastError(st);
            }
        }

        // ========================================================================
        // 10e. Core Backward Kernels
        // ========================================================================

        public static unsafe SynopResult<Tensor> ActivationBwd(
            Tensor dy,
            Tensor x,
            ActivationOp op,
            float param1 = 0.0f,
            float param2 = 0.0f)
        {
            if (dy == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_activation_bwd(
                dy.RawHandle,
                x.RawHandle,
                (uint)op,
                param1,
                param2,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<BinaryBwdOutput> BinaryBroadcastBwd(
            Tensor dy,
            Tensor a,
            Tensor b,
            BinaryOp op)
        {
            if (dy == null) return SynopResult<BinaryBwdOutput>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (a == null) return SynopResult<BinaryBwdOutput>.Err(SynopStatus.ErrNullPointer, "a is null");
            if (b == null) return SynopResult<BinaryBwdOutput>.Err(SynopStatus.ErrNullPointer, "b is null");
            IntPtr rawDa = IntPtr.Zero;
            IntPtr rawDb = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_binary_broadcast_bwd(
                dy.RawHandle,
                a.RawHandle,
                b.RawHandle,
                (uint)op,
                &rawDa,
                &rawDb
            );
            return st == 0u
                ? SynopResult<BinaryBwdOutput>.Ok(new BinaryBwdOutput(new Tensor(rawDa), new Tensor(rawDb)))
                : SynopResult<BinaryBwdOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<ConvBwdOutput> Conv1dBwd(
            Tensor dy,
            Tensor x,
            Tensor w,
            bool hasBias = false,
            nuint stride = 1,
            nuint padding = 0,
            nuint dilation = 1,
            nuint groups = 1)
        {
            if (dy == null) return SynopResult<ConvBwdOutput>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (x == null) return SynopResult<ConvBwdOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (w == null) return SynopResult<ConvBwdOutput>.Err(SynopStatus.ErrNullPointer, "w is null");

            IntPtr rawDx = IntPtr.Zero;
            IntPtr rawDw = IntPtr.Zero;
            IntPtr rawDb = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_conv1d_bwd(
                dy.RawHandle,
                x.RawHandle,
                w.RawHandle,
                hasBias,
                stride,
                padding,
                dilation,
                groups,
                &rawDx,
                &rawDw,
                hasBias ? &rawDb : null
            );
            return st == 0u
                ? SynopResult<ConvBwdOutput>.Ok(
                    new ConvBwdOutput(
                        new Tensor(rawDx),
                        new Tensor(rawDw),
                        rawDb != IntPtr.Zero ? new Tensor(rawDb) : null
                    )
                )
                : SynopResult<ConvBwdOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<ConvBwdOutput> Conv2dBwd(
            Tensor dy,
            Tensor x,
            Tensor w,
            bool hasBias = false,
            nuint strideH = 1,
            nuint strideW = 1,
            nuint padH = 0,
            nuint padW = 0,
            nuint dilH = 1,
            nuint dilW = 1,
            nuint groups = 1)
        {
            if (dy == null) return SynopResult<ConvBwdOutput>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (x == null) return SynopResult<ConvBwdOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (w == null) return SynopResult<ConvBwdOutput>.Err(SynopStatus.ErrNullPointer, "w is null");

            IntPtr rawDx = IntPtr.Zero;
            IntPtr rawDw = IntPtr.Zero;
            IntPtr rawDb = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_conv2d_bwd(
                dy.RawHandle,
                x.RawHandle,
                w.RawHandle,
                hasBias,
                strideH,
                strideW,
                padH,
                padW,
                dilH,
                dilW,
                groups,
                &rawDx,
                &rawDw,
                hasBias ? &rawDb : null
            );
            return st == 0u
                ? SynopResult<ConvBwdOutput>.Ok(
                    new ConvBwdOutput(
                        new Tensor(rawDx),
                        new Tensor(rawDw),
                        rawDb != IntPtr.Zero ? new Tensor(rawDb) : null
                    )
                )
                : SynopResult<ConvBwdOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> EmbeddingBwd(Tensor dout, Tensor ids, nuint vocab)
        {
            if (dout == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "dout is null");
            if (ids == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "ids is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_embedding_bwd(dout.RawHandle, ids.RawHandle, vocab, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<RmsNormBwdOutput> RmsNormBwd(
            Tensor dy,
            Tensor x,
            Tensor weight,
            Tensor rstd)
        {
            if (dy == null) return SynopResult<RmsNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (x == null) return SynopResult<RmsNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (weight == null) return SynopResult<RmsNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "weight is null");
            if (rstd == null) return SynopResult<RmsNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "rstd is null");

            IntPtr rawDx = IntPtr.Zero;
            IntPtr rawDw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_rmsnorm_bwd(
                dy.RawHandle,
                x.RawHandle,
                weight.RawHandle,
                rstd.RawHandle,
                &rawDx,
                &rawDw
            );
            return st == 0u
                ? SynopResult<RmsNormBwdOutput>.Ok(new RmsNormBwdOutput(new Tensor(rawDx), new Tensor(rawDw)))
                : SynopResult<RmsNormBwdOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<GroupNormBwdOutput> GroupNormBwd(
            Tensor dy,
            Tensor x,
            Tensor gamma,
            Tensor mean,
            Tensor rstd,
            nuint numGroups)
        {
            if (dy == null) return SynopResult<GroupNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (x == null) return SynopResult<GroupNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (gamma == null) return SynopResult<GroupNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "gamma is null");
            if (mean == null) return SynopResult<GroupNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "mean is null");
            if (rstd == null) return SynopResult<GroupNormBwdOutput>.Err(SynopStatus.ErrNullPointer, "rstd is null");

            IntPtr rawDx = IntPtr.Zero;
            IntPtr rawDg = IntPtr.Zero;
            IntPtr rawDb = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_groupnorm_bwd(
                dy.RawHandle,
                x.RawHandle,
                gamma.RawHandle,
                mean.RawHandle,
                rstd.RawHandle,
                numGroups,
                &rawDx,
                &rawDg,
                &rawDb
            );
            return st == 0u
                ? SynopResult<GroupNormBwdOutput>.Ok(
                    new GroupNormBwdOutput(new Tensor(rawDx), new Tensor(rawDg), new Tensor(rawDb))
                )
                : SynopResult<GroupNormBwdOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> SoftmaxBwd(Tensor dy, Tensor y)
        {
            if (dy == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (y == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "y is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_softmax_bwd(dy.RawHandle, y.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> LogSoftmaxBwd(Tensor dy, Tensor y)
        {
            if (dy == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (y == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "y is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_log_softmax_bwd(dy.RawHandle, y.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> RopeBwd(Tensor dy, float theta = 10000.0f, nuint posOffset = 0)
        {
            if (dy == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "dy is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_rope_bwd(dy.RawHandle, theta, posOffset, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<GatedBwdOutput> SwigluBwd(Tensor dy, Tensor gate, Tensor up)
        {
            if (dy == null) return SynopResult<GatedBwdOutput>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (gate == null) return SynopResult<GatedBwdOutput>.Err(SynopStatus.ErrNullPointer, "gate is null");
            if (up == null) return SynopResult<GatedBwdOutput>.Err(SynopStatus.ErrNullPointer, "up is null");
            IntPtr rawDg = IntPtr.Zero;
            IntPtr rawDu = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_swiglu_bwd(
                dy.RawHandle,
                gate.RawHandle,
                up.RawHandle,
                &rawDg,
                &rawDu
            );
            return st == 0u
                ? SynopResult<GatedBwdOutput>.Ok(new GatedBwdOutput(new Tensor(rawDg), new Tensor(rawDu)))
                : SynopResult<GatedBwdOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<GatedBwdOutput> GegluBwd(Tensor dy, Tensor gate, Tensor up)
        {
            if (dy == null) return SynopResult<GatedBwdOutput>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (gate == null) return SynopResult<GatedBwdOutput>.Err(SynopStatus.ErrNullPointer, "gate is null");
            if (up == null) return SynopResult<GatedBwdOutput>.Err(SynopStatus.ErrNullPointer, "up is null");
            IntPtr rawDg = IntPtr.Zero;
            IntPtr rawDu = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_geglu_bwd(
                dy.RawHandle,
                gate.RawHandle,
                up.RawHandle,
                &rawDg,
                &rawDu
            );
            return st == 0u
                ? SynopResult<GatedBwdOutput>.Ok(new GatedBwdOutput(new Tensor(rawDg), new Tensor(rawDu)))
                : SynopResult<GatedBwdOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<SsmScanBwdOutput> SsmScanBwd(
            Tensor dy,
            Tensor x,
            Tensor a,
            Tensor bIn,
            Tensor cOut,
            Tensor hStates)
        {
            if (dy == null) return SynopResult<SsmScanBwdOutput>.Err(SynopStatus.ErrNullPointer, "dy is null");
            if (x == null) return SynopResult<SsmScanBwdOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (a == null) return SynopResult<SsmScanBwdOutput>.Err(SynopStatus.ErrNullPointer, "a is null");
            if (bIn == null) return SynopResult<SsmScanBwdOutput>.Err(SynopStatus.ErrNullPointer, "bIn is null");
            if (cOut == null) return SynopResult<SsmScanBwdOutput>.Err(SynopStatus.ErrNullPointer, "cOut is null");
            if (hStates == null) return SynopResult<SsmScanBwdOutput>.Err(SynopStatus.ErrNullPointer, "hStates is null");

            IntPtr rawDx = IntPtr.Zero;
            IntPtr rawDa = IntPtr.Zero;
            IntPtr rawDb = IntPtr.Zero;
            IntPtr rawDc = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_ssm_scan_bwd(
                dy.RawHandle,
                x.RawHandle,
                a.RawHandle,
                bIn.RawHandle,
                cOut.RawHandle,
                hStates.RawHandle,
                &rawDx,
                &rawDa,
                &rawDb,
                &rawDc
            );
            return st == 0u
                ? SynopResult<SsmScanBwdOutput>.Ok(
                    new SsmScanBwdOutput(
                        new Tensor(rawDx),
                        new Tensor(rawDa),
                        new Tensor(rawDb),
                        new Tensor(rawDc)
                    )
                )
                : SynopResult<SsmScanBwdOutput>.FromLastError(st);
        }

        // ========================================================================
        // 10f. FP8 Quantization/Linear, Fused Decode Micro-Ops & GGUF / Group-INT4
        // ========================================================================

        public static unsafe SynopResult<Fp8QuantizedWeight> QuantizeFp8E4M3(
            Tensor w,
            bool perChannel = true)
        {
            if (w == null) return SynopResult<Fp8QuantizedWeight>.Err(SynopStatus.ErrNullPointer, "w is null");
            IntPtr rawFp8 = IntPtr.Zero;
            IntPtr rawScale = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_quantize_fp8_e4m3(
                w.RawHandle,
                perChannel,
                &rawFp8,
                &rawScale
            );
            return st == 0u
                ? SynopResult<Fp8QuantizedWeight>.Ok(new Fp8QuantizedWeight(new Tensor(rawFp8), new Tensor(rawScale)))
                : SynopResult<Fp8QuantizedWeight>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Fp8ScaledLinear(
            Tensor x,
            Tensor wFp8,
            Tensor wScale,
            bool isE5m2 = false,
            Tensor? bias = null)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (wFp8 == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "wFp8 is null");
            if (wScale == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "wScale is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_fp8_scaled_linear(
                x.RawHandle,
                wFp8.RawHandle,
                wScale.RawHandle,
                isE5m2,
                bias != null ? bias.RawHandle : IntPtr.Zero,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<FusedResidualRmsNormOutput> FusedResidualRmsNorm(
            Tensor residual,
            Tensor delta,
            Tensor weight,
            float eps = 1e-6f)
        {
            if (residual == null) return SynopResult<FusedResidualRmsNormOutput>.Err(SynopStatus.ErrNullPointer, "residual is null");
            if (delta == null) return SynopResult<FusedResidualRmsNormOutput>.Err(SynopStatus.ErrNullPointer, "delta is null");
            if (weight == null) return SynopResult<FusedResidualRmsNormOutput>.Err(SynopStatus.ErrNullPointer, "weight is null");
            IntPtr rawRes = IntPtr.Zero;
            IntPtr rawNormed = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_fused_residual_rmsnorm(
                residual.RawHandle,
                delta.RawHandle,
                weight.RawHandle,
                eps,
                &rawRes,
                &rawNormed
            );
            return st == 0u
                ? SynopResult<FusedResidualRmsNormOutput>.Ok(
                    new FusedResidualRmsNormOutput(new Tensor(rawRes), new Tensor(rawNormed)))
                : SynopResult<FusedResidualRmsNormOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> FusedSiluMul(Tensor gate, Tensor up)
        {
            if (gate == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "gate is null");
            if (up == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "up is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_fused_silu_mul(gate.RawHandle, up.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> GgufPackQ4K(Tensor w)
        {
            if (w == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "w is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_gguf_pack_q4_k(w.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> GgufPackQ8_0(Tensor w)
        {
            if (w == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "w is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_gguf_pack_q8_0(w.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> GgufLinear(
            Tensor x,
            Tensor rawBlocks,
            nuint outFeatures,
            nuint inFeatures,
            GgufScheme scheme,
            Tensor? bias = null)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (rawBlocks == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "rawBlocks is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_gguf_linear(
                x.RawHandle,
                rawBlocks.RawHandle,
                outFeatures,
                inFeatures,
                (uint)scheme,
                bias != null ? bias.RawHandle : IntPtr.Zero,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<GroupInt4PackedWeight> GroupInt4Pack(
            Tensor w,
            nuint groupSize = 64,
            bool symmetric = false)
        {
            if (w == null) return SynopResult<GroupInt4PackedWeight>.Err(SynopStatus.ErrNullPointer, "w is null");
            IntPtr rawQw = IntPtr.Zero;
            IntPtr rawSc = IntPtr.Zero;
            IntPtr rawQz = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_group_int4_pack(
                w.RawHandle,
                groupSize,
                symmetric,
                &rawQw,
                &rawSc,
                symmetric ? null : &rawQz
            );
            return st == 0u
                ? SynopResult<GroupInt4PackedWeight>.Ok(
                    new GroupInt4PackedWeight(
                        new Tensor(rawQw),
                        new Tensor(rawSc),
                        rawQz != IntPtr.Zero ? new Tensor(rawQz) : null))
                : SynopResult<GroupInt4PackedWeight>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> GroupInt4Linear(
            Tensor x,
            Tensor qweight,
            Tensor scales,
            Tensor? qzeros,
            nuint groupSize,
            Tensor? bias = null)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (qweight == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "qweight is null");
            if (scales == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "scales is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_group_int4_linear(
                x.RawHandle,
                qweight.RawHandle,
                scales.RawHandle,
                qzeros != null ? qzeros.RawHandle : IntPtr.Zero,
                groupSize,
                bias != null ? bias.RawHandle : IntPtr.Zero,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> GgufDequantize(
            Tensor rawBlocks,
            nuint outFeatures,
            nuint inFeatures,
            GgufScheme scheme)
        {
            if (rawBlocks == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "rawBlocks is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_gguf_dequantize(
                rawBlocks.RawHandle,
                outFeatures,
                inFeatures,
                (uint)scheme,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        // ========================================================================
        // 10g. Householder Gated DeltaProduct (GDP), AdaLN-RMSNorm & Adaptive-Delta
        // ========================================================================

        public static unsafe SynopResult<Tensor> GatedDeltaProductRecurrence(
            Tensor q,
            Tensor k,
            Tensor v,
            Tensor a,
            Tensor b,
            Tensor aLog,
            Tensor dtBias,
            bool allowNegEigval,
            Tensor stateInout)
        {
            if (q == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "q is null");
            if (k == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "k is null");
            if (v == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "v is null");
            if (a == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            if (b == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "b is null");
            if (aLog == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "aLog is null");
            if (dtBias == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "dtBias is null");
            if (stateInout == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "stateInout is null");

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_gated_deltaproduct_recurrence(
                q.RawHandle,
                k.RawHandle,
                v.RawHandle,
                a.RawHandle,
                b.RawHandle,
                aLog.RawHandle,
                dtBias.RawHandle,
                allowNegEigval ? (byte)1 : (byte)0,
                stateInout.RawHandle,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> AdaLnRmsNorm(
            Tensor x,
            Tensor weight,
            Tensor scale,
            Tensor shift,
            float eps = 1e-6f)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (weight == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "weight is null");
            if (scale == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "scale is null");
            if (shift == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "shift is null");

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_adaln_rmsnorm(
                x.RawHandle,
                weight.RawHandle,
                scale.RawHandle,
                shift.RawHandle,
                eps,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> AdaptiveDeltaStateUpdate(
            Tensor state,
            Tensor proposal,
            Tensor gateLogits,
            Tensor baseAlphaRaw)
        {
            if (state == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "state is null");
            if (proposal == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "proposal is null");
            if (gateLogits == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "gateLogits is null");
            if (baseAlphaRaw == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "baseAlphaRaw is null");

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_compute_adaptive_delta_state_update(
                state.RawHandle,
                proposal.RawHandle,
                gateLogits.RawHandle,
                baseAlphaRaw.RawHandle,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        // ========================================================================
        // 10h. Multimodal Frontier Ops: Radial Attention, SVG2, SageAttention,
        //      TDT Transducer Loss/Decode & FAST DCT Action Codec
        // ========================================================================

        public static unsafe SynopResult<SparseAttnOutput> RadialSpatiotemporalAttn(
            Tensor q,
            Tensor k,
            Tensor v,
            nuint frames,
            nuint spatialTokens,
            nuint baseBandWidth,
            bool causalTemporal = false)
        {
            if (q == null) return SynopResult<SparseAttnOutput>.Err(SynopStatus.ErrNullPointer, "q is null");
            if (k == null) return SynopResult<SparseAttnOutput>.Err(SynopStatus.ErrNullPointer, "k is null");
            if (v == null) return SynopResult<SparseAttnOutput>.Err(SynopStatus.ErrNullPointer, "v is null");

            IntPtr raw = IntPtr.Zero;
            float density = 0.0f;
            uint st = NativeMethodsCompute.synop_radial_spatiotemporal_attn(
                q.RawHandle,
                k.RawHandle,
                v.RawHandle,
                frames,
                spatialTokens,
                baseBandWidth,
                causalTemporal ? (byte)1 : (byte)0,
                &raw,
                &density
            );
            return st == 0u
                ? SynopResult<SparseAttnOutput>.Ok(new SparseAttnOutput(new Tensor(raw), density))
                : SynopResult<SparseAttnOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<SparseAttnOutput> Svg2SemanticBlockSparseAttn(
            Tensor q,
            Tensor k,
            Tensor v,
            nuint numClusters,
            nuint topKClusters,
            nuint kmeansIters = 4,
            bool causal = false)
        {
            if (q == null) return SynopResult<SparseAttnOutput>.Err(SynopStatus.ErrNullPointer, "q is null");
            if (k == null) return SynopResult<SparseAttnOutput>.Err(SynopStatus.ErrNullPointer, "k is null");
            if (v == null) return SynopResult<SparseAttnOutput>.Err(SynopStatus.ErrNullPointer, "v is null");

            IntPtr raw = IntPtr.Zero;
            float density = 0.0f;
            uint st = NativeMethodsCompute.synop_svg2_semantic_block_sparse_attn(
                q.RawHandle,
                k.RawHandle,
                v.RawHandle,
                numClusters,
                topKClusters,
                kmeansIters,
                causal ? (byte)1 : (byte)0,
                &raw,
                &density
            );
            return st == 0u
                ? SynopResult<SparseAttnOutput>.Ok(new SparseAttnOutput(new Tensor(raw), density))
                : SynopResult<SparseAttnOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> SageSmoothQuantAttn(
            Tensor q,
            Tensor k,
            Tensor v,
            nuint blockSize = 64,
            bool causal = false)
        {
            if (q == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "q is null");
            if (k == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "k is null");
            if (v == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "v is null");

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_sage_smooth_quant_attn(
                q.RawHandle,
                k.RawHandle,
                v.RawHandle,
                blockSize,
                causal ? (byte)1 : (byte)0,
                &raw
            );
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<float> TdtTransducerForwardLoss(
            Tensor tokenLogits,
            Tensor durationLogits,
            ReadOnlySpan<uint> targetsFlat,
            ReadOnlySpan<nuint> targetLengths,
            ReadOnlySpan<nuint> inputLengths,
            ReadOnlySpan<nuint> durations,
            uint blankId = 0u)
        {
            if (tokenLogits == null) return SynopResult<float>.Err(SynopStatus.ErrNullPointer, "tokenLogits is null");
            if (durationLogits == null) return SynopResult<float>.Err(SynopStatus.ErrNullPointer, "durationLogits is null");
            if (targetLengths.Length != inputLengths.Length)
            {
                return SynopResult<float>.Err(
                    SynopStatus.ErrInvalidArg,
                    "targetLengths and inputLengths must have equal batch_size length");
            }

            float loss = 0.0f;
            fixed (uint* pTargets = targetsFlat)
            fixed (nuint* pTargetLens = targetLengths)
            fixed (nuint* pInputLens = inputLengths)
            fixed (nuint* pDurations = durations)
            {
                uint st = NativeMethodsCompute.synop_tdt_transducer_forward_loss(
                    tokenLogits.RawHandle,
                    durationLogits.RawHandle,
                    targetsFlat.IsEmpty ? null : pTargets,
                    (nuint)targetsFlat.Length,
                    targetLengths.IsEmpty ? null : pTargetLens,
                    inputLengths.IsEmpty ? null : pInputLens,
                    (nuint)targetLengths.Length,
                    durations.IsEmpty ? null : pDurations,
                    (nuint)durations.Length,
                    blankId,
                    &loss
                );
                return st == 0u
                    ? SynopResult<float>.Ok(loss)
                    : SynopResult<float>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<TdtDecodeOutput> TdtGreedyDecode(
            Tensor tokenLogits,
            Tensor durationLogits,
            ReadOnlySpan<nuint> durations,
            uint blankId = 0u,
            nuint maxSymbolsPerStep = 4,
            nuint initialCap = 256,
            bool includeTimestamps = true)
        {
            if (tokenLogits == null) return SynopResult<TdtDecodeOutput>.Err(SynopStatus.ErrNullPointer, "tokenLogits is null");
            if (durationLogits == null) return SynopResult<TdtDecodeOutput>.Err(SynopStatus.ErrNullPointer, "durationLogits is null");

            int cap = initialCap > 0 ? checked((int)initialCap) : 256;
            uint[] tokens = new uint[cap];
            nuint[]? timestamps = includeTimestamps ? new nuint[cap] : null;
            nuint outLen = 0;
            nuint framesSkipped = 0;

            fixed (nuint* pDurations = durations)
            {
                uint st;
                fixed (uint* pToks = tokens)
                fixed (nuint* pTs = timestamps)
                {
                    st = NativeMethodsCompute.synop_tdt_greedy_decode(
                        tokenLogits.RawHandle,
                        durationLogits.RawHandle,
                        durations.IsEmpty ? null : pDurations,
                        (nuint)durations.Length,
                        blankId,
                        maxSymbolsPerStep,
                        pToks,
                        includeTimestamps ? pTs : null,
                        (nuint)cap,
                        &outLen,
                        &framesSkipped
                    );
                }

                if (st != 0u && outLen > (nuint)cap)
                {
                    cap = checked((int)outLen);
                    tokens = new uint[cap];
                    timestamps = includeTimestamps ? new nuint[cap] : null;
                    fixed (uint* pToks = tokens)
                    fixed (nuint* pTs = timestamps)
                    {
                        st = NativeMethodsCompute.synop_tdt_greedy_decode(
                            tokenLogits.RawHandle,
                            durationLogits.RawHandle,
                            durations.IsEmpty ? null : pDurations,
                            (nuint)durations.Length,
                            blankId,
                            maxSymbolsPerStep,
                            pToks,
                            includeTimestamps ? pTs : null,
                            (nuint)cap,
                            &outLen,
                            &framesSkipped
                        );
                    }
                }

                if (st != 0u)
                {
                    return SynopResult<TdtDecodeOutput>.FromLastError(st);
                }
            }

            int emitted = checked((int)outLen);
            if (emitted == 0)
            {
                return SynopResult<TdtDecodeOutput>.Ok(
                    new TdtDecodeOutput(Array.Empty<uint>(), Array.Empty<nuint>(), framesSkipped));
            }
            if (emitted != tokens.Length)
            {
                Array.Resize(ref tokens, emitted);
                if (timestamps != null)
                {
                    Array.Resize(ref timestamps, emitted);
                }
            }
            return SynopResult<TdtDecodeOutput>.Ok(
                new TdtDecodeOutput(tokens, timestamps ?? Array.Empty<nuint>(), framesSkipped));
        }

        public static unsafe SynopResult<FastDctEncodeOutput> FastDctActionEncode(
            Tensor actions,
            float scale = 100.0f,
            bool returnCoeffs = true)
        {
            if (actions == null) return SynopResult<FastDctEncodeOutput>.Err(SynopStatus.ErrNullPointer, "actions is null");

            IntPtr rawTokens = IntPtr.Zero;
            IntPtr rawCoeffs = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_fast_dct_action_encode(
                actions.RawHandle,
                scale,
                &rawTokens,
                returnCoeffs ? &rawCoeffs : null
            );
            return st == 0u
                ? SynopResult<FastDctEncodeOutput>.Ok(
                    new FastDctEncodeOutput(
                        new Tensor(rawTokens),
                        rawCoeffs != IntPtr.Zero ? new Tensor(rawCoeffs) : null))
                : SynopResult<FastDctEncodeOutput>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> FastDctActionDecode(
            Tensor tokens,
            float scale = 100.0f)
        {
            if (tokens == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "tokens is null");

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_fast_dct_action_decode(
                tokens.RawHandle,
                scale,
                &raw
            );
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        // ========================================================================
        // 10i. CuTe Swizzle, Composable EVT Matmul & SubCubic-LLM (arXiv:2612.40290)
        // ========================================================================

        public static unsafe SynopResult<nuint> CuteSwizzleOffset(
            uint bBits,
            uint mBase,
            uint sShift,
            nuint offset)
        {
            nuint swizzled = 0;
            uint st = NativeMethodsCompute.synop_cute_swizzle_offset(
                bBits,
                mBase,
                sShift,
                offset,
                &swizzled
            );
            return st == 0u
                ? SynopResult<nuint>.Ok(swizzled)
                : SynopResult<nuint>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> EvtMatmul(
            Tensor a,
            Tensor b,
            bool transposeB = false,
            Tensor? bias = null,
            Tensor? residual = null,
            float alpha = 1.0f,
            float beta = 0.0f,
            EvtActivationKind activation = EvtActivationKind.None,
            bool roundBf16 = false)
        {
            if (a == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            if (b == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "b is null");

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsCompute.synop_evt_matmul(
                a.RawHandle,
                b.RawHandle,
                transposeB ? (byte)1 : (byte)0,
                bias != null ? bias.RawHandle : IntPtr.Zero,
                residual != null ? residual.RawHandle : IntPtr.Zero,
                alpha,
                beta,
                (uint)activation,
                roundBf16 ? (byte)1 : (byte)0,
                &raw
            );
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<SubCubicPlanResult> SubCubicSelectPlan(
            nuint m,
            nuint n,
            nuint k,
            SubCubicConfig? config = null)
        {
            SynopSubCubicPlanResult rawPlan = default;
            uint st;
            if (config.HasValue)
            {
                SynopSubCubicConfig nativeCfg = config.Value.ToNative();
                st = NativeMethodsCompute.synop_subcubic_select_plan(m, n, k, &nativeCfg, &rawPlan);
            }
            else
            {
                st = NativeMethodsCompute.synop_subcubic_select_plan(m, n, k, null, &rawPlan);
            }
            return st == 0u
                ? SynopResult<SubCubicPlanResult>.Ok(new SubCubicPlanResult(rawPlan))
                : SynopResult<SubCubicPlanResult>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> SubCubicMatmul(
            Tensor a,
            Tensor b,
            SubCubicConfig? config = null)
        {
            if (a == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            if (b == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "b is null");

            IntPtr raw = IntPtr.Zero;
            uint st;
            if (config.HasValue)
            {
                SynopSubCubicConfig nativeCfg = config.Value.ToNative();
                st = NativeMethodsCompute.synop_subcubic_matmul(a.RawHandle, b.RawHandle, &nativeCfg, &raw);
            }
            else
            {
                st = NativeMethodsCompute.synop_subcubic_matmul(a.RawHandle, b.RawHandle, null, &raw);
            }
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> SubCubicMatmulSwiGluFused(
            Tensor x,
            Tensor wUp,
            Tensor wGate,
            SubCubicConfig? config = null)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (wUp == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "wUp is null");
            if (wGate == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "wGate is null");

            IntPtr raw = IntPtr.Zero;
            uint st;
            if (config.HasValue)
            {
                SynopSubCubicConfig nativeCfg = config.Value.ToNative();
                st = NativeMethodsCompute.synop_subcubic_matmul_swiglu_fused(
                    x.RawHandle, wUp.RawHandle, wGate.RawHandle, &nativeCfg, &raw
                );
            }
            else
            {
                st = NativeMethodsCompute.synop_subcubic_matmul_swiglu_fused(
                    x.RawHandle, wUp.RawHandle, wGate.RawHandle, null, &raw
                );
            }
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        // ========================================================================
        // 11. Kernel Catalog & 331/331 Parity Witness
        // ========================================================================

        public static unsafe SynopResult<ComputeKernelCatalog> KernelCatalog()
        {
            SynopComputeKernelCatalogNative raw = default;
            uint st = NativeMethodsCompute.synop_compute_kernel_catalog(&raw);
            return st == 0u
                ? SynopResult<ComputeKernelCatalog>.Ok(new ComputeKernelCatalog(raw))
                : SynopResult<ComputeKernelCatalog>.FromLastError(st);
        }
    }
}
