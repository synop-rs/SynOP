using System;
using System.Text;
using System.Threading;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Foundation
{
    public readonly struct DTypeInfo
    {
        public readonly string CanonicalName;
        public readonly string Category;
        public readonly uint BitWidth;
        public readonly uint ByteSize;
        public readonly bool IsFloating;
        public readonly bool IsInteger;
        public readonly bool IsComplex;
        public readonly bool IsSigned;
        public readonly bool IsFp8;

        internal unsafe DTypeInfo(SynopDTypeInfoNative* raw)
        {
            CanonicalName = NativeMethodsFoundation.DecodeFixedUtf8(raw->CanonicalName, 64);
            Category = NativeMethodsFoundation.DecodeFixedUtf8(raw->Category, 32);
            BitWidth = raw->BitWidth;
            ByteSize = raw->ByteSize;
            IsFloating = raw->IsFloating != 0;
            IsInteger = raw->IsInteger != 0;
            IsComplex = raw->IsComplex != 0;
            IsSigned = raw->IsSigned != 0;
            IsFp8 = raw->IsFp8 != 0;
        }
    }

    public readonly struct FloatSpecInfo
    {
        public readonly string Name;
        public readonly uint ExpBits;
        public readonly uint MantissaBits;
        public readonly int Bias;
        public readonly uint TotalBits;
        public readonly int MinExponent;
        public readonly int MaxExponent;
        public readonly bool IsSubByte;
        public readonly bool HasInf;
        public readonly bool HasNan;
        public readonly bool SupportsSubnormal;
        public readonly bool IsSigned;

        internal unsafe FloatSpecInfo(SynopFloatSpecInfoNative* raw)
        {
            Name = NativeMethodsFoundation.DecodeFixedUtf8(raw->Name, 32);
            ExpBits = raw->ExpBits;
            MantissaBits = raw->MantissaBits;
            Bias = raw->Bias;
            TotalBits = raw->TotalBits;
            MinExponent = raw->MinExponent;
            MaxExponent = raw->MaxExponent;
            IsSubByte = raw->IsSubByte != 0;
            HasInf = raw->HasInf != 0;
            HasNan = raw->HasNan != 0;
            SupportsSubnormal = raw->SupportsSubnormal != 0;
            IsSigned = raw->IsSigned != 0;
        }
    }

    public readonly struct FloatSpecLimitsInfo
    {
        public readonly string DefaultRounding;
        public readonly double MaxFiniteF32;
        public readonly double MinNormalF32;
        public readonly uint TotalBits;
        public readonly int MinExponent;
        public readonly int MaxExponent;
        public readonly uint MinNormalBits;
        public readonly uint MaxFiniteBits;
        public readonly uint LowestFiniteBits;
        public readonly uint MinSubnormalBits;
        public readonly uint PosInfBits;
        public readonly uint NegInfBits;
        public readonly uint CanonicalNanBits;
        public readonly bool HasMinSubnormal;
        public readonly bool HasPosInf;
        public readonly bool HasNegInf;
        public readonly bool HasCanonicalNan;

        internal unsafe FloatSpecLimitsInfo(SynopFloatSpecLimitsInfoNative* raw)
        {
            DefaultRounding = NativeMethodsFoundation.DecodeFixedUtf8(raw->DefaultRounding, 32);
            MaxFiniteF32 = raw->MaxFiniteF32;
            MinNormalF32 = raw->MinNormalF32;
            TotalBits = raw->TotalBits;
            MinExponent = raw->MinExponent;
            MaxExponent = raw->MaxExponent;
            MinNormalBits = raw->MinNormalBits;
            MaxFiniteBits = raw->MaxFiniteBits;
            LowestFiniteBits = raw->LowestFiniteBits;
            MinSubnormalBits = raw->MinSubnormalBits;
            PosInfBits = raw->PosInfBits;
            NegInfBits = raw->NegInfBits;
            CanonicalNanBits = raw->CanonicalNanBits;
            HasMinSubnormal = raw->HasMinSubnormal != 0;
            HasPosInf = raw->HasPosInf != 0;
            HasNegInf = raw->HasNegInf != 0;
            HasCanonicalNan = raw->HasCanonicalNan != 0;
        }
    }

    public readonly struct QuantBlockSpecInfo
    {
        public readonly string Scheme;
        public readonly string ScaleGranularity;
        public readonly string ScaleStorage;
        public readonly uint BlockElements;
        public readonly uint DataBlockBytes;
        public readonly uint AlignmentBytes;

        internal unsafe QuantBlockSpecInfo(SynopQuantBlockSpecInfoNative* raw)
        {
            Scheme = NativeMethodsFoundation.DecodeFixedUtf8(raw->Scheme, 32);
            ScaleGranularity = NativeMethodsFoundation.DecodeFixedUtf8(raw->ScaleGranularity, 32);
            ScaleStorage = NativeMethodsFoundation.DecodeFixedUtf8(raw->ScaleStorage, 32);
            BlockElements = raw->BlockElements;
            DataBlockBytes = raw->DataBlockBytes;
            AlignmentBytes = raw->AlignmentBytes;
        }
    }

    public readonly struct QuantRequiredSizes
    {
        public readonly nuint DataBytes;
        public readonly nuint ScaleF32s;

        public QuantRequiredSizes(nuint dataBytes, nuint scaleF32s)
        {
            DataBytes = dataBytes;
            ScaleF32s = scaleF32s;
        }
    }

    public readonly struct QuantizedBlock
    {
        public readonly byte[] Data;
        public readonly float[] Scales;

        public QuantizedBlock(byte[] data, float[] scales)
        {
            Data = data;
            Scales = scales;
        }
    }

    public readonly struct QuantSliceVerdict
    {
        public readonly string Kind;
        public readonly ulong StartBlock;
        public readonly ulong NumBlocks;
        public readonly ulong DataByteOffset;
        public readonly ulong ElemTrimLeft;
        public readonly ulong ElemTrimRight;

        internal unsafe QuantSliceVerdict(SynopQuantSliceVerdictNative* raw)
        {
            Kind = NativeMethodsFoundation.DecodeFixedUtf8(raw->Kind, 32);
            StartBlock = raw->StartBlock;
            NumBlocks = raw->NumBlocks;
            DataByteOffset = raw->DataByteOffset;
            ElemTrimLeft = raw->ElemTrimLeft;
            ElemTrimRight = raw->ElemTrimRight;
        }
    }

    public readonly struct BitPackedResult
    {
        public readonly ulong[] Words;
        public readonly ulong ActiveCount;

        public BitPackedResult(ulong[] words, ulong activeCount)
        {
            Words = words;
            ActiveCount = activeCount;
        }
    }

    public readonly struct Nvfp4TwoLevelScales
    {
        public readonly double GlobalScale;
        public readonly uint BlockScaleBits;

        internal Nvfp4TwoLevelScales(SynopNvfp4TwoLevelScalesNative raw)
        {
            GlobalScale = raw.GlobalScale;
            BlockScaleBits = raw.BlockScaleBits;
        }
    }

    public readonly struct Complex128Pair
    {
        public readonly double Re;
        public readonly double Im;

        public Complex128Pair(double re, double im)
        {
            Re = re;
            Im = im;
        }

        internal Complex128Pair(SynopComplex128PairNative raw)
        {
            Re = raw.Re;
            Im = raw.Im;
        }
    }

    public readonly struct Philox4x32Block
    {
        public readonly uint W0;
        public readonly uint W1;
        public readonly uint W2;
        public readonly uint W3;

        public Philox4x32Block(uint w0, uint w1, uint w2, uint w3)
        {
            W0 = w0;
            W1 = w1;
            W2 = w2;
            W3 = w3;
        }
    }

    public readonly struct RngDomains
    {
        public readonly ulong WeightInit;
        public readonly ulong Dropout;
        public readonly ulong DiffusionInit;
        public readonly ulong DiffusionStep;
        public readonly ulong DiffusionTimestep;
        public readonly ulong DlmCorrupt;
        public readonly ulong DlmSample;
        public readonly ulong DlmRemask;
        public readonly ulong TokenSample;
        public readonly ulong SpecVerify;
        public readonly ulong DataShuffle;
        public readonly ulong SketchLinalg;
        public readonly ulong Telemetry;

        internal RngDomains(SynopRngDomainsNative raw)
        {
            WeightInit = raw.WeightInit;
            Dropout = raw.Dropout;
            DiffusionInit = raw.DiffusionInit;
            DiffusionStep = raw.DiffusionStep;
            DiffusionTimestep = raw.DiffusionTimestep;
            DlmCorrupt = raw.DlmCorrupt;
            DlmSample = raw.DlmSample;
            DlmRemask = raw.DlmRemask;
            TokenSample = raw.TokenSample;
            SpecVerify = raw.SpecVerify;
            DataShuffle = raw.DataShuffle;
            SketchLinalg = raw.SketchLinalg;
            Telemetry = raw.Telemetry;
        }
    }

    public readonly struct DTypeCodecCatalog
    {
        public readonly uint Complex32Bytes;
        public readonly uint Complex64Bytes;
        public readonly uint Complex128Bytes;
        public readonly uint Complex256Bytes;
        public readonly uint GgufQ4_0BlockBytes;
        public readonly uint GgufQ8_0BlockBytes;
        public readonly uint GgufQ4KBlockBytes;
        public readonly uint GgufQ5KBlockBytes;
        public readonly uint GgufQ6KBlockBytes;
        public readonly uint GgufIq2XxsBlockBytes;
        public readonly uint GgufIq4NlBlockBytes;
        public readonly uint DTypeTagBytes;
        public readonly uint StorageFormatTagBytes;

        internal DTypeCodecCatalog(SynopDTypeCodecCatalogNative raw)
        {
            Complex32Bytes = raw.Complex32Bytes;
            Complex64Bytes = raw.Complex64Bytes;
            Complex128Bytes = raw.Complex128Bytes;
            Complex256Bytes = raw.Complex256Bytes;
            GgufQ4_0BlockBytes = raw.GgufQ4_0BlockBytes;
            GgufQ8_0BlockBytes = raw.GgufQ8_0BlockBytes;
            GgufQ4KBlockBytes = raw.GgufQ4KBlockBytes;
            GgufQ5KBlockBytes = raw.GgufQ5KBlockBytes;
            GgufQ6KBlockBytes = raw.GgufQ6KBlockBytes;
            GgufIq2XxsBlockBytes = raw.GgufIq2XxsBlockBytes;
            GgufIq4NlBlockBytes = raw.GgufIq4NlBlockBytes;
            DTypeTagBytes = raw.DTypeTagBytes;
            StorageFormatTagBytes = raw.StorageFormatTagBytes;
        }
    }

    /// <summary>
    /// Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopPhiloxRngHandle`.
    /// Supports zero-GC span fills for Unity frame loops and deterministic domain-separated forks.
    /// </summary>
    public sealed class PhiloxRng : IDisposable
    {
        private IntPtr _handle;

        internal PhiloxRng(IntPtr rawHandle)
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

        ~PhiloxRng()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsFoundation.synop_philox_rng_free(h);
            }
        }

        public static unsafe SynopResult<PhiloxRng> Create(ulong seed, ulong domain)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsFoundation.synop_philox_rng_new(seed, domain, &raw);
            return st == 0u ? SynopResult<PhiloxRng>.Ok(new PhiloxRng(raw)) : SynopResult<PhiloxRng>.FromLastError(st);
        }

        public unsafe SynopResult<PhiloxRng> Fork(ulong subTag)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsFoundation.synop_philox_rng_fork(_handle, subTag, &raw);
            return st == 0u ? SynopResult<PhiloxRng>.Ok(new PhiloxRng(raw)) : SynopResult<PhiloxRng>.FromLastError(st);
        }

        public unsafe SynopResult<uint> NextU32()
        {
            uint val = 0u;
            uint st = NativeMethodsFoundation.synop_philox_rng_next_u32(_handle, &val);
            return st == 0u ? SynopResult<uint>.Ok(val) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> NextU64()
        {
            ulong val = 0UL;
            uint st = NativeMethodsFoundation.synop_philox_rng_next_u64(_handle, &val);
            return st == 0u ? SynopResult<ulong>.Ok(val) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<float> NextUnitF32()
        {
            float val = 0f;
            uint st = NativeMethodsFoundation.synop_philox_rng_next_unit_f32(_handle, &val);
            return st == 0u ? SynopResult<float>.Ok(val) : SynopResult<float>.FromLastError(st);
        }

        public unsafe SynopResult<float> NextOpen01F32()
        {
            float val = 0f;
            uint st = NativeMethodsFoundation.synop_philox_rng_next_open01_f32(_handle, &val);
            return st == 0u ? SynopResult<float>.Ok(val) : SynopResult<float>.FromLastError(st);
        }

        public unsafe SynopResult<double> NextUnitF64()
        {
            double val = 0.0;
            uint st = NativeMethodsFoundation.synop_philox_rng_next_unit_f64(_handle, &val);
            return st == 0u ? SynopResult<double>.Ok(val) : SynopResult<double>.FromLastError(st);
        }

        public unsafe SynopResult<double> NextOpen01F64()
        {
            double val = 0.0;
            uint st = NativeMethodsFoundation.synop_philox_rng_next_open01_f64(_handle, &val);
            return st == 0u ? SynopResult<double>.Ok(val) : SynopResult<double>.FromLastError(st);
        }

        public unsafe SynopResult<double> NextRademacherF64()
        {
            double val = 0.0;
            uint st = NativeMethodsFoundation.synop_philox_rng_next_rademacher_f64(_handle, &val);
            return st == 0u ? SynopResult<double>.Ok(val) : SynopResult<double>.FromLastError(st);
        }

        public unsafe SynopResult<uint> NextBoundedU32(uint bound)
        {
            uint val = 0u;
            uint st = NativeMethodsFoundation.synop_philox_rng_next_bounded_u32(_handle, bound, &val);
            return st == 0u ? SynopResult<uint>.Ok(val) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> NextBoundedU64(ulong bound)
        {
            ulong val = 0UL;
            uint st = NativeMethodsFoundation.synop_philox_rng_next_bounded_u64(_handle, bound, &val);
            return st == 0u ? SynopResult<ulong>.Ok(val) : SynopResult<ulong>.FromLastError(st);
        }

        /// <summary>Zero-GC uniform [0, 1) F32 fill into caller-supplied span.</summary>
        public unsafe SynopUnitResult NextUniformF32Fill(Span<float> destination)
        {
            fixed (float* p = destination)
            {
                uint st = NativeMethodsFoundation.synop_philox_rng_next_uniform_f32_fill(
                    _handle,
                    p,
                    (nuint)destination.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public SynopResult<float[]> NextUniformF32(int count)
        {
            if (count < 0)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "count must be non-negative");
            }
            float[] buf = new float[count];
            SynopUnitResult st = NextUniformF32Fill(buf);
            return st.IsOk ? SynopResult<float[]>.Ok(buf) : SynopResult<float[]>.Err(st.Error);
        }

        /// <summary>Zero-GC standard normal F32 fill into caller-supplied span.</summary>
        public unsafe SynopUnitResult NextNormalF32Fill(Span<float> destination)
        {
            fixed (float* p = destination)
            {
                uint st = NativeMethodsFoundation.synop_philox_rng_next_normal_f32_fill(
                    _handle,
                    p,
                    (nuint)destination.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public SynopResult<float[]> NextNormalF32(int count)
        {
            if (count < 0)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "count must be non-negative");
            }
            float[] buf = new float[count];
            SynopUnitResult st = NextNormalF32Fill(buf);
            return st.IsOk ? SynopResult<float[]>.Ok(buf) : SynopResult<float[]>.Err(st.Error);
        }

        /// <summary>Zero-GC permutation [0..destination.Length) written directly into caller-supplied span.</summary>
        public unsafe SynopUnitResult ShuffleIndicesInto(Span<uint> destination)
        {
            fixed (uint* p = destination)
            {
                uint st = NativeMethodsFoundation.synop_philox_rng_shuffle_indices(
                    _handle,
                    p,
                    (nuint)destination.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public SynopResult<uint[]> ShuffleIndices(int n)
        {
            if (n < 0)
            {
                return SynopResult<uint[]>.Err(SynopStatus.ErrInvalidArg, "n must be non-negative");
            }
            uint[] buf = new uint[n];
            SynopUnitResult st = ShuffleIndicesInto(buf);
            return st.IsOk ? SynopResult<uint[]>.Ok(buf) : SynopResult<uint[]>.Err(st.Error);
        }
    }

    /// <summary>
    /// Managed wrapper for `synop-dtype`: scalar dtypes, softfloat specs, quantized block codecs,
    /// bitpacked-1/SNN surrogates, FP8/NVFP4 scaling, dense byte casting, complex math, and Philox PRNG.
    /// </summary>
    public static class DType
    {
        public static nuint Count() => NativeMethodsFoundation.synop_dtype_count();

        public static unsafe SynopResult<string> NameAt(nuint index)
        {
            byte* buf = stackalloc byte[64];
            nuint outLen = 0;
            uint st = NativeMethodsFoundation.synop_dtype_name_at(index, buf, 64, &outLen);
            return st == 0u
                ? SynopResult<string>.Ok(Encoding.UTF8.GetString(buf, checked((int)outLen)))
                : SynopResult<string>.FromLastError(st);
        }

        public static unsafe SynopResult<string[]> AllNames()
        {
            int count = checked((int)NativeMethodsFoundation.synop_dtype_count());
            string[] names = new string[count];
            byte* buf = stackalloc byte[64];
            for (int i = 0; i < count; i++)
            {
                nuint outLen = 0;
                uint st = NativeMethodsFoundation.synop_dtype_name_at((nuint)i, buf, 64, &outLen);
                if (st != 0u) return SynopResult<string[]>.FromLastError(st);
                names[i] = Encoding.UTF8.GetString(buf, checked((int)outLen));
            }
            return SynopResult<string[]>.Ok(names);
        }

        public static unsafe SynopResult<DTypeInfo> Info(string name)
        {
            if (name == null) return SynopResult<DTypeInfo>.Err(SynopStatus.ErrNullPointer, "name is null");
            int byteCount = Encoding.UTF8.GetByteCount(name);
            Span<byte> nameBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(name, nameBuf);

            SynopDTypeInfoNative raw = default;
            fixed (byte* pName = nameBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_info(pName, &raw);
                return st == 0u
                    ? SynopResult<DTypeInfo>.Ok(new DTypeInfo(&raw))
                    : SynopResult<DTypeInfo>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<string> ClassifyCast(string srcDtype, string dstDtype)
        {
            if (srcDtype == null) return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "srcDtype is null");
            if (dstDtype == null) return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "dstDtype is null");

            int srcLen = Encoding.UTF8.GetByteCount(srcDtype);
            Span<byte> srcBuf = srcLen < 256 ? stackalloc byte[srcLen + 1] : new byte[srcLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(srcDtype, srcBuf);

            int dstLen = Encoding.UTF8.GetByteCount(dstDtype);
            Span<byte> dstBuf = dstLen < 256 ? stackalloc byte[dstLen + 1] : new byte[dstLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(dstDtype, dstBuf);

            byte* outBuf = stackalloc byte[64];
            nuint outLen = 0;
            fixed (byte* pSrc = srcBuf)
            fixed (byte* pDst = dstBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_classify_cast(pSrc, pDst, outBuf, 64, &outLen);
                return st == 0u
                    ? SynopResult<string>.Ok(Encoding.UTF8.GetString(outBuf, checked((int)outLen)))
                    : SynopResult<string>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<string> Category(string name)
        {
            if (name == null) return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "name is null");
            int byteCount = Encoding.UTF8.GetByteCount(name);
            Span<byte> nameBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(name, nameBuf);

            byte* outBuf = stackalloc byte[64];
            nuint outLen = 0;
            fixed (byte* pName = nameBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_category(pName, outBuf, 64, &outLen);
                return st == 0u
                    ? SynopResult<string>.Ok(Encoding.UTF8.GetString(outBuf, checked((int)outLen)))
                    : SynopResult<string>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<SynOP.Foundation.FloatSpecInfo> FloatSpecInfo(string preset)
        {
            if (preset == null)
            {
                return SynopResult<SynOP.Foundation.FloatSpecInfo>.Err(SynopStatus.ErrNullPointer, "preset is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(preset);
            Span<byte> presetBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(preset, presetBuf);

            SynopFloatSpecInfoNative raw = default;
            fixed (byte* pPreset = presetBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_float_spec_info(pPreset, &raw);
                return st == 0u
                    ? SynopResult<SynOP.Foundation.FloatSpecInfo>.Ok(new SynOP.Foundation.FloatSpecInfo(&raw))
                    : SynopResult<SynOP.Foundation.FloatSpecInfo>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<FloatSpecLimitsInfo> FloatSpecLimits(string preset)
        {
            if (preset == null)
            {
                return SynopResult<FloatSpecLimitsInfo>.Err(SynopStatus.ErrNullPointer, "preset is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(preset);
            Span<byte> presetBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(preset, presetBuf);

            SynopFloatSpecLimitsInfoNative raw = default;
            fixed (byte* pPreset = presetBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_float_spec_limits(pPreset, &raw);
                return st == 0u
                    ? SynopResult<FloatSpecLimitsInfo>.Ok(new FloatSpecLimitsInfo(&raw))
                    : SynopResult<FloatSpecLimitsInfo>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<float> SoftFloatRoundtripF32(string specName, float value)
        {
            if (specName == null) return SynopResult<float>.Err(SynopStatus.ErrNullPointer, "specName is null");
            int byteCount = Encoding.UTF8.GetByteCount(specName);
            Span<byte> specBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(specName, specBuf);

            float outVal = 0f;
            fixed (byte* pSpec = specBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_softfloat_roundtrip_f32(pSpec, value, &outVal);
                return st == 0u ? SynopResult<float>.Ok(outVal) : SynopResult<float>.FromLastError(st);
            }
        }

        /// <summary>Zero-GC softfloat slice roundtrip into caller-supplied destination span.</summary>
        public static unsafe SynopUnitResult SoftFloatRoundtripF32SliceInto(
            string specName,
            ReadOnlySpan<float> values,
            Span<float> destination,
            string roundingMode = "rne")
        {
            if (specName == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "specName is null"));
            if (roundingMode == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "roundingMode is null"));
            if (destination.Length < values.Length)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "destination span too small"));
            }

            int specLen = Encoding.UTF8.GetByteCount(specName);
            Span<byte> specBuf = specLen < 256 ? stackalloc byte[specLen + 1] : new byte[specLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(specName, specBuf);

            int rmLen = Encoding.UTF8.GetByteCount(roundingMode);
            Span<byte> rmBuf = rmLen < 256 ? stackalloc byte[rmLen + 1] : new byte[rmLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(roundingMode, rmBuf);

            fixed (byte* pSpec = specBuf)
            fixed (byte* pRm = rmBuf)
            fixed (float* pIn = values)
            fixed (float* pOut = destination)
            {
                uint st = NativeMethodsFoundation.synop_dtype_softfloat_roundtrip_f32_slice(
                    pSpec,
                    pRm,
                    pIn,
                    (nuint)values.Length,
                    pOut
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<float[]> SoftFloatRoundtripF32Slice(
            string specName,
            ReadOnlySpan<float> values,
            string roundingMode = "rne")
        {
            float[] dst = new float[values.Length];
            SynopUnitResult st = SoftFloatRoundtripF32SliceInto(specName, values, dst, roundingMode);
            return st.IsOk ? SynopResult<float[]>.Ok(dst) : SynopResult<float[]>.Err(st.Error);
        }

        public static nuint QuantSchemeCount() => NativeMethodsFoundation.synop_dtype_quant_scheme_count();

        public static unsafe SynopResult<string> QuantSchemeNameAt(nuint index)
        {
            byte* buf = stackalloc byte[64];
            nuint outLen = 0;
            uint st = NativeMethodsFoundation.synop_dtype_quant_scheme_name_at(index, buf, 64, &outLen);
            return st == 0u
                ? SynopResult<string>.Ok(Encoding.UTF8.GetString(buf, checked((int)outLen)))
                : SynopResult<string>.FromLastError(st);
        }

        public static unsafe SynopResult<string[]> AllQuantSchemes()
        {
            int count = checked((int)NativeMethodsFoundation.synop_dtype_quant_scheme_count());
            string[] schemes = new string[count];
            byte* buf = stackalloc byte[64];
            for (int i = 0; i < count; i++)
            {
                nuint outLen = 0;
                uint st = NativeMethodsFoundation.synop_dtype_quant_scheme_name_at((nuint)i, buf, 64, &outLen);
                if (st != 0u) return SynopResult<string[]>.FromLastError(st);
                schemes[i] = Encoding.UTF8.GetString(buf, checked((int)outLen));
            }
            return SynopResult<string[]>.Ok(schemes);
        }

        public static unsafe SynopResult<QuantBlockSpecInfo> QuantBlockSpec(string scheme)
        {
            if (scheme == null)
            {
                return SynopResult<QuantBlockSpecInfo>.Err(SynopStatus.ErrNullPointer, "scheme is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(scheme);
            Span<byte> schemeBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(scheme, schemeBuf);

            SynopQuantBlockSpecInfoNative raw = default;
            fixed (byte* pScheme = schemeBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_quant_block_spec(pScheme, &raw);
                return st == 0u
                    ? SynopResult<QuantBlockSpecInfo>.Ok(new QuantBlockSpecInfo(&raw))
                    : SynopResult<QuantBlockSpecInfo>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<QuantRequiredSizes> QuantRequiredSizes(string scheme, nuint numel)
        {
            if (scheme == null)
            {
                return SynopResult<QuantRequiredSizes>.Err(SynopStatus.ErrNullPointer, "scheme is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(scheme);
            Span<byte> schemeBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(scheme, schemeBuf);

            nuint dataBytes = 0;
            nuint scaleF32s = 0;
            fixed (byte* pScheme = schemeBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_quant_required_sizes(
                    pScheme,
                    numel,
                    &dataBytes,
                    &scaleF32s
                );
                return st == 0u
                    ? SynopResult<QuantRequiredSizes>.Ok(new QuantRequiredSizes(dataBytes, scaleF32s))
                    : SynopResult<QuantRequiredSizes>.FromLastError(st);
            }
        }

        /// <summary>Zero-GC block quantization into caller-supplied data and scale spans.</summary>
        public static unsafe SynopUnitResult QuantizeBlockF32Into(
            string scheme,
            ReadOnlySpan<float> values,
            Span<byte> outData,
            Span<float> outScales,
            out nuint writtenDataLen,
            out nuint writtenScalesLen)
        {
            writtenDataLen = 0;
            writtenScalesLen = 0;
            if (scheme == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "scheme is null"));
            }
            int byteCount = Encoding.UTF8.GetByteCount(scheme);
            Span<byte> schemeBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(scheme, schemeBuf);

            nuint actualData = 0;
            nuint actualScales = 0;
            fixed (byte* pScheme = schemeBuf)
            fixed (float* pVals = values)
            fixed (byte* pOutData = outData)
            fixed (float* pOutScales = outScales)
            {
                uint st = NativeMethodsFoundation.synop_dtype_quantize_block_f32(
                    pScheme,
                    pVals,
                    (nuint)values.Length,
                    pOutData,
                    (nuint)outData.Length,
                    &actualData,
                    pOutScales,
                    (nuint)outScales.Length,
                    &actualScales
                );
                writtenDataLen = actualData;
                writtenScalesLen = actualScales;
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<QuantizedBlock> QuantizeBlockF32(string scheme, ReadOnlySpan<float> values)
        {
            SynopResult<QuantRequiredSizes> reqRes = QuantRequiredSizes(scheme, (nuint)values.Length);
            if (reqRes.IsErr) return SynopResult<QuantizedBlock>.Err(reqRes.Error);

            byte[] data = new byte[checked((int)reqRes.Value.DataBytes)];
            float[] scales = new float[checked((int)reqRes.Value.ScaleF32s)];
            SynopUnitResult qRes = QuantizeBlockF32Into(
                scheme,
                values,
                data,
                scales,
                out nuint actualData,
                out nuint actualScales
            );
            if (qRes.IsErr) return SynopResult<QuantizedBlock>.Err(qRes.Error);

            int dLen = checked((int)actualData);
            int sLen = checked((int)actualScales);
            if (dLen != data.Length) Array.Resize(ref data, dLen);
            if (sLen != scales.Length) Array.Resize(ref scales, sLen);
            return SynopResult<QuantizedBlock>.Ok(new QuantizedBlock(data, scales));
        }

        /// <summary>Zero-GC block dequantization into caller-supplied F32 span.</summary>
        public static unsafe SynopUnitResult DequantizeBlockF32Into(
            string scheme,
            ReadOnlySpan<byte> data,
            ReadOnlySpan<float> scales,
            Span<float> outValues)
        {
            if (scheme == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "scheme is null"));
            }
            int byteCount = Encoding.UTF8.GetByteCount(scheme);
            Span<byte> schemeBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(scheme, schemeBuf);

            fixed (byte* pScheme = schemeBuf)
            fixed (byte* pData = data)
            fixed (float* pScales = scales)
            fixed (float* pOut = outValues)
            {
                uint st = NativeMethodsFoundation.synop_dtype_dequantize_block_f32(
                    pScheme,
                    pData,
                    (nuint)data.Length,
                    pScales,
                    (nuint)scales.Length,
                    pOut,
                    (nuint)outValues.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<float[]> DequantizeBlockF32(
            string scheme,
            ReadOnlySpan<byte> data,
            ReadOnlySpan<float> scales,
            int numel)
        {
            if (numel < 0)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "numel must be non-negative");
            }
            float[] dst = new float[numel];
            SynopUnitResult st = DequantizeBlockF32Into(scheme, data, scales, dst);
            return st.IsOk ? SynopResult<float[]>.Ok(dst) : SynopResult<float[]>.Err(st.Error);
        }

        public static unsafe SynopResult<double> QuantizedDotF32(
            string scheme,
            ReadOnlySpan<byte> data,
            ReadOnlySpan<float> scales,
            ReadOnlySpan<float> rhs)
        {
            if (scheme == null)
            {
                return SynopResult<double>.Err(SynopStatus.ErrNullPointer, "scheme is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(scheme);
            Span<byte> schemeBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(scheme, schemeBuf);

            double dot = 0.0;
            fixed (byte* pScheme = schemeBuf)
            fixed (byte* pData = data)
            fixed (float* pScales = scales)
            fixed (float* pRhs = rhs)
            {
                uint st = NativeMethodsFoundation.synop_dtype_quantized_dot_f32(
                    pScheme,
                    pData,
                    (nuint)data.Length,
                    pScales,
                    (nuint)scales.Length,
                    pRhs,
                    (nuint)rhs.Length,
                    &dot
                );
                return st == 0u ? SynopResult<double>.Ok(dot) : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopUnitResult ValidateQuantInnerDim(string scheme, ulong innerDim)
        {
            if (scheme == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "scheme is null"));
            }
            int byteCount = Encoding.UTF8.GetByteCount(scheme);
            Span<byte> schemeBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(scheme, schemeBuf);

            fixed (byte* pScheme = schemeBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_validate_quant_inner_dim(pScheme, innerDim);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static unsafe SynopResult<QuantSliceVerdict> ValidateQuantSlice(
            string scheme,
            ulong innerOffset,
            ulong innerLen,
            bool allowLazyDequant = true)
        {
            if (scheme == null)
            {
                return SynopResult<QuantSliceVerdict>.Err(SynopStatus.ErrNullPointer, "scheme is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(scheme);
            Span<byte> schemeBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(scheme, schemeBuf);

            SynopQuantSliceVerdictNative raw = default;
            fixed (byte* pScheme = schemeBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_validate_quant_slice(
                    pScheme,
                    innerOffset,
                    innerLen,
                    allowLazyDequant,
                    &raw
                );
                return st == 0u
                    ? SynopResult<QuantSliceVerdict>.Ok(new QuantSliceVerdict(&raw))
                    : SynopResult<QuantSliceVerdict>.FromLastError(st);
            }
        }

        public static bool CustomQuantExists(ushort id) => NativeMethodsFoundation.synop_dtype_custom_quant_exists(id);

        /// <summary>Zero-GC bitpacked-1 packing into caller-supplied u64 word span.</summary>
        public static unsafe SynopUnitResult PackBitPacked1Into(
            ReadOnlySpan<float> values,
            float threshold,
            Span<ulong> outWords,
            out nuint writtenWords,
            out ulong activeCount)
        {
            writtenWords = 0;
            activeCount = 0;
            nuint actualWords = 0;
            ulong active = 0;
            fixed (float* pVals = values)
            fixed (ulong* pWords = outWords)
            {
                uint st = NativeMethodsFoundation.synop_dtype_pack_bitpacked1(
                    pVals,
                    (nuint)values.Length,
                    threshold,
                    pWords,
                    (nuint)outWords.Length,
                    &actualWords,
                    &active
                );
                writtenWords = actualWords;
                activeCount = active;
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<BitPackedResult> PackBitPacked1(ReadOnlySpan<float> values, float threshold = 0.5f)
        {
            int reqWords = (values.Length + 63) / 64;
            ulong[] words = new ulong[reqWords];
            SynopUnitResult st = PackBitPacked1Into(
                values,
                threshold,
                words,
                out nuint actualWords,
                out ulong activeCount
            );
            if (st.IsErr) return SynopResult<BitPackedResult>.Err(st.Error);

            int wLen = checked((int)actualWords);
            if (wLen != words.Length) Array.Resize(ref words, wLen);
            return SynopResult<BitPackedResult>.Ok(new BitPackedResult(words, activeCount));
        }

        /// <summary>Zero-GC bitpacked-1 unpacking into caller-supplied F32 span.</summary>
        public static unsafe SynopUnitResult UnpackBitPacked1Into(
            ReadOnlySpan<ulong> words,
            int numBits,
            Span<float> outValues)
        {
            if (numBits < 0)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "numBits must be non-negative"));
            }
            fixed (ulong* pWords = words)
            fixed (float* pOut = outValues)
            {
                uint st = NativeMethodsFoundation.synop_dtype_unpack_bitpacked1(
                    pWords,
                    (nuint)words.Length,
                    (nuint)numBits,
                    pOut,
                    (nuint)outValues.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<float[]> UnpackBitPacked1(ReadOnlySpan<ulong> words, int numBits)
        {
            if (numBits < 0)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "numBits must be non-negative");
            }
            float[] dst = new float[numBits];
            SynopUnitResult st = UnpackBitPacked1Into(words, numBits, dst);
            return st.IsOk ? SynopResult<float[]>.Ok(dst) : SynopResult<float[]>.Err(st.Error);
        }

        /// <summary>Zero-GC active-bit index extraction into caller-supplied u32 span (capacity up to 64).</summary>
        public static unsafe SynopUnitResult IterActiveBitsInto(ulong word, Span<uint> outIndices, out nuint count)
        {
            count = 0;
            nuint actual = 0;
            fixed (uint* pOut = outIndices)
            {
                uint st = NativeMethodsFoundation.synop_dtype_iter_active_bits(
                    word,
                    pOut,
                    (nuint)outIndices.Length,
                    &actual
                );
                count = actual;
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static unsafe SynopResult<uint[]> IterActiveBits(ulong word)
        {
            Span<uint> tmp = stackalloc uint[64];
            SynopUnitResult st = IterActiveBitsInto(word, tmp, out nuint actual);
            if (st.IsErr) return SynopResult<uint[]>.Err(st.Error);
            return SynopResult<uint[]>.Ok(tmp.Slice(0, checked((int)actual)).ToArray());
        }

        public static unsafe SynopResult<float> SurrogateGrad(
            string kind,
            float x,
            float? alpha = null,
            float threshold = 0.0f)
        {
            if (kind == null) return SynopResult<float>.Err(SynopStatus.ErrNullPointer, "kind is null");
            int byteCount = Encoding.UTF8.GetByteCount(kind);
            Span<byte> kindBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(kind, kindBuf);

            bool useDefaultAlpha = !alpha.HasValue;
            float alphaVal = alpha.HasValue ? alpha.Value : 0.0f;
            float grad = 0f;
            fixed (byte* pKind = kindBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_surrogate_grad(
                    pKind,
                    x,
                    alphaVal,
                    useDefaultAlpha,
                    threshold,
                    &grad
                );
                return st == 0u ? SynopResult<float>.Ok(grad) : SynopResult<float>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<float> ComputeFp8Scale(
            float amax,
            string targetDtype,
            int marginExp2 = 0)
        {
            if (targetDtype == null)
            {
                return SynopResult<float>.Err(SynopStatus.ErrNullPointer, "targetDtype is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(targetDtype);
            Span<byte> dtBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(targetDtype, dtBuf);

            float scale = 0f;
            fixed (byte* pDt = dtBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_compute_fp8_scale(amax, pDt, marginExp2, &scale);
                return st == 0u ? SynopResult<float>.Ok(scale) : SynopResult<float>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Nvfp4TwoLevelScales> ComputeNvfp4TwoLevelScales(
            float tensorAmax,
            float blockAmax)
        {
            SynopNvfp4TwoLevelScalesNative raw = default;
            uint st = NativeMethodsFoundation.synop_dtype_compute_nvfp4_two_level_scales(
                tensorAmax,
                blockAmax,
                &raw
            );
            return st == 0u
                ? SynopResult<Nvfp4TwoLevelScales>.Ok(new Nvfp4TwoLevelScales(raw))
                : SynopResult<Nvfp4TwoLevelScales>.FromLastError(st);
        }

        public static unsafe SynopResult<float> ReduceAmaxHistory(
            ReadOnlySpan<float> history,
            string algo = "max",
            float emaDecay = 0.9f)
        {
            if (algo == null) return SynopResult<float>.Err(SynopStatus.ErrNullPointer, "algo is null");
            int byteCount = Encoding.UTF8.GetByteCount(algo);
            Span<byte> algoBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(algo, algoBuf);

            float outAmax = 0f;
            fixed (float* pHist = history)
            fixed (byte* pAlgo = algoBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_reduce_amax_history(
                    pHist,
                    (nuint)history.Length,
                    pAlgo,
                    emaDecay,
                    &outAmax
                );
                return st == 0u ? SynopResult<float>.Ok(outAmax) : SynopResult<float>.FromLastError(st);
            }
        }

        /// <summary>Zero-GC dense byte cast into caller-supplied destination span.</summary>
        public static unsafe SynopUnitResult CastDenseBytesInto(
            ReadOnlySpan<byte> src,
            string srcDtype,
            string dstDtype,
            Span<byte> dst,
            out nuint writtenLen)
        {
            writtenLen = 0;
            if (srcDtype == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "srcDtype is null"));
            if (dstDtype == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "dstDtype is null"));

            int srcDtLen = Encoding.UTF8.GetByteCount(srcDtype);
            Span<byte> srcDtBuf = srcDtLen < 256 ? stackalloc byte[srcDtLen + 1] : new byte[srcDtLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(srcDtype, srcDtBuf);

            int dstDtLen = Encoding.UTF8.GetByteCount(dstDtype);
            Span<byte> dstDtBuf = dstDtLen < 256 ? stackalloc byte[dstDtLen + 1] : new byte[dstDtLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(dstDtype, dstDtBuf);

            nuint actual = 0;
            fixed (byte* pSrc = src)
            fixed (byte* pSrcDt = srcDtBuf)
            fixed (byte* pDstDt = dstDtBuf)
            fixed (byte* pDst = dst)
            {
                uint st = NativeMethodsFoundation.synop_dtype_cast_dense_bytes(
                    pSrc,
                    (nuint)src.Length,
                    pSrcDt,
                    pDstDt,
                    pDst,
                    (nuint)dst.Length,
                    &actual
                );
                writtenLen = actual;
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<byte[]> CastDenseBytes(
            ReadOnlySpan<byte> src,
            string srcDtype,
            string dstDtype)
        {
            SynopResult<DTypeInfo> srcInfo = Info(srcDtype);
            if (srcInfo.IsErr) return SynopResult<byte[]>.Err(srcInfo.Error);
            SynopResult<DTypeInfo> dstInfo = Info(dstDtype);
            if (dstInfo.IsErr) return SynopResult<byte[]>.Err(dstInfo.Error);

            int sb = checked((int)srcInfo.Value.ByteSize);
            int db = checked((int)dstInfo.Value.ByteSize);
            if (sb == 0 || (src.Length % sb) != 0)
            {
                return SynopResult<byte[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "src byte length must be a multiple of src_dtype byte_size"
                );
            }

            byte[] dst = new byte[(src.Length / sb) * db];
            SynopUnitResult st = CastDenseBytesInto(src, srcDtype, dstDtype, dst, out nuint actual);
            if (st.IsErr) return SynopResult<byte[]>.Err(st.Error);

            int outLen = checked((int)actual);
            if (outLen != dst.Length) Array.Resize(ref dst, outLen);
            return SynopResult<byte[]>.Ok(dst);
        }

        /// <summary>Zero-GC FP4 E2M1 x2 encoding into caller-supplied byte span.</summary>
        public static unsafe SynopUnitResult EncodeFp4E2M1X2Into(
            ReadOnlySpan<float> src,
            Span<byte> dst,
            out nuint writtenLen)
        {
            writtenLen = 0;
            nuint actual = 0;
            fixed (float* pSrc = src)
            fixed (byte* pDst = dst)
            {
                uint st = NativeMethodsFoundation.synop_dtype_encode_fp4_e2m1_x2(
                    pSrc,
                    (nuint)src.Length,
                    pDst,
                    (nuint)dst.Length,
                    &actual
                );
                writtenLen = actual;
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<byte[]> EncodeFp4E2M1X2(ReadOnlySpan<float> src)
        {
            if ((src.Length % 2) != 0)
            {
                return SynopResult<byte[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "encode_fp4_e2m1_x2 requires even element count"
                );
            }
            byte[] dst = new byte[src.Length / 2];
            SynopUnitResult st = EncodeFp4E2M1X2Into(src, dst, out nuint actual);
            if (st.IsErr) return SynopResult<byte[]>.Err(st.Error);

            int outLen = checked((int)actual);
            if (outLen != dst.Length) Array.Resize(ref dst, outLen);
            return SynopResult<byte[]>.Ok(dst);
        }

        /// <summary>Zero-GC FP4 E2M1 x2 decoding into caller-supplied F32 span.</summary>
        public static unsafe SynopUnitResult DecodeFp4E2M1X2Into(
            ReadOnlySpan<byte> src,
            Span<float> dst,
            out nuint writtenLen)
        {
            writtenLen = 0;
            nuint actual = 0;
            fixed (byte* pSrc = src)
            fixed (float* pDst = dst)
            {
                uint st = NativeMethodsFoundation.synop_dtype_decode_fp4_e2m1_x2(
                    pSrc,
                    (nuint)src.Length,
                    pDst,
                    (nuint)dst.Length,
                    &actual
                );
                writtenLen = actual;
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<float[]> DecodeFp4E2M1X2(ReadOnlySpan<byte> src)
        {
            float[] dst = new float[src.Length * 2];
            SynopUnitResult st = DecodeFp4E2M1X2Into(src, dst, out nuint actual);
            if (st.IsErr) return SynopResult<float[]>.Err(st.Error);

            int outLen = checked((int)actual);
            if (outLen != dst.Length) Array.Resize(ref dst, outLen);
            return SynopResult<float[]>.Ok(dst);
        }

        public static unsafe SynopResult<Complex128Pair> ComplexMulF64(
            double aRe,
            double aIm,
            double bRe,
            double bIm)
        {
            SynopComplex128PairNative raw = default;
            uint st = NativeMethodsFoundation.synop_dtype_complex_mul_f64(aRe, aIm, bRe, bIm, &raw);
            return st == 0u
                ? SynopResult<Complex128Pair>.Ok(new Complex128Pair(raw))
                : SynopResult<Complex128Pair>.FromLastError(st);
        }

        public static unsafe SynopResult<Complex128Pair> ReadDenseElemC128(
            ReadOnlySpan<byte> buf,
            string dtype,
            nuint index)
        {
            if (dtype == null)
            {
                return SynopResult<Complex128Pair>.Err(SynopStatus.ErrNullPointer, "dtype is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(dtype);
            Span<byte> dtBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(dtype, dtBuf);

            SynopComplex128PairNative raw = default;
            fixed (byte* pBuf = buf)
            fixed (byte* pDt = dtBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_read_dense_elem_c128(
                    pBuf,
                    (nuint)buf.Length,
                    pDt,
                    index,
                    &raw
                );
                return st == 0u
                    ? SynopResult<Complex128Pair>.Ok(new Complex128Pair(raw))
                    : SynopResult<Complex128Pair>.FromLastError(st);
            }
        }

        /// <summary>Zero-GC complex element write into caller-supplied byte span.</summary>
        public static unsafe SynopUnitResult WriteDenseElemC128Into(
            string dtype,
            double re,
            double im,
            Span<byte> outBuf,
            out nuint written)
        {
            written = 0;
            if (dtype == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "dtype is null"));
            }
            int byteCount = Encoding.UTF8.GetByteCount(dtype);
            Span<byte> dtBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(dtype, dtBuf);

            nuint actual = 0;
            fixed (byte* pDt = dtBuf)
            fixed (byte* pOut = outBuf)
            {
                uint st = NativeMethodsFoundation.synop_dtype_write_dense_elem_c128(
                    pDt,
                    re,
                    im,
                    pOut,
                    (nuint)outBuf.Length,
                    &actual
                );
                written = actual;
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static unsafe SynopResult<byte[]> WriteDenseElemC128(string dtype, double re, double im)
        {
            Span<byte> tmp = stackalloc byte[32];
            SynopUnitResult st = WriteDenseElemC128Into(dtype, re, im, tmp, out nuint written);
            if (st.IsErr) return SynopResult<byte[]>.Err(st.Error);
            return SynopResult<byte[]>.Ok(tmp.Slice(0, checked((int)written)).ToArray());
        }

        public static unsafe SynopResult<float> FiniteF32(float value)
        {
            float outVal = 0f;
            uint st = NativeMethodsFoundation.synop_dtype_finite_f32(value, &outVal);
            return st == 0u ? SynopResult<float>.Ok(outVal) : SynopResult<float>.FromLastError(st);
        }

        public static unsafe SynopResult<double> FiniteF64(double value)
        {
            double outVal = 0.0;
            uint st = NativeMethodsFoundation.synop_dtype_finite_f64(value, &outVal);
            return st == 0u ? SynopResult<double>.Ok(outVal) : SynopResult<double>.FromLastError(st);
        }

        public static unsafe SynopResult<SynOP.Foundation.Philox4x32Block> Philox4x32Block(
            uint key0,
            uint key1,
            uint c0,
            uint c1,
            uint c2,
            uint c3)
        {
            uint* out4 = stackalloc uint[4];
            uint st = NativeMethodsFoundation.synop_dtype_philox4x32_block(key0, key1, c0, c1, c2, c3, out4);
            return st == 0u
                ? SynopResult<SynOP.Foundation.Philox4x32Block>.Ok(
                    new SynOP.Foundation.Philox4x32Block(out4[0], out4[1], out4[2], out4[3])
                )
                : SynopResult<SynOP.Foundation.Philox4x32Block>.FromLastError(st);
        }

        public static unsafe SynopResult<SynOP.Foundation.RngDomains> RngDomains()
        {
            SynopRngDomainsNative raw = default;
            uint st = NativeMethodsFoundation.synop_dtype_rng_domains(&raw);
            return st == 0u
                ? SynopResult<SynOP.Foundation.RngDomains>.Ok(new SynOP.Foundation.RngDomains(raw))
                : SynopResult<SynOP.Foundation.RngDomains>.FromLastError(st);
        }

        public static unsafe SynopResult<DTypeCodecCatalog> CodecCatalog()
        {
            SynopDTypeCodecCatalogNative raw = default;
            uint st = NativeMethodsFoundation.synop_dtype_codec_catalog(&raw);
            return st == 0u
                ? SynopResult<DTypeCodecCatalog>.Ok(new DTypeCodecCatalog(raw))
                : SynopResult<DTypeCodecCatalog>.FromLastError(st);
        }
    }
}
