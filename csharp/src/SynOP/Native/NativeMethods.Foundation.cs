using System;
using System.Runtime.InteropServices;
using System.Text;

namespace SynOP.Native
{
    // ============================================================================
    // Foundation #1: `synop-dtype` POD Structs (exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 112-byte C99 POD matching SynopDTypeInfo (SYNOP_STATIC_ASSERT == 112).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopDTypeInfoNative
    {
        public fixed byte CanonicalName[64];
        public fixed byte Category[32];
        public uint BitWidth;
        public uint ByteSize;
        public byte IsFloating;
        public byte IsInteger;
        public byte IsComplex;
        public byte IsSigned;
        public byte IsFp8;
        public fixed byte Pad[3];
    }

    /// <summary>Exact 64-byte C99 POD matching SynopFloatSpecInfo (SYNOP_STATIC_ASSERT == 64).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopFloatSpecInfoNative
    {
        public fixed byte Name[32];
        public uint ExpBits;
        public uint MantissaBits;
        public int Bias;
        public uint TotalBits;
        public int MinExponent;
        public int MaxExponent;
        public byte IsSubByte;
        public byte HasInf;
        public byte HasNan;
        public byte SupportsSubnormal;
        public byte IsSigned;
        public fixed byte Pad[3];
    }

    /// <summary>Exact 96-byte C99 POD matching SynopFloatSpecLimitsInfo (SYNOP_STATIC_ASSERT == 96).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopFloatSpecLimitsInfoNative
    {
        public fixed byte DefaultRounding[32];
        public double MaxFiniteF32;
        public double MinNormalF32;
        public uint TotalBits;
        public int MinExponent;
        public int MaxExponent;
        public uint MinNormalBits;
        public uint MaxFiniteBits;
        public uint LowestFiniteBits;
        public uint MinSubnormalBits;
        public uint PosInfBits;
        public uint NegInfBits;
        public uint CanonicalNanBits;
        public byte HasMinSubnormal;
        public byte HasPosInf;
        public byte HasNegInf;
        public byte HasCanonicalNan;
        public fixed byte Pad[4];
    }

    /// <summary>Exact 108-byte C99 POD matching SynopQuantBlockSpecInfo (SYNOP_STATIC_ASSERT == 108).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopQuantBlockSpecInfoNative
    {
        public fixed byte Scheme[32];
        public fixed byte ScaleGranularity[32];
        public fixed byte ScaleStorage[32];
        public uint BlockElements;
        public uint DataBlockBytes;
        public uint AlignmentBytes;
    }

    /// <summary>Exact 72-byte C99 POD matching SynopQuantSliceVerdict (SYNOP_STATIC_ASSERT == 72).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopQuantSliceVerdictNative
    {
        public fixed byte Kind[32];
        public ulong StartBlock;
        public ulong NumBlocks;
        public ulong DataByteOffset;
        public ulong ElemTrimLeft;
        public ulong ElemTrimRight;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopNvfp4TwoLevelScales (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopNvfp4TwoLevelScalesNative
    {
        public double GlobalScale;
        public uint BlockScaleBits;
        public uint Pad;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopComplex128Pair (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopComplex128PairNative
    {
        public double Re;
        public double Im;
    }

    /// <summary>Exact 104-byte C99 POD matching SynopRngDomains (SYNOP_STATIC_ASSERT == 104).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRngDomainsNative
    {
        public ulong WeightInit;
        public ulong Dropout;
        public ulong DiffusionInit;
        public ulong DiffusionStep;
        public ulong DiffusionTimestep;
        public ulong DlmCorrupt;
        public ulong DlmSample;
        public ulong DlmRemask;
        public ulong TokenSample;
        public ulong SpecVerify;
        public ulong DataShuffle;
        public ulong SketchLinalg;
        public ulong Telemetry;
    }

    /// <summary>Exact 52-byte C99 POD matching SynopDTypeCodecCatalog (SYNOP_STATIC_ASSERT == 52).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopDTypeCodecCatalogNative
    {
        public uint Complex32Bytes;
        public uint Complex64Bytes;
        public uint Complex128Bytes;
        public uint Complex256Bytes;
        public uint GgufQ4_0BlockBytes;
        public uint GgufQ8_0BlockBytes;
        public uint GgufQ4KBlockBytes;
        public uint GgufQ5KBlockBytes;
        public uint GgufQ6KBlockBytes;
        public uint GgufIq2XxsBlockBytes;
        public uint GgufIq4NlBlockBytes;
        public uint DTypeTagBytes;
        public uint StorageFormatTagBytes;
    }

    // ============================================================================
    // Foundation #2: `synop-opschema` POD Structs (exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 592-byte C99 POD matching SynopOpDescriptorInfo (SYNOP_STATIC_ASSERT == 592).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopOpDescriptorInfoNative
    {
        public uint Opcode;
        public uint ArityIn;
        public uint ArityOut;
        public uint ArgCount;
        public uint ReturnCount;
        public uint Pad;
        public ulong Flags;
        public fixed byte Name[64];
        public fixed byte QualifiedName[96];
        public fixed byte OpNamespace[32];
        public fixed byte Domain[48];
        public fixed byte AdjointPolicy[64];
        public fixed byte Doc[256];
    }

    /// <summary>Exact 208-byte C99 POD matching SynopOpNumericPolicyInfo (SYNOP_STATIC_ASSERT == 208).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopOpNumericPolicyInfoNative
    {
        public ulong LowPrecAllowMask;
        public uint Fp32CoordOperandMask;
        public uint Pad;
        public fixed byte InputPromoteRule[48];
        public fixed byte CoordAndAuxGuard[48];
        public fixed byte FwdAccumDType[32];
        public fixed byte BwdAccumDType[32];
        public fixed byte MinReduceDType[32];
    }

    /// <summary>Exact 1056-byte C99 POD matching SynopOpDetailsInfo (SYNOP_STATIC_ASSERT == 1056).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopOpDetailsInfoNative
    {
        public uint Opcode;
        public uint ArgCount;
        public uint ReturnCount;
        public uint Pad;
        public fixed byte Name[64];
        public fixed byte QualifiedName[96];
        public fixed byte Domain[48];
        public fixed byte AdjointPolicy[64];
        public fixed byte ArgsSummary[256];
        public fixed byte ReturnsSummary[256];
        public fixed byte Doc[256];
    }

    /// <summary>Exact 136-byte C99 POD matching SynopInferredTensorMeta (SYNOP_STATIC_ASSERT == 136).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopInferredTensorMetaNative
    {
        public fixed long Dims[8];
        public uint Rank;
        public uint Pad;
        public fixed byte Format[64];
    }

    /// <summary>Exact 132-byte C99 POD matching SynopCompileContextCheck (SYNOP_STATIC_ASSERT == 132).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopCompileContextCheckNative
    {
        public fixed byte Stance[32];
        public fixed byte ExecMode[32];
        public fixed byte SdpaPref[32];
        public fixed byte DenormalMode[32];
        public byte AllowsRecompile;
        public byte IsLazy;
        public fixed byte Pad[2];
    }

    /// <summary>Exact 36-byte C99 POD matching SynopOpSchemaSlotCatalog (SYNOP_STATIC_ASSERT == 36).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopOpSchemaSlotCatalogNative
    {
        public uint SchemaAbiVersion;
        public uint CoreOpTableLen;
        public uint CoreOpSlotsLen;
        public uint ActiveSlotCount;
        public uint PathIdBytes;
        public uint RegionIdBytes;
        public uint ShardingSpecIdBytes;
        public uint SymDimIdBytes;
        public uint AliasGroupIdBytes;
    }

    /// <summary>
    /// Stage 1 Foundation P/Invoke declarations over Pure C99 `synop_c_foundation.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop-dtype` (52 functions) and `synop-opschema` (10 functions) with strictly
    /// blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsFoundation
    {
        static NativeMethodsFoundation()
        {
            SynopNativeLib.EnsureInitialized();
        }

        /// <summary>Decodes a fixed-capacity NUL-terminated UTF-8 C buffer without unmanaged marshaling.</summary>
        internal static string DecodeFixedUtf8(byte* ptr, int capacity)
        {
            if (ptr == null || capacity <= 0)
            {
                return string.Empty;
            }
            int len = 0;
            while (len < capacity && ptr[len] != 0)
            {
                len++;
            }
            return len == 0 ? string.Empty : Encoding.UTF8.GetString(ptr, len);
        }

        /// <summary>Encodes a managed string into a caller-supplied UTF-8 buffer with trailing NUL byte.</summary>
        internal static int WriteUtf8NullTerminated(string value, Span<byte> destination)
        {
            int written = value.Length > 0 ? Encoding.UTF8.GetBytes(value.AsSpan(), destination) : 0;
            destination[written] = 0;
            return written;
        }

        // ============================================================================
        // Foundation #1: `synop-dtype` Functions (52 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern nuint synop_dtype_count();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_name_at(nuint idx, byte* outBuf, nuint bufCap, nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_info(byte* nameCstr, SynopDTypeInfoNative* outInfo);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_classify_cast(
            byte* srcCstr,
            byte* dstCstr,
            byte* outBuf,
            nuint bufCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_category(byte* nameCstr, byte* outBuf, nuint bufCap, nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_float_spec_info(byte* nameCstr, SynopFloatSpecInfoNative* outInfo);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_float_spec_limits(byte* nameCstr, SynopFloatSpecLimitsInfoNative* outInfo);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_softfloat_roundtrip_f32(byte* specName, float value, float* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_softfloat_roundtrip_f32_slice(
            byte* specName,
            byte* roundingMode,
            float* values,
            nuint len,
            float* outValues
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern nuint synop_dtype_quant_scheme_count();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_quant_scheme_name_at(
            nuint idx,
            byte* outBuf,
            nuint bufCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_quant_block_spec(byte* scheme, SynopQuantBlockSpecInfoNative* outInfo);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_quant_required_sizes(
            byte* scheme,
            nuint numel,
            nuint* outDataBytes,
            nuint* outScaleF32s
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_quantize_block_f32(
            byte* scheme,
            float* values,
            nuint len,
            byte* outData,
            nuint dataCap,
            nuint* outDataLen,
            float* outScales,
            nuint scalesCap,
            nuint* outScalesLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_dequantize_block_f32(
            byte* scheme,
            byte* data,
            nuint dataLen,
            float* scales,
            nuint scalesLen,
            float* outValues,
            nuint numel
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_quantized_dot_f32(
            byte* scheme,
            byte* data,
            nuint dataLen,
            float* scales,
            nuint scalesLen,
            float* rhs,
            nuint rhsLen,
            double* outDot
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_validate_quant_inner_dim(byte* scheme, ulong innerDim);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_validate_quant_slice(
            byte* scheme,
            ulong innerOffset,
            ulong innerLen,
            [MarshalAs(UnmanagedType.I1)] bool allowLazyDequant,
            SynopQuantSliceVerdictNative* outVerdict
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.I1)]
        internal static extern bool synop_dtype_custom_quant_exists(ushort id);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_pack_bitpacked1(
            float* values,
            nuint len,
            float threshold,
            ulong* outWords,
            nuint wordsCap,
            nuint* outWordCount,
            ulong* outActiveCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_unpack_bitpacked1(
            ulong* words,
            nuint wordCount,
            nuint numBits,
            float* outValues,
            nuint outCap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_iter_active_bits(
            ulong word,
            uint* outIndices,
            nuint cap,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_surrogate_grad(
            byte* kind,
            float x,
            float alpha,
            [MarshalAs(UnmanagedType.I1)] bool useDefaultAlpha,
            float threshold,
            float* outGrad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_compute_fp8_scale(
            float amax,
            byte* targetDtype,
            int marginExp2,
            float* outScale
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_compute_nvfp4_two_level_scales(
            float tensorAmax,
            float blockAmax,
            SynopNvfp4TwoLevelScalesNative* outScales
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_reduce_amax_history(
            float* history,
            nuint len,
            byte* algo,
            float emaDecay,
            float* outAmax
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_cast_dense_bytes(
            byte* src,
            nuint srcLen,
            byte* srcDtype,
            byte* dstDtype,
            byte* dst,
            nuint dstCap,
            nuint* outDstLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_encode_fp4_e2m1_x2(
            float* src,
            nuint srcLen,
            byte* dst,
            nuint dstCap,
            nuint* outDstLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_decode_fp4_e2m1_x2(
            byte* src,
            nuint srcLen,
            float* dst,
            nuint dstCap,
            nuint* outDstLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_complex_mul_f64(
            double aRe,
            double aIm,
            double bRe,
            double bIm,
            SynopComplex128PairNative* outPair
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_read_dense_elem_c128(
            byte* buf,
            nuint bufLen,
            byte* dtype,
            nuint idx,
            SynopComplex128PairNative* outPair
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_write_dense_elem_c128(
            byte* dtype,
            double re,
            double im,
            byte* outBuf,
            nuint bufCap,
            nuint* outWritten
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_finite_f32(float v, float* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_finite_f64(double v, double* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_philox4x32_block(
            uint key0,
            uint key1,
            uint c0,
            uint c1,
            uint c2,
            uint c3,
            uint* out4
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_new(ulong seed, ulong domain, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_fork(IntPtr handle, ulong subTag, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_philox_rng_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_next_u32(IntPtr handle, uint* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_next_u64(IntPtr handle, ulong* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_next_unit_f32(IntPtr handle, float* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_next_open01_f32(IntPtr handle, float* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_next_unit_f64(IntPtr handle, double* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_next_open01_f64(IntPtr handle, double* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_next_rademacher_f64(IntPtr handle, double* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_next_bounded_u32(IntPtr handle, uint bound, uint* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_next_bounded_u64(IntPtr handle, ulong bound, ulong* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_next_uniform_f32_fill(IntPtr handle, float* outValues, nuint count);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_next_normal_f32_fill(IntPtr handle, float* outValues, nuint count);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_philox_rng_shuffle_indices(IntPtr handle, uint* outIndices, nuint n);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_rng_domains(SynopRngDomainsNative* outDomains);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_codec_catalog(SynopDTypeCodecCatalogNative* outCatalog);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_turboquant_mse_roundtrip_f32(
            float* input,
            nuint len,
            byte bits,
            ulong seed,
            float* outReconstructed,
            float* outVectorNorm,
            nuint* outPackedBytes
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dtype_turboquant_prod_inner_product_f32(
            float* q,
            float* k,
            nuint len,
            byte bits,
            ulong seed,
            float* outInnerProduct,
            nuint* outPackedBytes
        );

        // ============================================================================
        // Foundation #2: `synop-opschema` Functions (10 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_opschema_total_defined_core_ops();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern nuint synop_opschema_list_count();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_opschema_get_at(nuint idx, SynopOpDescriptorInfoNative* outInfo);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_opschema_get_op(uint opcode, SynopOpDescriptorInfoNative* outInfo);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_opschema_get_op_by_name(byte* name, SynopOpDescriptorInfoNative* outInfo);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_opschema_get_numeric_policy(
            uint opcode,
            SynopOpNumericPolicyInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_opschema_get_op_details(uint opcode, SynopOpDetailsInfoNative* outInfo);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_opschema_infer_core_op_meta(
            uint opcode,
            nuint inputCount,
            nuint* inputRanks,
            long* inputDimsFlat,
            nuint inputDimsTotal,
            byte** inputDtypes,
            SynopInferredTensorMetaNative* outMetas,
            nuint outCap,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_opschema_check_compile_context(
            byte* stance,
            byte* execMode,
            byte* sdpaPref,
            [MarshalAs(UnmanagedType.I1)] bool flushDenormals,
            uint frameCount,
            uint accumCount,
            SynopCompileContextCheckNative* outCheck
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_opschema_slot_catalog(SynopOpSchemaSlotCatalogNative* outCatalog);
    }
}
