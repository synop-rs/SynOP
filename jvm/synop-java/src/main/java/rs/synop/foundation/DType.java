package rs.synop.foundation;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeFoundation;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Idiomatic Java 23 wrapper over Foundation #1 ({@code synop-dtype}, 52 C99 ABI functions
 * and 9 C99 POD structs + opaque RAII {@link PhiloxRng}).
 */
public final class DType {
    private DType() {}

    // =========================================================================
    // POD & Composite DTO Records
    // =========================================================================

    public record DTypeInfo(
            String canonicalName,
            String category,
            int bitWidth,
            int byteSize,
            boolean isFloating,
            boolean isInteger,
            boolean isComplex,
            boolean isSigned,
            boolean isFp8) {}

    public record FloatSpecInfo(
            String name,
            int expBits,
            int mantissaBits,
            int bias,
            int totalBits,
            int minExponent,
            int maxExponent,
            boolean isSubByte,
            boolean hasInf,
            boolean hasNan,
            boolean supportsSubnormal,
            boolean isSigned) {}

    public record FloatSpecLimitsInfo(
            String defaultRounding,
            double maxFiniteF32,
            double minNormalF32,
            int totalBits,
            int minExponent,
            int maxExponent,
            int minNormalBits,
            int maxFiniteBits,
            int lowestFiniteBits,
            int minSubnormalBits,
            int posInfBits,
            int negInfBits,
            int canonicalNanBits,
            boolean hasMinSubnormal,
            boolean hasPosInf,
            boolean hasNegInf,
            boolean hasCanonicalNan) {}

    public record QuantBlockSpecInfo(
            String scheme,
            String scaleGranularity,
            String scaleStorage,
            int blockElements,
            int dataBlockBytes,
            int alignmentBytes) {}

    public record QuantRequiredSizes(long dataBytes, long scaleF32s) {}

    public record QuantizedBlock(byte[] data, float[] scales) {}

    public record QuantSliceVerdict(
            String kind,
            long startBlock,
            long numBlocks,
            long dataByteOffset,
            long elemTrimLeft,
            long elemTrimRight) {}

    public record BitPackedResult(long[] words, long activeCount) {}

    public record Nvfp4TwoLevelScales(double globalScale, int blockScaleBits) {}

    public record Complex128Pair(double re, double im) {}

    public record RngDomains(
            long weightInit,
            long dropout,
            long diffusionInit,
            long diffusionStep,
            long diffusionTimestep,
            long dlmCorrupt,
            long dlmSample,
            long dlmRemask,
            long tokenSample,
            long specVerify,
            long dataShuffle,
            long sketchLinalg,
            long telemetry) {}

    public record DTypeCodecCatalog(
            int complex32Bytes,
            int complex64Bytes,
            int complex128Bytes,
            int complex256Bytes,
            int ggufQ4_0BlockBytes,
            int ggufQ8_0BlockBytes,
            int ggufQ4KBlockBytes,
            int ggufQ5KBlockBytes,
            int ggufQ6KBlockBytes,
            int ggufIq2XxsBlockBytes,
            int ggufIq4NlBlockBytes,
            int dtypeTagBytes,
            int storageFormatTagBytes) {}

    // =========================================================================
    // Scalar DType Introspection
    // =========================================================================

    public static long count() {
        try {
            return (long) NativeFoundation.SYNOP_DTYPE_COUNT.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<String> nameAt(long idx) {
        try (Arena arena = Arena.ofConfined()) {
            long cap = 128L;
            MemorySegment buf = arena.allocate(cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFoundation.SYNOP_DTYPE_NAME_AT.invokeExact(idx, buf, cap, outLen);
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && len + 1L > cap) {
                cap = len + 1L;
                buf = arena.allocate(cap);
                status = (int) NativeFoundation.SYNOP_DTYPE_NAME_AT.invokeExact(idx, buf, cap, outLen);
                len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readUtf8Slice(buf, len));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<List<String>> allNames() {
        long n = count();
        if (n > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "dtype count overflow: " + n);
        }
        List<String> names = new ArrayList<>((int) n);
        for (long i = 0; i < n; i++) {
            SynopResult<String> res = nameAt(i);
            if (res.isErr()) {
                return SynopResult.err(res.error());
            }
            names.add(res.unwrap());
        }
        return SynopResult.ok(List.copyOf(names));
    }

    public static SynopResult<DTypeInfo> info(String name) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = allocCString(arena, name);
            MemorySegment out = arena.allocate(NativeFoundation.DTYPE_INFO_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_INFO.invokeExact(nameSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DTypeInfo(
                    NativeFoundation.readFixedCString(out, NativeFoundation.OFF_DTYPE_INFO_CANONICAL_NAME, 64L),
                    NativeFoundation.readFixedCString(out, NativeFoundation.OFF_DTYPE_INFO_CATEGORY, 32L),
                    (int) NativeFoundation.VH_DTYPE_INFO_BIT_WIDTH.get(out, 0L),
                    (int) NativeFoundation.VH_DTYPE_INFO_BYTE_SIZE.get(out, 0L),
                    ((byte) NativeFoundation.VH_DTYPE_INFO_IS_FLOATING.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_DTYPE_INFO_IS_INTEGER.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_DTYPE_INFO_IS_COMPLEX.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_DTYPE_INFO_IS_SIGNED.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_DTYPE_INFO_IS_FP8.get(out, 0L)) != 0));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<String> classifyCast(String srcDtype, String dstDtype) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = allocCString(arena, srcDtype);
            MemorySegment dstSeg = allocCString(arena, dstDtype);
            long cap = 128L;
            MemorySegment buf = arena.allocate(cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFoundation.SYNOP_DTYPE_CLASSIFY_CAST.invokeExact(
                    srcSeg, dstSeg, buf, cap, outLen);
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && len + 1L > cap) {
                cap = len + 1L;
                buf = arena.allocate(cap);
                status = (int) NativeFoundation.SYNOP_DTYPE_CLASSIFY_CAST.invokeExact(
                        srcSeg, dstSeg, buf, cap, outLen);
                len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readUtf8Slice(buf, len));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<String> category(String name) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = allocCString(arena, name);
            long cap = 128L;
            MemorySegment buf = arena.allocate(cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFoundation.SYNOP_DTYPE_CATEGORY.invokeExact(
                    nameSeg, buf, cap, outLen);
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && len + 1L > cap) {
                cap = len + 1L;
                buf = arena.allocate(cap);
                status = (int) NativeFoundation.SYNOP_DTYPE_CATEGORY.invokeExact(
                        nameSeg, buf, cap, outLen);
                len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readUtf8Slice(buf, len));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // FloatSpec & SoftFloat
    // =========================================================================

    public static SynopResult<FloatSpecInfo> floatSpecInfo(String name) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = allocCString(arena, name);
            MemorySegment out = arena.allocate(NativeFoundation.FLOAT_SPEC_INFO_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_FLOAT_SPEC_INFO.invokeExact(nameSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FloatSpecInfo(
                    NativeFoundation.readFixedCString(out, NativeFoundation.OFF_FLOAT_SPEC_NAME, 32L),
                    (int) NativeFoundation.VH_FLOAT_SPEC_EXP_BITS.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_SPEC_MANTISSA_BITS.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_SPEC_BIAS.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_SPEC_TOTAL_BITS.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_SPEC_MIN_EXPONENT.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_SPEC_MAX_EXPONENT.get(out, 0L),
                    ((byte) NativeFoundation.VH_FLOAT_SPEC_IS_SUB_BYTE.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_FLOAT_SPEC_HAS_INF.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_FLOAT_SPEC_HAS_NAN.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_FLOAT_SPEC_SUPPORTS_SUBNORMAL.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_FLOAT_SPEC_IS_SIGNED.get(out, 0L)) != 0));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<FloatSpecLimitsInfo> floatSpecLimits(String name) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = allocCString(arena, name);
            MemorySegment out = arena.allocate(NativeFoundation.FLOAT_SPEC_LIMITS_INFO_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_FLOAT_SPEC_LIMITS.invokeExact(nameSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FloatSpecLimitsInfo(
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_FLOAT_LIMITS_DEFAULT_ROUNDING, 32L),
                    (double) NativeFoundation.VH_FLOAT_LIMITS_MAX_FINITE_F32.get(out, 0L),
                    (double) NativeFoundation.VH_FLOAT_LIMITS_MIN_NORMAL_F32.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_LIMITS_TOTAL_BITS.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_LIMITS_MIN_EXPONENT.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_LIMITS_MAX_EXPONENT.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_LIMITS_MIN_NORMAL_BITS.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_LIMITS_MAX_FINITE_BITS.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_LIMITS_LOWEST_FINITE_BITS.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_LIMITS_MIN_SUBNORMAL_BITS.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_LIMITS_POS_INF_BITS.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_LIMITS_NEG_INF_BITS.get(out, 0L),
                    (int) NativeFoundation.VH_FLOAT_LIMITS_CANONICAL_NAN_BITS.get(out, 0L),
                    ((byte) NativeFoundation.VH_FLOAT_LIMITS_HAS_MIN_SUBNORMAL.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_FLOAT_LIMITS_HAS_POS_INF.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_FLOAT_LIMITS_HAS_NEG_INF.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_FLOAT_LIMITS_HAS_CANONICAL_NAN.get(out, 0L)) != 0));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> softfloatRoundtripF32(String specName, float value) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment specSeg = allocCString(arena, specName);
            MemorySegment outVal = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_SOFTFLOAT_ROUNDTRIP_F32.invokeExact(
                    specSeg, value, outVal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outVal.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> softfloatRoundtripF32Slice(
            String specName, String roundingMode, float[] values) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment specSeg = allocCString(arena, specName);
            MemorySegment rmSeg = allocCString(arena, roundingMode);
            long len = values == null ? 1L : values.length;
            MemorySegment srcSeg = allocFloatArray(arena, values);
            MemorySegment dstSeg = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, len));
            int status = (int) NativeFoundation.SYNOP_DTYPE_SOFTFLOAT_ROUNDTRIP_F32_SLICE.invokeExact(
                    specSeg, rmSeg, srcSeg, len, dstSeg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(values.length == 0
                    ? new float[0]
                    : dstSeg.asSlice(0L, (long) values.length * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Quantization Schemes & Block Codecs
    // =========================================================================

    public static long quantSchemeCount() {
        try {
            return (long) NativeFoundation.SYNOP_DTYPE_QUANT_SCHEME_COUNT.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<String> quantSchemeNameAt(long idx) {
        try (Arena arena = Arena.ofConfined()) {
            long cap = 128L;
            MemorySegment buf = arena.allocate(cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFoundation.SYNOP_DTYPE_QUANT_SCHEME_NAME_AT.invokeExact(
                    idx, buf, cap, outLen);
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && len + 1L > cap) {
                cap = len + 1L;
                buf = arena.allocate(cap);
                status = (int) NativeFoundation.SYNOP_DTYPE_QUANT_SCHEME_NAME_AT.invokeExact(
                        idx, buf, cap, outLen);
                len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readUtf8Slice(buf, len));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<List<String>> allQuantSchemeNames() {
        long n = quantSchemeCount();
        if (n > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "quant scheme count overflow: " + n);
        }
        List<String> names = new ArrayList<>((int) n);
        for (long i = 0; i < n; i++) {
            SynopResult<String> res = quantSchemeNameAt(i);
            if (res.isErr()) {
                return SynopResult.err(res.error());
            }
            names.add(res.unwrap());
        }
        return SynopResult.ok(List.copyOf(names));
    }

    public static SynopResult<QuantBlockSpecInfo> quantBlockSpec(String scheme) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment schemeSeg = allocCString(arena, scheme);
            MemorySegment out = arena.allocate(NativeFoundation.QUANT_BLOCK_SPEC_INFO_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_QUANT_BLOCK_SPEC.invokeExact(schemeSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new QuantBlockSpecInfo(
                    NativeFoundation.readFixedCString(out, NativeFoundation.OFF_QUANT_SPEC_SCHEME, 32L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_QUANT_SPEC_SCALE_GRANULARITY, 32L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_QUANT_SPEC_SCALE_STORAGE, 32L),
                    (int) NativeFoundation.VH_QUANT_SPEC_BLOCK_ELEMENTS.get(out, 0L),
                    (int) NativeFoundation.VH_QUANT_SPEC_DATA_BLOCK_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_QUANT_SPEC_ALIGNMENT_BYTES.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<QuantRequiredSizes> quantRequiredSizes(String scheme, long numel) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment schemeSeg = allocCString(arena, scheme);
            MemorySegment outDataBytes = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outScaleF32s = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFoundation.SYNOP_DTYPE_QUANT_REQUIRED_SIZES.invokeExact(
                    schemeSeg, numel, outDataBytes, outScaleF32s);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new QuantRequiredSizes(
                    outDataBytes.get(ValueLayout.JAVA_LONG, 0L),
                    outScaleF32s.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<QuantizedBlock> quantizeBlockF32(String scheme, float[] values) {
        if (values == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "values must not be null");
        }
        SynopResult<QuantRequiredSizes> reqRes = quantRequiredSizes(scheme, values.length);
        if (reqRes.isErr()) {
            return SynopResult.err(reqRes.error());
        }
        QuantRequiredSizes req = reqRes.unwrap();
        if (req.dataBytes() > Integer.MAX_VALUE || req.scaleF32s() > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "quantized buffer size exceeds int range");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment schemeSeg = allocCString(arena, scheme);
            MemorySegment valsSeg = allocFloatArray(arena, values);
            MemorySegment outData = arena.allocate(ValueLayout.JAVA_BYTE, Math.max(1L, req.dataBytes()));
            MemorySegment outDataLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outScales = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, req.scaleF32s()));
            MemorySegment outScalesLen = arena.allocate(ValueLayout.JAVA_LONG);

            int status = (int) NativeFoundation.SYNOP_DTYPE_QUANTIZE_BLOCK_F32.invokeExact(
                    schemeSeg,
                    valsSeg,
                    (long) values.length,
                    outData,
                    req.dataBytes(),
                    outDataLen,
                    outScales,
                    req.scaleF32s(),
                    outScalesLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long actualDataLen = outDataLen.get(ValueLayout.JAVA_LONG, 0L);
            long actualScalesLen = outScalesLen.get(ValueLayout.JAVA_LONG, 0L);
            byte[] dataArr = actualDataLen == 0L
                    ? new byte[0]
                    : outData.asSlice(0L, actualDataLen).toArray(ValueLayout.JAVA_BYTE);
            float[] scalesArr = actualScalesLen == 0L
                    ? new float[0]
                    : outScales.asSlice(0L, actualScalesLen * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT);
            return SynopResult.ok(new QuantizedBlock(dataArr, scalesArr));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> dequantizeBlockF32(
            String scheme, byte[] data, float[] scales, int numel) {
        if (numel < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "numel must be non-negative: " + numel);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment schemeSeg = allocCString(arena, scheme);
            MemorySegment dataSeg = allocByteArray(arena, data);
            long dataLen = data == null ? 1L : data.length;
            MemorySegment scalesSeg = allocFloatArray(arena, scales);
            long scalesLen = scales == null ? 1L : scales.length;
            MemorySegment outVals = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, numel));
            int status = (int) NativeFoundation.SYNOP_DTYPE_DEQUANTIZE_BLOCK_F32.invokeExact(
                    schemeSeg, dataSeg, dataLen, scalesSeg, scalesLen, outVals, (long) numel);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(numel == 0
                    ? new float[0]
                    : outVals.asSlice(0L, (long) numel * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> quantizedDotF32(
            String scheme, byte[] data, float[] scales, float[] rhs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment schemeSeg = allocCString(arena, scheme);
            MemorySegment dataSeg = allocByteArray(arena, data);
            long dataLen = data == null ? 1L : data.length;
            MemorySegment scalesSeg = allocFloatArray(arena, scales);
            long scalesLen = scales == null ? 1L : scales.length;
            MemorySegment rhsSeg = allocFloatArray(arena, rhs);
            long rhsLen = rhs == null ? 1L : rhs.length;
            MemorySegment outDot = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeFoundation.SYNOP_DTYPE_QUANTIZED_DOT_F32.invokeExact(
                    schemeSeg, dataSeg, dataLen, scalesSeg, scalesLen, rhsSeg, rhsLen, outDot);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outDot.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Void> validateQuantInnerDim(String scheme, long innerDim) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment schemeSeg = allocCString(arena, scheme);
            int status = (int) NativeFoundation.SYNOP_DTYPE_VALIDATE_QUANT_INNER_DIM.invokeExact(
                    schemeSeg, innerDim);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<QuantSliceVerdict> validateQuantSlice(
            String scheme, long innerOffset, long innerLen, boolean allowLazyDequant) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment schemeSeg = allocCString(arena, scheme);
            MemorySegment out = arena.allocate(NativeFoundation.QUANT_SLICE_VERDICT_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_VALIDATE_QUANT_SLICE.invokeExact(
                    schemeSeg, innerOffset, innerLen, allowLazyDequant, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new QuantSliceVerdict(
                    NativeFoundation.readFixedCString(out, NativeFoundation.OFF_QUANT_SLICE_KIND, 32L),
                    (long) NativeFoundation.VH_QUANT_SLICE_START_BLOCK.get(out, 0L),
                    (long) NativeFoundation.VH_QUANT_SLICE_NUM_BLOCKS.get(out, 0L),
                    (long) NativeFoundation.VH_QUANT_SLICE_DATA_BYTE_OFFSET.get(out, 0L),
                    (long) NativeFoundation.VH_QUANT_SLICE_ELEM_TRIM_LEFT.get(out, 0L),
                    (long) NativeFoundation.VH_QUANT_SLICE_ELEM_TRIM_RIGHT.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static boolean customQuantExists(int id) {
        if (id < 0 || id > 0xFFFF) {
            return false;
        }
        try {
            return (boolean) NativeFoundation.SYNOP_DTYPE_CUSTOM_QUANT_EXISTS.invokeExact((short) id);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // BitPacked1 & Surrogate Gradients
    // =========================================================================

    public static SynopResult<BitPackedResult> packBitPacked1(float[] values, float threshold) {
        try (Arena arena = Arena.ofConfined()) {
            long len = values == null ? 1L : values.length;
            MemorySegment srcSeg = allocFloatArray(arena, values);
            long wordsCap = values == null ? 1L : Math.max(1L, (values.length + 63L) / 64L);
            MemorySegment outWords = arena.allocate(ValueLayout.JAVA_LONG, wordsCap);
            MemorySegment outWordCount = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outActiveCount = arena.allocate(ValueLayout.JAVA_LONG);

            int status = (int) NativeFoundation.SYNOP_DTYPE_PACK_BITPACKED1.invokeExact(
                    srcSeg, len, threshold, outWords, wordsCap, outWordCount, outActiveCount);
            long reqWords = outWordCount.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && reqWords > wordsCap) {
                wordsCap = reqWords;
                outWords = arena.allocate(ValueLayout.JAVA_LONG, wordsCap);
                status = (int) NativeFoundation.SYNOP_DTYPE_PACK_BITPACKED1.invokeExact(
                        srcSeg, len, threshold, outWords, wordsCap, outWordCount, outActiveCount);
                reqWords = outWordCount.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long[] wordsArr = reqWords == 0L
                    ? new long[0]
                    : outWords.asSlice(0L, reqWords * Long.BYTES).toArray(ValueLayout.JAVA_LONG);
            long activeCount = outActiveCount.get(ValueLayout.JAVA_LONG, 0L);
            return SynopResult.ok(new BitPackedResult(wordsArr, activeCount));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> unpackBitPacked1(long[] words, int numBits) {
        if (numBits < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "numBits must be non-negative: " + numBits);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment wordsSeg = allocLongArray(arena, words);
            long wordCount = words == null ? 1L : words.length;
            MemorySegment outVals = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, numBits));
            int status = (int) NativeFoundation.SYNOP_DTYPE_UNPACK_BITPACKED1.invokeExact(
                    wordsSeg, wordCount, (long) numBits, outVals, (long) numBits);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(numBits == 0
                    ? new float[0]
                    : outVals.asSlice(0L, (long) numBits * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<int[]> iterActiveBits(long word) {
        try (Arena arena = Arena.ofConfined()) {
            long cap = 64L;
            MemorySegment outIndices = arena.allocate(ValueLayout.JAVA_INT, cap);
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFoundation.SYNOP_DTYPE_ITER_ACTIVE_BITS.invokeExact(
                    word, outIndices, cap, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long count = outCount.get(ValueLayout.JAVA_LONG, 0L);
            return SynopResult.ok(count == 0L
                    ? new int[0]
                    : outIndices.asSlice(0L, count * Integer.BYTES).toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> surrogateGrad(
            String kind, float x, float alpha, boolean useDefaultAlpha, float threshold) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment kindSeg = allocCString(arena, kind);
            MemorySegment outGrad = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_SURROGATE_GRAD.invokeExact(
                    kindSeg, x, alpha, useDefaultAlpha, threshold, outGrad);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outGrad.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // FP8 / NVFP4 Scaling, Amax Reduction & Dense Casting
    // =========================================================================

    public static SynopResult<Float> computeFp8Scale(
            float amax, String targetDtype, int marginExp2) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dtSeg = allocCString(arena, targetDtype);
            MemorySegment outScale = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_COMPUTE_FP8_SCALE.invokeExact(
                    amax, dtSeg, marginExp2, outScale);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outScale.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Nvfp4TwoLevelScales> computeNvfp4TwoLevelScales(
            float tensorAmax, float blockAmax) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFoundation.NVFP4_TWO_LEVEL_SCALES_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_COMPUTE_NVFP4_TWO_LEVEL_SCALES.invokeExact(
                    tensorAmax, blockAmax, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Nvfp4TwoLevelScales(
                    (double) NativeFoundation.VH_NVFP4_GLOBAL_SCALE.get(out, 0L),
                    (int) NativeFoundation.VH_NVFP4_BLOCK_SCALE_BITS.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> reduceAmaxHistory(
            float[] history, String algo, float emaDecay) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment histSeg = allocFloatArray(arena, history);
            long len = history == null ? 1L : history.length;
            MemorySegment algoSeg = allocCString(arena, algo);
            MemorySegment outAmax = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_REDUCE_AMAX_HISTORY.invokeExact(
                    histSeg, len, algoSeg, emaDecay, outAmax);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outAmax.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<byte[]> castDenseBytes(
            byte[] src, String srcDtype, String dstDtype) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = allocByteArray(arena, src);
            long srcLen = src == null ? 1L : src.length;
            MemorySegment srcDtSeg = allocCString(arena, srcDtype);
            MemorySegment dstDtSeg = allocCString(arena, dstDtype);
            long dstCap = src == null ? 64L : Math.max(64L, src.length * 4L);
            MemorySegment dstSeg = arena.allocate(ValueLayout.JAVA_BYTE, dstCap);
            MemorySegment outDstLen = arena.allocate(ValueLayout.JAVA_LONG);

            int status = (int) NativeFoundation.SYNOP_DTYPE_CAST_DENSE_BYTES.invokeExact(
                    srcSeg, srcLen, srcDtSeg, dstDtSeg, dstSeg, dstCap, outDstLen);
            long req = outDstLen.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && req > dstCap) {
                dstCap = req;
                dstSeg = arena.allocate(ValueLayout.JAVA_BYTE, dstCap);
                status = (int) NativeFoundation.SYNOP_DTYPE_CAST_DENSE_BYTES.invokeExact(
                        srcSeg, srcLen, srcDtSeg, dstDtSeg, dstSeg, dstCap, outDstLen);
                req = outDstLen.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(req == 0L
                    ? new byte[0]
                    : dstSeg.asSlice(0L, req).toArray(ValueLayout.JAVA_BYTE));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // FP4 E2M1 x2, Complex128, Dense Element I/O, Finite Validators
    // =========================================================================

    public static SynopResult<byte[]> encodeFp4E2m1X2(float[] src) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = allocFloatArray(arena, src);
            long srcLen = src == null ? 1L : src.length;
            long dstCap = src == null ? 1L : Math.max(1L, src.length / 2L);
            MemorySegment dstSeg = arena.allocate(ValueLayout.JAVA_BYTE, dstCap);
            MemorySegment outDstLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFoundation.SYNOP_DTYPE_ENCODE_FP4_E2M1_X2.invokeExact(
                    srcSeg, srcLen, dstSeg, dstCap, outDstLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long actual = outDstLen.get(ValueLayout.JAVA_LONG, 0L);
            return SynopResult.ok(actual == 0L
                    ? new byte[0]
                    : dstSeg.asSlice(0L, actual).toArray(ValueLayout.JAVA_BYTE));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> decodeFp4E2m1X2(byte[] src) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = allocByteArray(arena, src);
            long srcLen = src == null ? 1L : src.length;
            long dstCap = src == null ? 2L : Math.max(1L, src.length * 2L);
            MemorySegment dstSeg = arena.allocate(ValueLayout.JAVA_FLOAT, dstCap);
            MemorySegment outDstLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFoundation.SYNOP_DTYPE_DECODE_FP4_E2M1_X2.invokeExact(
                    srcSeg, srcLen, dstSeg, dstCap, outDstLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long actual = outDstLen.get(ValueLayout.JAVA_LONG, 0L);
            return SynopResult.ok(actual == 0L
                    ? new float[0]
                    : dstSeg.asSlice(0L, actual * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Complex128Pair> complexMulF64(
            double aRe, double aIm, double bRe, double bIm) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFoundation.COMPLEX128_PAIR_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_COMPLEX_MUL_F64.invokeExact(
                    aRe, aIm, bRe, bIm, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Complex128Pair(
                    (double) NativeFoundation.VH_COMPLEX128_RE.get(out, 0L),
                    (double) NativeFoundation.VH_COMPLEX128_IM.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Complex128Pair> readDenseElemC128(
            byte[] buf, String dtype, long idx) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bufSeg = allocByteArray(arena, buf);
            long bufLen = buf == null ? 1L : buf.length;
            MemorySegment dtSeg = allocCString(arena, dtype);
            MemorySegment out = arena.allocate(NativeFoundation.COMPLEX128_PAIR_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_READ_DENSE_ELEM_C128.invokeExact(
                    bufSeg, bufLen, dtSeg, idx, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Complex128Pair(
                    (double) NativeFoundation.VH_COMPLEX128_RE.get(out, 0L),
                    (double) NativeFoundation.VH_COMPLEX128_IM.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<byte[]> writeDenseElemC128(String dtype, double re, double im) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dtSeg = allocCString(arena, dtype);
            long cap = 64L;
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_BYTE, cap);
            MemorySegment outWritten = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFoundation.SYNOP_DTYPE_WRITE_DENSE_ELEM_C128.invokeExact(
                    dtSeg, re, im, outBuf, cap, outWritten);
            long written = outWritten.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && written > cap) {
                cap = written;
                outBuf = arena.allocate(ValueLayout.JAVA_BYTE, cap);
                status = (int) NativeFoundation.SYNOP_DTYPE_WRITE_DENSE_ELEM_C128.invokeExact(
                        dtSeg, re, im, outBuf, cap, outWritten);
                written = outWritten.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(written == 0L
                    ? new byte[0]
                    : outBuf.asSlice(0L, written).toArray(ValueLayout.JAVA_BYTE));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> finiteF32(float v) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_FINITE_F32.invokeExact(v, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> finiteF64(double v) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeFoundation.SYNOP_DTYPE_FINITE_F64.invokeExact(v, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Philox4x32 Stateless Block, RngDomains & Codec Catalog
    // =========================================================================

    public static SynopResult<int[]> philox4x32Block(
            int key0, int key1, int c0, int c1, int c2, int c3) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out4 = arena.allocate(ValueLayout.JAVA_INT, 4L);
            int status = (int) NativeFoundation.SYNOP_DTYPE_PHILOX4X32_BLOCK.invokeExact(
                    key0, key1, c0, c1, c2, c3, out4);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out4.toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<RngDomains> rngDomains() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFoundation.RNG_DOMAINS_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_RNG_DOMAINS.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RngDomains(
                    (long) NativeFoundation.VH_RNG_WEIGHT_INIT.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_DROPOUT.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_DIFFUSION_INIT.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_DIFFUSION_STEP.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_DIFFUSION_TIMESTEP.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_DLM_CORRUPT.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_DLM_SAMPLE.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_DLM_REMASK.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_TOKEN_SAMPLE.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_SPEC_VERIFY.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_DATA_SHUFFLE.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_SKETCH_LINALG.get(out, 0L),
                    (long) NativeFoundation.VH_RNG_TELEMETRY.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<DTypeCodecCatalog> codecCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFoundation.DTYPE_CODEC_CATALOG_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_DTYPE_CODEC_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DTypeCodecCatalog(
                    (int) NativeFoundation.VH_CODEC_COMPLEX32_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_COMPLEX64_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_COMPLEX128_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_COMPLEX256_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_GGUF_Q4_0_BLOCK_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_GGUF_Q8_0_BLOCK_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_GGUF_Q4_K_BLOCK_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_GGUF_Q5_K_BLOCK_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_GGUF_Q6_K_BLOCK_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_GGUF_IQ2_XXS_BLOCK_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_GGUF_IQ4_NL_BLOCK_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_DTYPE_TAG_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_CODEC_STORAGE_FORMAT_TAG_BYTES.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Stateful RAII PhiloxRng (15 C99 symbols)
    // =========================================================================

    /**
     * RAII wrapper over an opaque 8-byte Rust {@code SynopPhiloxRngHandle}.
     *
     * <p>Calling {@link #close()} is idempotent and releases native memory deterministically via
     * {@code synop_philox_rng_free}.
     */
    public static final class PhiloxRng implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private PhiloxRng(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<PhiloxRng> create(long seed, long domain) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEW.invokeExact(
                        seed, domain, outHandle);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new PhiloxRng(outHandle.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public boolean isValid() {
            return !handle.get().equals(MemorySegment.NULL);
        }

        public MemorySegment rawHandle() {
            return handle.get();
        }

        public SynopResult<PhiloxRng> fork(long subTag) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_FORK.invokeExact(
                        rawHandle(), subTag, outHandle);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new PhiloxRng(outHandle.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        @Override
        public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try {
                    NativeFoundation.SYNOP_PHILOX_RNG_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Integer> nextU32() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEXT_U32.invokeExact(
                        rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Long> nextU64() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEXT_U64.invokeExact(
                        rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Float> nextUnitF32() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEXT_UNIT_F32.invokeExact(
                        rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Float> nextOpen01F32() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEXT_OPEN01_F32.invokeExact(
                        rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Double> nextUnitF64() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_DOUBLE);
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEXT_UNIT_F64.invokeExact(
                        rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_DOUBLE, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Double> nextOpen01F64() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_DOUBLE);
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEXT_OPEN01_F64.invokeExact(
                        rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_DOUBLE, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Double> nextRademacherF64() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_DOUBLE);
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEXT_RADEMACHER_F64.invokeExact(
                        rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_DOUBLE, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Integer> nextBoundedU32(int bound) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEXT_BOUNDED_U32.invokeExact(
                        rawHandle(), bound, out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Long> nextBoundedU64(long bound) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEXT_BOUNDED_U64.invokeExact(
                        rawHandle(), bound, out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<float[]> nextUniformF32Fill(int count) {
            if (count < 0) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "count must be non-negative: " + count);
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, count));
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEXT_UNIFORM_F32_FILL.invokeExact(
                        rawHandle(), out, (long) count);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(count == 0
                        ? new float[0]
                        : out.asSlice(0L, (long) count * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<float[]> nextNormalF32Fill(int count) {
            if (count < 0) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "count must be non-negative: " + count);
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, count));
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_NEXT_NORMAL_F32_FILL.invokeExact(
                        rawHandle(), out, (long) count);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(count == 0
                        ? new float[0]
                        : out.asSlice(0L, (long) count * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<int[]> shuffleIndices(int n) {
            if (n < 0) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "n must be non-negative: " + n);
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_INT, Math.max(1L, n));
                int status = (int) NativeFoundation.SYNOP_PHILOX_RNG_SHUFFLE_INDICES.invokeExact(
                        rawHandle(), out, (long) n);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(n == 0
                        ? new int[0]
                        : out.asSlice(0L, (long) n * Integer.BYTES).toArray(ValueLayout.JAVA_INT));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // Internal Marshaling Helpers
    // =========================================================================

    private static MemorySegment allocCString(Arena arena, String s) {
        return s == null ? MemorySegment.NULL : arena.allocateFrom(s, StandardCharsets.UTF_8);
    }

    private static MemorySegment allocFloatArray(Arena arena, float[] arr) {
        if (arr == null) {
            return MemorySegment.NULL;
        }
        return arr.length == 0
                ? arena.allocate(ValueLayout.JAVA_FLOAT, 1L)
                : arena.allocateFrom(ValueLayout.JAVA_FLOAT, arr);
    }

    private static MemorySegment allocByteArray(Arena arena, byte[] arr) {
        if (arr == null) {
            return MemorySegment.NULL;
        }
        return arr.length == 0
                ? arena.allocate(ValueLayout.JAVA_BYTE, 1L)
                : arena.allocateFrom(ValueLayout.JAVA_BYTE, arr);
    }

    private static MemorySegment allocLongArray(Arena arena, long[] arr) {
        if (arr == null) {
            return MemorySegment.NULL;
        }
        return arr.length == 0
                ? arena.allocate(ValueLayout.JAVA_LONG, 1L)
                : arena.allocateFrom(ValueLayout.JAVA_LONG, arr);
    }

    private static String readUtf8Slice(MemorySegment buf, long len) {
        if (len <= 0L) {
            return "";
        }
        byte[] bytes = buf.asSlice(0L, len).toArray(ValueLayout.JAVA_BYTE);
        return new String(bytes, StandardCharsets.UTF_8);
    }
}
