package rs.synop.model;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelKvCachePrecisionInfo} (84 bytes, align 4).
 */
public record KvCachePrecisionInfo(
        String kDtype,
        String vDtype,
        String scaleDtype,
        int quantGroupSize,
        int descaleGranularity,
        int kScaling,
        int vScaling,
        boolean allowFp8QkGemm,
        boolean forceFp32SoftmaxLse,
        boolean isValid
) {
    static KvCachePrecisionInfo readFrom(MemorySegment seg) {
        return new KvCachePrecisionInfo(
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_KVP_K_DTYPE, 24),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_KVP_V_DTYPE, 24),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_KVP_SCALE_DTYPE, 24),
                (int) NativeModel.VH_KVP_QUANT_GROUP_SIZE.get(seg, 0L),
                Byte.toUnsignedInt((byte) NativeModel.VH_KVP_DESCALE_GRANULARITY.get(seg, 0L)),
                Byte.toUnsignedInt((byte) NativeModel.VH_KVP_K_SCALING.get(seg, 0L)),
                Byte.toUnsignedInt((byte) NativeModel.VH_KVP_V_SCALING.get(seg, 0L)),
                ((byte) NativeModel.VH_KVP_ALLOW_FP8_QK_GEMM.get(seg, 0L)) != 0,
                ((byte) NativeModel.VH_KVP_FORCE_FP32_SOFTMAX_LSE.get(seg, 0L)) != 0,
                ((byte) NativeModel.VH_KVP_IS_VALID.get(seg, 0L)) != 0);
    }
}
