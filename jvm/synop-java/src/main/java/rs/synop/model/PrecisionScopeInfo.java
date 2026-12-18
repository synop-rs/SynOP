package rs.synop.model;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelPrecisionScopeInfo} (152 bytes, align 1).
 */
public record PrecisionScopeInfo(
        String forwardDtype,
        String backwardDtype,
        String accumDtype,
        String normAccumDtype,
        String softmaxAccumDtype,
        String residualDtype,
        boolean allowTf32,
        boolean allowFp8Gemm
) {
    static PrecisionScopeInfo readFrom(MemorySegment seg) {
        return new PrecisionScopeInfo(
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_PSCOPE_FORWARD_DTYPE, 24),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_PSCOPE_BACKWARD_DTYPE, 24),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_PSCOPE_ACCUM_DTYPE, 24),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_PSCOPE_NORM_ACCUM_DTYPE, 24),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_PSCOPE_SOFTMAX_ACCUM_DTYPE, 24),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_PSCOPE_RESIDUAL_DTYPE, 24),
                ((byte) NativeModel.VH_PSCOPE_ALLOW_TF32.get(seg, 0L)) != 0,
                ((byte) NativeModel.VH_PSCOPE_ALLOW_FP8_GEMM.get(seg, 0L)) != 0);
    }
}
