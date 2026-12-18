package rs.synop.model;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelQatStePolicyInfo} (8 bytes, align 4).
 */
public record QatStePolicyInfo(
        int surrogateKind,
        int mode,
        boolean isDualAxis,
        boolean stochasticBwdRounding,
        boolean clampGradOutsideRange
) {
    static QatStePolicyInfo readFrom(MemorySegment seg) {
        return new QatStePolicyInfo(
                (int) NativeModel.VH_QAT_SURROGATE_KIND.get(seg, 0L),
                Byte.toUnsignedInt((byte) NativeModel.VH_QAT_MODE.get(seg, 0L)),
                ((byte) NativeModel.VH_QAT_IS_DUAL_AXIS.get(seg, 0L)) != 0,
                ((byte) NativeModel.VH_QAT_STOCHASTIC_BWD_ROUNDING.get(seg, 0L)) != 0,
                ((byte) NativeModel.VH_QAT_CLAMP_GRAD_OUTSIDE_RANGE.get(seg, 0L)) != 0);
    }
}
