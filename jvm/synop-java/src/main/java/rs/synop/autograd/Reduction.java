package rs.synop.autograd;

import rs.synop.nativeabi.NativeAutograd;

/**
 * Loss reduction mode matching {@code SYNOP_REDUCTION_*} in {@code synop_c_autograd.h}.
 */
public enum Reduction {
    MEAN(NativeAutograd.SYNOP_REDUCTION_MEAN),
    SUM(NativeAutograd.SYNOP_REDUCTION_SUM),
    NONE(NativeAutograd.SYNOP_REDUCTION_NONE);

    private final int tag;

    Reduction(int tag) {
        this.tag = tag;
    }

    public int tag() {
        return tag;
    }
}
