package rs.synop.compute;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import rs.synop.compute.ComputeOps.SubCubicPrecisionMode;
import rs.synop.compute.ComputeOps.SubCubicRecursionMode;
import rs.synop.nativeabi.NativeCompute;

/**
 * Configuration for SubCubic-LLM ({@code arXiv:2612.40290}) Strassen-Winograd GEMM and plan
 * selection (mirrors {@code SynopSubCubicConfig}, 40 bytes, align 8).
 */
public record SubCubicConfig(
        int recursionMode,
        int precisionMode,
        long cubicCutoffMinDim,
        long sw2MinDim,
        long seed,
        boolean enablePermutation
) {
    public SubCubicConfig(
            SubCubicRecursionMode recursionMode,
            SubCubicPrecisionMode precisionMode,
            long cubicCutoffMinDim,
            long sw2MinDim,
            long seed,
            boolean enablePermutation) {
        this(
                recursionMode == null
                        ? NativeCompute.SYNOP_SUBCUBIC_RECURSION_AUTO
                        : recursionMode.code(),
                precisionMode == null
                        ? NativeCompute.SYNOP_SUBCUBIC_PRECISION_FP32
                        : precisionMode.code(),
                cubicCutoffMinDim,
                sw2MinDim,
                seed,
                enablePermutation);
    }

    public static SubCubicConfig defaults() {
        return new SubCubicConfig(
                NativeCompute.SYNOP_SUBCUBIC_RECURSION_AUTO,
                NativeCompute.SYNOP_SUBCUBIC_PRECISION_FP32,
                256L,
                2048L,
                0x517CC1B727220A95L,
                false);
    }

    public MemorySegment toNative(Arena arena) {
        MemorySegment seg = arena.allocate(NativeCompute.SUBCUBIC_CONFIG_LAYOUT);
        seg.fill((byte) 0);
        NativeCompute.VH_SC_CFG_RECURSION_MODE.set(seg, 0L, recursionMode);
        NativeCompute.VH_SC_CFG_PRECISION_MODE.set(seg, 0L, precisionMode);
        NativeCompute.VH_SC_CFG_CUBIC_CUTOFF_MIN_DIM.set(seg, 0L, cubicCutoffMinDim);
        NativeCompute.VH_SC_CFG_SW2_MIN_DIM.set(seg, 0L, sw2MinDim);
        NativeCompute.VH_SC_CFG_SEED.set(seg, 0L, seed);
        NativeCompute.VH_SC_CFG_ENABLE_PERMUTATION.set(seg, 0L, (byte) (enablePermutation ? 1 : 0));
        return seg;
    }
}
