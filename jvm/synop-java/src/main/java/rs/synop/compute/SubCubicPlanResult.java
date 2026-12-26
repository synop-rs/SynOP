package rs.synop.compute;

import java.lang.foreign.MemorySegment;
import rs.synop.compute.ComputeOps.SubCubicPrecisionMode;
import rs.synop.compute.ComputeOps.SubCubicRecursionMode;
import rs.synop.nativeabi.NativeCompute;

/**
 * Execution plan returned by {@code synop_subcubic_select_plan}
 * (mirrors {@code SynopSubCubicPlanResult}, 32 bytes, align 8).
 */
public record SubCubicPlanResult(
        double theoreticalFlopRatio,
        int recursionModeCode,
        int subGemmCount,
        int k1KernelCount,
        int k4KernelCount,
        int precisionModeCode,
        boolean preservesBf16Output
) {
    public SubCubicRecursionMode recursionMode() {
        return SubCubicRecursionMode.fromCode(recursionModeCode);
    }

    public SubCubicPrecisionMode precisionMode() {
        return SubCubicPrecisionMode.fromCode(precisionModeCode);
    }

    public static SubCubicPlanResult fromNative(MemorySegment seg) {
        return new SubCubicPlanResult(
                (double) NativeCompute.VH_SC_PLAN_THEORETICAL_FLOP_RATIO.get(seg, 0L),
                (int) NativeCompute.VH_SC_PLAN_RECURSION_MODE.get(seg, 0L),
                (int) NativeCompute.VH_SC_PLAN_SUB_GEMM_COUNT.get(seg, 0L),
                (int) NativeCompute.VH_SC_PLAN_K1_KERNEL_COUNT.get(seg, 0L),
                (int) NativeCompute.VH_SC_PLAN_K4_KERNEL_COUNT.get(seg, 0L),
                (int) NativeCompute.VH_SC_PLAN_PRECISION_MODE.get(seg, 0L),
                ((byte) NativeCompute.VH_SC_PLAN_PRESERVES_BF16_OUTPUT.get(seg, 0L)) != 0);
    }
}
