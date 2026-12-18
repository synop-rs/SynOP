package rs.synop.nn;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeNn;

/**
 * Immutable mirror of C99 POD {@code SynopNnDiffusionStepConfig} (32 bytes, align 4).
 */
public record DiffusionStepConfig(
        int predictionType,
        int varianceType,
        int numInferenceSteps,
        float clipSample,
        float dynamicThresholdingRatio,
        boolean hasClipSample,
        boolean hasDynamicThresholding,
        float flowSChurn,
        float flowSNoise
) {
    void writeTo(MemorySegment seg) {
        NativeNn.VH_DIFF_PREDICTION_TYPE.set(seg, 0L, predictionType);
        NativeNn.VH_DIFF_VARIANCE_TYPE.set(seg, 0L, varianceType);
        NativeNn.VH_DIFF_NUM_INFERENCE_STEPS.set(seg, 0L, numInferenceSteps);
        NativeNn.VH_DIFF_CLIP_SAMPLE.set(seg, 0L, clipSample);
        NativeNn.VH_DIFF_DYNAMIC_THRESHOLDING_RATIO.set(seg, 0L, dynamicThresholdingRatio);
        NativeNn.VH_DIFF_HAS_CLIP_SAMPLE.set(seg, 0L, (byte) (hasClipSample ? 1 : 0));
        NativeNn.VH_DIFF_HAS_DYNAMIC_THRESHOLDING.set(seg, 0L, (byte) (hasDynamicThresholding ? 1 : 0));
        NativeNn.VH_DIFF_FLOW_S_CHURN.set(seg, 0L, flowSChurn);
        NativeNn.VH_DIFF_FLOW_S_NOISE.set(seg, 0L, flowSNoise);
    }
}
