package rs.synop.model;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelHfConfigInfo} (112 bytes, align 8).
 */
public record HfConfigInfo(
        double ropeTheta,
        double rmsNormEps,
        int vocabSize,
        int hiddenSize,
        int intermediateSize,
        int numHiddenLayers,
        int numAttentionHeads,
        int numKeyValueHeads,
        int architecturesCount,
        String modelType
) {
    static HfConfigInfo readFrom(MemorySegment seg) {
        return new HfConfigInfo(
                (double) NativeModel.VH_HF_ROPE_THETA.get(seg, 0L),
                (double) NativeModel.VH_HF_RMS_NORM_EPS.get(seg, 0L),
                (int) NativeModel.VH_HF_VOCAB_SIZE.get(seg, 0L),
                (int) NativeModel.VH_HF_HIDDEN_SIZE.get(seg, 0L),
                (int) NativeModel.VH_HF_INTERMEDIATE_SIZE.get(seg, 0L),
                (int) NativeModel.VH_HF_NUM_HIDDEN_LAYERS.get(seg, 0L),
                (int) NativeModel.VH_HF_NUM_ATTENTION_HEADS.get(seg, 0L),
                (int) NativeModel.VH_HF_NUM_KEY_VALUE_HEADS.get(seg, 0L),
                (int) NativeModel.VH_HF_ARCHITECTURES_COUNT.get(seg, 0L),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_HF_MODEL_TYPE, 64));
    }
}
