package rs.synop.nn;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeNn;

/**
 * Immutable mirror of C99 POD {@code SynopNnLlamaConfig} (32 bytes, align 4).
 */
public record LlamaConfig(
        int vocabSize,
        int dModel,
        int nLayers,
        int nHeads,
        int nKvHeads,
        int dFf,
        float ropeTheta,
        float rmsEps
) {
    void writeTo(MemorySegment seg) {
        NativeNn.VH_LLAMA_VOCAB_SIZE.set(seg, 0L, vocabSize);
        NativeNn.VH_LLAMA_D_MODEL.set(seg, 0L, dModel);
        NativeNn.VH_LLAMA_N_LAYERS.set(seg, 0L, nLayers);
        NativeNn.VH_LLAMA_N_HEADS.set(seg, 0L, nHeads);
        NativeNn.VH_LLAMA_N_KV_HEADS.set(seg, 0L, nKvHeads);
        NativeNn.VH_LLAMA_D_FF.set(seg, 0L, dFf);
        NativeNn.VH_LLAMA_ROPE_THETA.set(seg, 0L, ropeTheta);
        NativeNn.VH_LLAMA_RMS_EPS.set(seg, 0L, rmsEps);
    }
}
