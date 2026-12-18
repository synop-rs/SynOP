package rs.synop.nn;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeNn;

/**
 * Immutable mirror of C99 POD {@code SynopNnCatalog} (64 bytes, align 4).
 */
public record NnCatalog(
        int pubUseSymbolCount,
        int linearBytes,
        int llamaConfigBytes,
        int llamaModelBytes,
        int kvCacheBytes,
        int universalAttnBytes,
        int linearAttnBytes,
        int universalMoeBytes,
        int sparseAttnBytes,
        int engramBlockBytes,
        int hnetBlockBytes,
        int noiseFlowSchedulerBytes,
        int discreteDiffusionBytes,
        int spikformerBlockBytes,
        int graphBatchBytes,
        int actionDynamicsBytes
) {
    static NnCatalog readFrom(MemorySegment seg) {
        return new NnCatalog(
                (int) NativeNn.VH_CAT_PUB_USE_SYMBOL_COUNT.get(seg, 0L),
                (int) NativeNn.VH_CAT_LINEAR_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_LLAMA_CONFIG_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_LLAMA_MODEL_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_KV_CACHE_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_UNIVERSAL_ATTN_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_LINEAR_ATTN_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_UNIVERSAL_MOE_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_SPARSE_ATTN_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_ENGRAM_BLOCK_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_HNET_BLOCK_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_NOISE_FLOW_SCHEDULER_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_DISCRETE_DIFFUSION_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_SPIKFORMER_BLOCK_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_GRAPH_BATCH_BYTES.get(seg, 0L),
                (int) NativeNn.VH_CAT_ACTION_DYNAMICS_BYTES.get(seg, 0L));
    }
}
