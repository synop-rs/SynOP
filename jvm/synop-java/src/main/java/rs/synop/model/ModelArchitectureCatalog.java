package rs.synop.model;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelArchitectureCatalog} (48 bytes, align 4).
 */
public record ModelArchitectureCatalog(
        int exportedSymbolCount,
        int builtinRecipeCount,
        int quantRecipePresetCount,
        int weightSourceFormatCount,
        int gpt2UnicodeVocabSize,
        int modelConfigBytes,
        int pathPrecisionEntryBytes,
        int stateEpochStampBytes,
        int modalityHashBytes,
        int modalitySpanHeaderBytes,
        int weightShardEntryBytes
) {
    static ModelArchitectureCatalog readFrom(MemorySegment seg) {
        return new ModelArchitectureCatalog(
                (int) NativeModel.VH_CAT_EXPORTED_SYMBOL_COUNT.get(seg, 0L),
                (int) NativeModel.VH_CAT_BUILTIN_RECIPE_COUNT.get(seg, 0L),
                (int) NativeModel.VH_CAT_QUANT_RECIPE_PRESET_COUNT.get(seg, 0L),
                (int) NativeModel.VH_CAT_WEIGHT_SOURCE_FORMAT_COUNT.get(seg, 0L),
                (int) NativeModel.VH_CAT_GPT2_UNICODE_VOCAB_SIZE.get(seg, 0L),
                (int) NativeModel.VH_CAT_MODEL_CONFIG_BYTES.get(seg, 0L),
                (int) NativeModel.VH_CAT_PATH_PRECISION_ENTRY_BYTES.get(seg, 0L),
                (int) NativeModel.VH_CAT_STATE_EPOCH_STAMP_BYTES.get(seg, 0L),
                (int) NativeModel.VH_CAT_MODALITY_HASH_BYTES.get(seg, 0L),
                (int) NativeModel.VH_CAT_MODALITY_SPAN_HEADER_BYTES.get(seg, 0L),
                (int) NativeModel.VH_CAT_WEIGHT_SHARD_ENTRY_BYTES.get(seg, 0L));
    }
}
