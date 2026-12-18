package rs.synop.vision;

/**
 * Snapshot of C99 {@code SynopVisionLayerCatalog} (128 bytes).
 */
public record VisionLayerCatalog(
        int pubUseSymbolCount,
        int blockCount,
        int reexportedNnLayerCount,
        int opFnCount,
        int adaptiveAvgPool2dBytes,
        int avgPool2dBytes,
        int batchNorm1dBytes,
        int batchNorm2dBytes,
        int conv1dBytes,
        int conv2dBytes,
        int dropPathBytes,
        int dropout2dBytes,
        int groupNormBytes,
        int instanceNorm2dBytes,
        int layerNormBytes,
        int maxPool2dBytes,
        int pad2dBytes,
        int pixelShuffleBytes,
        int pixelUnshuffleBytes,
        int upsample2dBytes,
        int convnextBlockBytes,
        int fpnBytes,
        int layerScale2dBytes,
        int mbconvBlockBytes,
        int patchEmbed2dBytes,
        int squeezeExcite2dBytes,
        int swinBlockBytes,
        int vitBlockBytes,
        int gridPaddingModeBytes,
        int padModeBytes,
        int visionPipelineBytes,
        int visionTransformOpBytes
) {}
