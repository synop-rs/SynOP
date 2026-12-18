package rs.synop.audio;

/**
 * Snapshot of C99 {@code SynopAudioCatalog} (72 bytes).
 */
public record AudioCatalog(
        int pubUseSymbolCount,
        int dspFnCount,
        int frontendCount,
        int modelCount,
        int cmvnTransformBytes,
        int griffinLimVocoderBytes,
        int logMelFrontendBytes,
        int mfccFrontendBytes,
        int muLawCodecBytes,
        int pitchShiftTransformBytes,
        int sincResamplerBytes,
        int specAugmentTransformBytes,
        int spectrogramControllerBytes,
        int timeStretchTransformBytes,
        int conformerBlockBytes,
        int fsqQuantizerBytes,
        int rvqBytes,
        int rnntModelBytes
) {}
