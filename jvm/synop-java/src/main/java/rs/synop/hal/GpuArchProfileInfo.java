package rs.synop.hal;

/**
 * Hardware capability profile for a GPU SM architecture or CPU default ({@code SynopGpuArchProfileInfo}).
 */
public record GpuArchProfileInfo(
        int smArch,
        int maxSmemPerSmBytes,
        int tmemBytesPerSm,
        boolean supportsBf16,
        boolean supportsCpAsync,
        boolean supportsTma,
        boolean supportsCtaClusters,
        boolean supportsWgmma,
        boolean supportsTcgen05Tmem,
        boolean supportsSm120BlockScaledMma,
        boolean supportsFp8Tensorcore,
        boolean supportsNvfp4Hw,
        boolean supportsMxfpHw,
        boolean requiresArchASuffix,
        String family,
        String preferredFa) {}
