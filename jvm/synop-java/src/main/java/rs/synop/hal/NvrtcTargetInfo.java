package rs.synop.hal;

/**
 * NVRTC target resolution with CUDA toolkit clamping ({@code SynopNvrtcTargetInfo}).
 */
public record NvrtcTargetInfo(
        int requestedSm,
        int resolvedSm,
        boolean clampedByToolkit,
        String archFlag,
        String effectiveFa) {}
