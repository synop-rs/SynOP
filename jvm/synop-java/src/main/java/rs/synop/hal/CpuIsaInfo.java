package rs.synop.hal;

/**
 * Runtime CPU SIMD ISA capability probe ({@code SynopCpuIsaInfo}).
 */
public record CpuIsaInfo(
        int vectorWidthBytes,
        boolean forcedByEnv,
        boolean hasFma,
        boolean hasF16c,
        String detectedIsa,
        String activeIsa) {}
