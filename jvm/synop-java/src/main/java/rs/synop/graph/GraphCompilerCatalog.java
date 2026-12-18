package rs.synop.graph;

/** Snapshot of {@code SynopGraphCompilerCatalog} (Layer 1/2 {@code synop-graph} capabilities). */
public record GraphCompilerCatalog(
        int pubUseSymbolCount,
        int cachedCpuJitKernels,
        int codegenTargetCount,
        int attentionMaskCount,
        int jitTierCount,
        boolean hostSupportsNativeJit,
        boolean cudaSupportsGraphCapture,
        String cpuBackendName,
        String cudaBackendName) {}
