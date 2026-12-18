package rs.synop.compute;

/**
 * Layer 1 Compute type/kernel metadata and 331/331 {@code pub use} parity witness
 * (mirrors {@code SynopComputeKernelCatalog}, 48 bytes).
 */
public record ComputeKernelCatalog(
        int pubUseSymbolCount,
        int flashAttnCudaSrcBytes,
        int audioVision3dCudaSrcBytes,
        int denseTensorBytes,
        int quantizedQ4_0Bytes,
        int generatorBytes,
        int generatorStateBytes,
        int broadcastPlanBytes,
        int numericStatusBytes,
        int typedTensorFiniteBytes,
        int typedTensorMaskSafeBytes,
        int cachingAllocatorBytes
) {}
