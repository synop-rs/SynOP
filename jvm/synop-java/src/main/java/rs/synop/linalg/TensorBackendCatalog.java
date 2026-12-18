package rs.synop.linalg;

/**
 * Full Layer 2 tensor/linalg/sparse backend catalog and 45-symbol witness ({@code SynopTensorBackendCatalog}).
 */
public record TensorBackendCatalog(
        long cusolverHandleCreates,
        long cusolverSvdCalls,
        long gpuKrylovKernelLaunches,
        int cusolverVtableBytes,
        int csrDeviceBuffersBytes,
        int inlineShapeStridesBytes,
        int tensorMetaBytes,
        int pubUseSymbolCount,
        boolean linalgBackendsRegistered,
        boolean sparseSpatialBackendsRegistered) {}
