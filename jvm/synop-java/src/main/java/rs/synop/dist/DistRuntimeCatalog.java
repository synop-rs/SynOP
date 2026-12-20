package rs.synop.dist;

/**
 * Snapshot of {@code SynopDistRuntimeCatalog} (Layer 1.5 {@code synop-dist} capabilities).
 */
public record DistRuntimeCatalog(
        int pubUseSymbolCount,
        int ncclSplitNocolor,
        int ncclUniqueIdBytes,
        int ncclVtableBytes,
        int reduceOpCount,
        int parallelismModeCount,
        boolean ncclAvailable) {}
