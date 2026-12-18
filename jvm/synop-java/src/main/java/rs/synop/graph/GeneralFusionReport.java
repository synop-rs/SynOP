package rs.synop.graph;

/** Snapshot of {@code SynopGeneralFusionReport} returned by {@link IrGraph#generalFusionPass()}. */
public record GeneralFusionReport(
        int regionsCreated,
        int nodesAbsorbed,
        int elementwiseRegions,
        int rmsnormFusedRegions,
        int fmaRewrites) {}
