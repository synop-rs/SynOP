package rs.synop.graph;

/** Snapshot of {@code SynopPassReport} returned by {@link IrGraph#optimize()}. */
public record PassReport(
        int origLiveOps,
        int dceRemoved,
        int cseDeduped,
        int fusedAddRmsnorm,
        int fusedBiasAct,
        int optLiveOps) {}
