package rs.synop.graph;

/** Pair of fusion counts returned by {@link IrGraph#fusionPass()}. */
public record FusionPassResult(int fusedAddRmsnorm, int fusedBiasAct) {}
