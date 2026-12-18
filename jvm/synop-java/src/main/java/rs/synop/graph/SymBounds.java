package rs.synop.graph;

/** Closed integer interval {@code [minVal, maxVal]} matching {@code SynopSymBounds}. */
public record SymBounds(long minVal, long maxVal) {}
