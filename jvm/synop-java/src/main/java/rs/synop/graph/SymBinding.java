package rs.synop.graph;

/** Symbolic variable assignment matching {@code SynopSymBinding} ({@code var_id -> value}). */
public record SymBinding(int varId, long value) {}
