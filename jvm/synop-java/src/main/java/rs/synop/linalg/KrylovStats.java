package rs.synop.linalg;

/**
 * Convergence summary for Krylov iterative solvers ({@code SynopKrylovStats}).
 */
public record KrylovStats(double relResidual, int iterations) {}
