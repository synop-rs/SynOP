package rs.synop.linalg;

import rs.synop.core.Tensor;

/**
 * Iterative Krylov solver output tensor and convergence statistics.
 */
public record KrylovSolution(Tensor solution, KrylovStats stats) implements AutoCloseable {
    @Override
    public void close() {
        if (solution != null) {
            solution.close();
        }
    }
}
