package rs.synop.linalg;

import rs.synop.core.Tensor;

/**
 * Symmetric positive-definite matrix square root {@code A^{1/2}} and inverse square root {@code A^{-1/2}}.
 */
public record MatrixSqrtResult(Tensor sqrt, Tensor invSqrt) implements AutoCloseable {
    @Override
    public void close() {
        if (sqrt != null) {
            sqrt.close();
        }
        if (invSqrt != null) {
            invSqrt.close();
        }
    }
}
