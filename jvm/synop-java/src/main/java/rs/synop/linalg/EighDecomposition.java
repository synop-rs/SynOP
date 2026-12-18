package rs.synop.linalg;

import rs.synop.core.Tensor;

/**
 * Symmetric eigendecomposition {@code A = V diag(w) V^T}.
 */
public record EighDecomposition(Tensor eigenvalues, Tensor eigenvectors) implements AutoCloseable {
    @Override
    public void close() {
        if (eigenvalues != null) {
            eigenvalues.close();
        }
        if (eigenvectors != null) {
            eigenvectors.close();
        }
    }
}
