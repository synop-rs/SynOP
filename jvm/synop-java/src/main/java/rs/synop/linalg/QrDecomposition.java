package rs.synop.linalg;

import rs.synop.core.Tensor;

/**
 * QR factorization {@code A = Q R}.
 */
public record QrDecomposition(Tensor q, Tensor r) implements AutoCloseable {
    @Override
    public void close() {
        if (q != null) {
            q.close();
        }
        if (r != null) {
            r.close();
        }
    }
}
