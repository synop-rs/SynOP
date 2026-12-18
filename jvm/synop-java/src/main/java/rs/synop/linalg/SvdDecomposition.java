package rs.synop.linalg;

import rs.synop.core.Tensor;

/**
 * Singular value decomposition {@code A = U diag(S) V^T}.
 */
public record SvdDecomposition(Tensor u, Tensor s, Tensor vt) implements AutoCloseable {
    @Override
    public void close() {
        if (u != null) {
            u.close();
        }
        if (s != null) {
            s.close();
        }
        if (vt != null) {
            vt.close();
        }
    }
}
