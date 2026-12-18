package rs.synop.linalg;

import java.util.Arrays;
import rs.synop.core.Tensor;

/**
 * Partial-pivoting LU factorization {@code P A = L U}.
 */
public record LuDecomposition(Tensor l, Tensor u, int[] pivotIndices, double sign)
        implements AutoCloseable {

    public LuDecomposition {
        pivotIndices = pivotIndices == null
                ? new int[0]
                : Arrays.copyOf(pivotIndices, pivotIndices.length);
    }

    @Override
    public int[] pivotIndices() {
        return Arrays.copyOf(pivotIndices, pivotIndices.length);
    }

    @Override
    public void close() {
        if (l != null) {
            l.close();
        }
        if (u != null) {
            u.close();
        }
    }
}
