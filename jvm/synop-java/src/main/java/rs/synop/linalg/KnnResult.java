package rs.synop.linalg;

import java.util.Arrays;

/**
 * Row-major {@code [Q * k]} neighbor indices and squared Euclidean distances from {@code knnSearch}.
 */
public record KnnResult(int[] indices, float[] distsSq) {

    public KnnResult {
        indices = indices == null ? new int[0] : Arrays.copyOf(indices, indices.length);
        distsSq = distsSq == null ? new float[0] : Arrays.copyOf(distsSq, distsSq.length);
    }

    @Override
    public int[] indices() {
        return Arrays.copyOf(indices, indices.length);
    }

    @Override
    public float[] distsSq() {
        return Arrays.copyOf(distsSq, distsSq.length);
    }
}
