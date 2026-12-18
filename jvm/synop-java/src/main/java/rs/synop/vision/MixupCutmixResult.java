package rs.synop.vision;

import rs.synop.core.Tensor;

/**
 * Output of {@link Vision#mixupCutmixBatch(Tensor, int[], int, boolean, long)}.
 */
public record MixupCutmixResult(Tensor images, Tensor labels, float lam) implements AutoCloseable {
    @Override
    public void close() {
        if (images != null) {
            images.close();
        }
        if (labels != null) {
            labels.close();
        }
    }
}
