package rs.synop.audio;

import rs.synop.core.Tensor;

/**
 * Output of {@link Audio#rnntLossFwdBwd}.
 */
public record RnntLossOutput(float loss, Tensor grad) implements AutoCloseable {
    @Override
    public void close() {
        if (grad != null) {
            grad.close();
        }
    }
}
