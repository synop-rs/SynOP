package rs.synop.audio;

import rs.synop.core.Tensor;

/**
 * Output of {@link FiniteScalarQuantizer#quantize(Tensor)}.
 */
public record FsqQuantizeOutput(Tensor quantized, int[] codes) implements AutoCloseable {
    @Override
    public void close() {
        if (quantized != null) {
            quantized.close();
        }
    }
}
