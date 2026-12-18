package rs.synop.audio;

import rs.synop.core.Tensor;

/**
 * Output of {@link ResidualVectorQuantizer#quantize(Tensor, boolean)}.
 */
public record RvqQuantizeOutput(
        Tensor quantized,
        int[] codesFlat,
        int numQuantizers,
        int numTokens,
        float commitmentLoss
) implements AutoCloseable {
    @Override
    public void close() {
        if (quantized != null) {
            quantized.close();
        }
    }
}
