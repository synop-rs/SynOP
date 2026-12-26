package rs.synop.compute;

import rs.synop.core.Tensor;

/**
 * RAII multi-output result records returned by {@link Compute} kernels.
 */
public final class ComputeOutputs {
    private ComputeOutputs() {}

    public record FlashAttnOutput(Tensor output, Tensor lse, FlashAttnReceipt receipt)
            implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(output, lse);
        }
    }

    public record RmsNormOutput(Tensor y, Tensor rstd) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(y, rstd);
        }
    }

    public record LayerNormOutput(Tensor y, Tensor mean, Tensor rstd) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(y, mean, rstd);
        }
    }

    public record BatchNorm2dOutput(
            Tensor y,
            Tensor savedMean,
            Tensor savedRstd,
            Tensor newRunningMean,
            Tensor newRunningVar
    ) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(y, savedMean, savedRstd, newRunningMean, newRunningVar);
        }
    }

    public record ValueIndexPair(Tensor values, Tensor indices) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(values, indices);
        }
    }

    public record SdpaOutput(Tensor output, Tensor lse) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(output, lse);
        }
    }

    public record SsmScanOutput(Tensor y, Tensor hiddenStates) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(y, hiddenStates);
        }
    }

    public record LifStepOutput(Tensor spikes, Tensor vNext, Tensor vPre) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(spikes, vNext, vPre);
        }
    }

    public record AelifStepOutput(Tensor spikes, Tensor vNext, Tensor wNext, Tensor vPre)
            implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(spikes, vNext, wNext, vPre);
        }
    }

    public record TttLinearStepOutput(Tensor y, Tensor wNext, Tensor bNext)
            implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(y, wNext, bNext);
        }
    }

    public record LossGrad(float loss, Tensor grad) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(grad);
        }
    }

    public record LossTwoGrads(float loss, Tensor dx1, Tensor dx2) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(dx1, dx2);
        }
    }

    public record TripletLossGrads(
            float loss,
            Tensor dAnchor,
            Tensor dPositive,
            Tensor dNegative
    ) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(dAnchor, dPositive, dNegative);
        }
    }

    public record LinearAttnOutput(Tensor y, Tensor finalState) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(y, finalState);
        }
    }

    public record GumbelSample(int token, float prob) {}

    public record NormBwdOutput(Tensor dx, Tensor dGamma, Tensor dBeta) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(dx, dGamma, dBeta);
        }
    }

    public record RmsNormBwdOutput(Tensor dx, Tensor dWeight) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(dx, dWeight);
        }
    }

    public record SdpaBwdOutput(Tensor dq, Tensor dk, Tensor dv) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(dq, dk, dv);
        }
    }

    public record BinaryBwdOutput(Tensor da, Tensor db) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(da, db);
        }
    }

    public record ConvBwdOutput(Tensor dx, Tensor dw, Tensor db) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(dx, dw, db);
        }
    }

    public record GatedBwdOutput(Tensor dGate, Tensor dUp) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(dGate, dUp);
        }
    }

    public record SsmScanBwdOutput(Tensor dx, Tensor da, Tensor db, Tensor dc)
            implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(dx, da, db, dc);
        }
    }

    public record Fp8QuantizedWeight(Tensor weightFp8, Tensor scale) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(weightFp8, scale);
        }
    }

    public record FusedResidualRmsNormOutput(Tensor residual, Tensor normed)
            implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(residual, normed);
        }
    }

    public record GroupInt4PackedWeight(Tensor qweight, Tensor scales, Tensor qzeros)
            implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(qweight, scales, qzeros);
        }
    }

    public record SparseAttnOutput(Tensor output, float density) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(output);
        }
    }

    public record TdtDecodeOutput(int[] tokens, long[] timestamps, long framesSkipped) {}

    public record FastDctEncodeOutput(Tensor tokensI32, Tensor coeffsF32) implements AutoCloseable {
        @Override
        public void close() {
            TensorBridge.closeQuietly(tokensI32, coeffsF32);
        }
    }
}
