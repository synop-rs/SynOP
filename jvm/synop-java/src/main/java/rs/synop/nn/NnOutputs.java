package rs.synop.nn;

import rs.synop.core.Tensor;

/**
 * Multi-output DTO records returned by {@code rs.synop.nn} modules.
 * Records owning {@link Tensor} instances implement {@link AutoCloseable}.
 */
public final class NnOutputs {
    private NnOutputs() {}

    public record LinearDims(long inFeatures, long outFeatures) {}

    public record RunningNormTensors(Tensor mean, Tensor var) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(mean, var);
        }
    }

    public record RaonDetailedProjection(float[] matrix, RaonProjectionMetrics metrics) {}

    public record AttnResidualOutput(Tensor y, float[] weights) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(y);
        }
    }

    public record LinearAttnOutput(Tensor y, Tensor state) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(y, state);
        }
    }

    public record LoopedBlockOutput(Tensor y, long loopsExecuted) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(y);
        }
    }

    public record MoeForwardOutput(Tensor y, MoeTelemetry telemetry, int[] expertLoads)
            implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(y);
        }
    }

    public record MoeRouteOutput(MoeTelemetry telemetry, int[] expertLoads) {}

    public record MoeLayerOutput(Tensor y, Tensor probs) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(y, probs);
        }
    }

    public record KvCacheInfo(long seqLen, long maxSeqLen, long numLayers) {}

    public record NgramHasherInfo(long totalHeads, long totalEntries) {}

    public record HNetForwardOutput(Tensor y, float[] boundaryProbs) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(y);
        }
    }

    public record ChunkRouteOutput(float[] probs, byte[] boundaries) {}

    public record TttLinearOutput(Tensor y, Tensor w, Tensor b) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(y, w, b);
        }
    }

    public record VoxelRulebookStats(long nActive, long totalRules) {}

    public record LstmUnrollOutput(Tensor hn, Tensor cn) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(hn, cn);
        }
    }

    public record DiscreteCorruptOutput(int[] corrupted, byte[] maskFlags) {}

    public record DrafterProposal(
            int[] tokensFlat,
            float[] confFlat,
            long totalTokens,
            long forwardPasses
    ) {}

    public record MtpTrainingLoss(double totalLoss, float[] depthLosses) {}

    public record GraphBatchCounts(long numNodes, long numEdges) {}

    public record LifStepOutput(Tensor spikes, Tensor vNext) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(spikes, vNext);
        }
    }

    public record PlifStepOutput(Tensor spikes, Tensor vNext, Tensor vPre) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(spikes, vNext, vPre);
        }
    }

    public record AlifStepOutput(Tensor spikes, Tensor vNext, Tensor aNext, Tensor thresh)
            implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(spikes, vNext, aNext, thresh);
        }
    }

    public record AelifStepOutput(Tensor spikes, Tensor vNext, Tensor wNext, Tensor vPre)
            implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(spikes, vNext, wNext, vPre);
        }
    }

    public record IzhikevichState(float[] v, float[] u) {}

    public record BitPackedOutput(Tensor y, BitPackedStats stats) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(y);
        }
    }

    public record ActionDynamicsOutput(Tensor nextZ, Tensor reward) implements AutoCloseable {
        @Override
        public void close() {
            NnTensorBridge.closeQuietly(nextZ, reward);
        }
    }

    public record DatasetSample(float[] features, float[] targets) {}

    public record DataLoaderBatch(long batchSize, float[] features, float[] targets) {}
}
