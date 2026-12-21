package rs.synop.inspect;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeInspect;

/**
 * Strongly typed enums, bitmask constants, and immutable POD data records for Layer 3b
 * Introspection & Forensics ({@code synop_c_inspect.h}).
 */
public final class InspectTypes {
    private InspectTypes() {}

    public enum GradStage {
        PRE_SYNC(NativeInspect.SYNOP_GRAD_STAGE_PRE_SYNC),
        POST_SYNC(NativeInspect.SYNOP_GRAD_STAGE_POST_SYNC);

        private final byte tag;

        GradStage(byte tag) {
            this.tag = tag;
        }

        public byte tag() {
            return tag;
        }

        public static GradStage fromTag(byte tag) {
            return switch (tag) {
                case NativeInspect.SYNOP_GRAD_STAGE_PRE_SYNC -> PRE_SYNC;
                case NativeInspect.SYNOP_GRAD_STAGE_POST_SYNC -> POST_SYNC;
                default -> throw new IllegalArgumentException("Unknown GradStage tag: " + tag);
            };
        }
    }

    public enum Severity {
        INFO(NativeInspect.SYNOP_SEVERITY_INFO),
        WARN(NativeInspect.SYNOP_SEVERITY_WARN),
        CRITICAL(NativeInspect.SYNOP_SEVERITY_CRITICAL);

        private final byte tag;

        Severity(byte tag) {
            this.tag = tag;
        }

        public byte tag() {
            return tag;
        }
    }

    public enum ProbePointKind {
        FORWARD(NativeInspect.SYNOP_PROBE_POINT_FORWARD),
        BACKWARD_PRE_SYNC(NativeInspect.SYNOP_PROBE_POINT_BACKWARD_PRE_SYNC),
        BACKWARD_POST_SYNC(NativeInspect.SYNOP_PROBE_POINT_BACKWARD_POST_SYNC),
        PARAM_SNAPSHOT(NativeInspect.SYNOP_PROBE_POINT_PARAM_SNAPSHOT),
        STEP_BOUNDARY(NativeInspect.SYNOP_PROBE_POINT_STEP_BOUNDARY);

        private final byte tag;

        ProbePointKind(byte tag) {
            this.tag = tag;
        }

        public byte tag() {
            return tag;
        }

        public static ProbePointKind fromTag(byte tag) {
            return switch (tag) {
                case NativeInspect.SYNOP_PROBE_POINT_FORWARD -> FORWARD;
                case NativeInspect.SYNOP_PROBE_POINT_BACKWARD_PRE_SYNC -> BACKWARD_PRE_SYNC;
                case NativeInspect.SYNOP_PROBE_POINT_BACKWARD_POST_SYNC -> BACKWARD_POST_SYNC;
                case NativeInspect.SYNOP_PROBE_POINT_PARAM_SNAPSHOT -> PARAM_SNAPSHOT;
                case NativeInspect.SYNOP_PROBE_POINT_STEP_BOUNDARY -> STEP_BOUNDARY;
                default -> throw new IllegalArgumentException("Unknown ProbePointKind tag: " + tag);
            };
        }
    }

    public static final class ProbeSignature {
        private ProbeSignature() {}

        public static final long EMPTY = NativeInspect.SYNOP_PROBE_SIG_EMPTY;
        public static final long FORWARD_TAP = NativeInspect.SYNOP_PROBE_SIG_FORWARD_TAP;
        public static final long GRAD_PRE_SYNC = NativeInspect.SYNOP_PROBE_SIG_GRAD_PRE_SYNC;
        public static final long GRAD_POST_SYNC = NativeInspect.SYNOP_PROBE_SIG_GRAD_POST_SYNC;
        public static final long PARAM_GEOMETRY = NativeInspect.SYNOP_PROBE_SIG_PARAM_GEOMETRY;
        public static final long QUANT_SHADOW = NativeInspect.SYNOP_PROBE_SIG_QUANT_SHADOW;
        public static final long HIGHER_ORDER = NativeInspect.SYNOP_PROBE_SIG_HIGHER_ORDER;
        public static final long HW_TELEMETRY = NativeInspect.SYNOP_PROBE_SIG_HW_TELEMETRY;
    }

    public record NonFiniteCounts(long nanCount, long infCount) {}

    public record ParamSpectralInfo(
            double sigmaMax,
            double sigmaMin,
            double conditionNumber,
            double frobeniusNorm,
            double stableRank,
            double effectiveRank,
            double orthogonalityError,
            double heavyTailAlpha,
            double mpLambdaPlus,
            int pathId,
            int rows,
            int cols,
            int mpOutlierCount) {}

    public record ParamDistributionInfo(
            long numel,
            long nonFiniteCount,
            double mean,
            double stdDev,
            double skewness,
            double excessKurtosis,
            double l1Norm,
            double l2Norm,
            double linfNorm,
            double nearZeroRatio,
            int pathId,
            int deadChannels) {}

    public record ParamDeltaInfo(
            long stepA,
            long stepB,
            double deltaFroNorm,
            double relativeUpdateRatio,
            double cosineSimilarity,
            int pathId,
            int angleCount) {}

    public record ParamDeltaResult(ParamDeltaInfo info, double[] principalAnglesRad) {}

    public record HessianSpectrumInfo(
            double sharpnessLambdaMax,
            double hutchinsonTrace,
            int negativeCurvatureCount,
            int eigenvalueCount) {}

    public record HessianSpectrumResult(HessianSpectrumInfo info, double[] topEigenvalues) {}

    public record ActivationStatsInfo(
            long count,
            long nonFiniteCount,
            double mean,
            double stdDev,
            double minVal,
            double maxVal,
            double outlierRatio,
            int pathId) {}

    public record ChannelEqualizationInfo(
            int pathId,
            int guardedZeroChannels,
            int scaleCount,
            float migrationAlpha,
            float epsGuard) {}

    public record ChannelEqualizationResult(ChannelEqualizationInfo info, float[] scales) {}

    public record GradConflictInfo(
            double cosineSimilarity, int lhsPathId, int rhsPathId, boolean isConflicting) {}

    public record GradSnrInfo(
            double meanGradL2,
            double noiseStdL2,
            double snr,
            double updateToWeightRatio,
            int pathId,
            int sampleCount) {}

    public record LayerQuantMetricsInfo(
            double sqnrDb,
            double maxAbsErr,
            double signalEnergy,
            double noiseEnergy,
            long sampleCount,
            int pathId) {}

    public record QuantPathRecInfo(double measuredSqnrDb, int pathId, String recommendedFormat) {}

    public record QuantRecommendationHeader(
            long reportEpoch, long fingerprint, double minSafeSqnrDb, int recommendationCount) {}

    public record QuantRecommendationReport(
            QuantRecommendationHeader header, QuantPathRecInfo[] recommendations) {}

    public record AttentionForensicsInfo(
            double meanEntropyNats, double sinkTokenMassPos0, int collapsedHeadCount) {}

    public record MoeRoutingForensicsInfo(
            double loadCv, double giniCoefficient, int numExperts, int deadExpertCount) {}

    public record SpikeForensicsInfo(
            double meanFiringRate, double silentNeuronRatio, double saturatedNeuronRatio) {}

    public record LogitEntropyForensicsInfo(
            double meanEntropyNats,
            double minEntropyNats,
            double maxEntropyNats,
            double normalizedEntropy,
            double perplexity,
            double meanTop1Prob,
            double meanTop1Top2Margin,
            double maxAbsLogit,
            double zLossMean,
            long nonFiniteCount,
            long overflowRiskPositions,
            long lowEntropyPositions,
            long highEntropyPositions,
            long numPositions,
            long vocabSize) {
        public boolean hasAlerts() {
            return nonFiniteCount > 0L
                    || overflowRiskPositions > 0L
                    || lowEntropyPositions > 0L
                    || highEntropyPositions > 0L;
        }
    }

    public record HwTelemetrySampleInfo(
            long timestampNs,
            long allocatedBytes,
            long peakBytes,
            long kernelLaunches,
            long elapsedUs) {}

    public record ProbeWeaveDirectiveInfo(
            long fieldMask,
            long sinkTag,
            int targetPathId,
            int directiveId,
            short sampleEveryN,
            ProbePointKind pointKind,
            byte flags) {
        void writeTo(MemorySegment seg) {
            NativeInspect.VH_DIR_FIELD_MASK.set(seg, 0L, fieldMask);
            NativeInspect.VH_DIR_SINK_TAG.set(seg, 0L, sinkTag);
            NativeInspect.VH_DIR_TARGET_PATH_ID.set(seg, 0L, targetPathId);
            NativeInspect.VH_DIR_DIRECTIVE_ID.set(seg, 0L, directiveId);
            NativeInspect.VH_DIR_SAMPLE_EVERY_N.set(seg, 0L, sampleEveryN);
            NativeInspect.VH_DIR_POINT_KIND.set(
                    seg, 0L, pointKind == null ? ProbePointKind.FORWARD.tag() : pointKind.tag());
            NativeInspect.VH_DIR_FLAGS.set(seg, 0L, flags);
        }
    }

    public record GradTapInfo(
            long fieldMask,
            long sinkTag,
            int gradPathId,
            int irAnchorNode,
            int directiveId,
            GradStage stage,
            byte captureTier,
            short tapFlags) {
        void writeTo(MemorySegment seg) {
            NativeInspect.VH_TAP_FIELD_MASK.set(seg, 0L, fieldMask);
            NativeInspect.VH_TAP_SINK_TAG.set(seg, 0L, sinkTag);
            NativeInspect.VH_TAP_GRAD_PATH_ID.set(seg, 0L, gradPathId);
            NativeInspect.VH_TAP_IR_ANCHOR_NODE.set(seg, 0L, irAnchorNode);
            NativeInspect.VH_TAP_DIRECTIVE_ID.set(seg, 0L, directiveId);
            NativeInspect.VH_TAP_STAGE.set(
                    seg, 0L, stage == null ? GradStage.PRE_SYNC.tag() : stage.tag());
            NativeInspect.VH_TAP_CAPTURE_TIER.set(seg, 0L, captureTier);
            NativeInspect.VH_TAP_FLAGS.set(seg, 0L, tapFlags);
        }

        static GradTapInfo readFrom(MemorySegment seg) {
            return new GradTapInfo(
                    (long) NativeInspect.VH_TAP_FIELD_MASK.get(seg, 0L),
                    (long) NativeInspect.VH_TAP_SINK_TAG.get(seg, 0L),
                    (int) NativeInspect.VH_TAP_GRAD_PATH_ID.get(seg, 0L),
                    (int) NativeInspect.VH_TAP_IR_ANCHOR_NODE.get(seg, 0L),
                    (int) NativeInspect.VH_TAP_DIRECTIVE_ID.get(seg, 0L),
                    GradStage.fromTag((byte) NativeInspect.VH_TAP_STAGE.get(seg, 0L)),
                    (byte) NativeInspect.VH_TAP_CAPTURE_TIER.get(seg, 0L),
                    (short) NativeInspect.VH_TAP_FLAGS.get(seg, 0L));
        }
    }

    public record ProbeStreamRecordInfo(
            long seq,
            long stepIndex,
            long sinkTag,
            long nonFiniteCount,
            double mean,
            double stdDev,
            double l2Norm,
            double minVal,
            double maxVal,
            int pathId,
            int payloadBytes,
            ProbePointKind pointKind) {
        void writeTo(MemorySegment seg) {
            NativeInspect.VH_REC_SEQ.set(seg, 0L, seq);
            NativeInspect.VH_REC_STEP_INDEX.set(seg, 0L, stepIndex);
            NativeInspect.VH_REC_SINK_TAG.set(seg, 0L, sinkTag);
            NativeInspect.VH_REC_NON_FINITE_COUNT.set(seg, 0L, nonFiniteCount);
            NativeInspect.VH_REC_MEAN.set(seg, 0L, mean);
            NativeInspect.VH_REC_STD_DEV.set(seg, 0L, stdDev);
            NativeInspect.VH_REC_L2_NORM.set(seg, 0L, l2Norm);
            NativeInspect.VH_REC_MIN_VAL.set(seg, 0L, minVal);
            NativeInspect.VH_REC_MAX_VAL.set(seg, 0L, maxVal);
            NativeInspect.VH_REC_PATH_ID.set(seg, 0L, pathId);
            NativeInspect.VH_REC_PAYLOAD_BYTES.set(seg, 0L, payloadBytes);
            NativeInspect.VH_REC_POINT_KIND.set(
                    seg, 0L, pointKind == null ? ProbePointKind.FORWARD.tag() : pointKind.tag());
        }

        static ProbeStreamRecordInfo readFrom(MemorySegment seg) {
            return new ProbeStreamRecordInfo(
                    (long) NativeInspect.VH_REC_SEQ.get(seg, 0L),
                    (long) NativeInspect.VH_REC_STEP_INDEX.get(seg, 0L),
                    (long) NativeInspect.VH_REC_SINK_TAG.get(seg, 0L),
                    (long) NativeInspect.VH_REC_NON_FINITE_COUNT.get(seg, 0L),
                    (double) NativeInspect.VH_REC_MEAN.get(seg, 0L),
                    (double) NativeInspect.VH_REC_STD_DEV.get(seg, 0L),
                    (double) NativeInspect.VH_REC_L2_NORM.get(seg, 0L),
                    (double) NativeInspect.VH_REC_MIN_VAL.get(seg, 0L),
                    (double) NativeInspect.VH_REC_MAX_VAL.get(seg, 0L),
                    (int) NativeInspect.VH_REC_PATH_ID.get(seg, 0L),
                    (int) NativeInspect.VH_REC_PAYLOAD_BYTES.get(seg, 0L),
                    ProbePointKind.fromTag((byte) NativeInspect.VH_REC_POINT_KIND.get(seg, 0L)));
        }
    }

    public record StepBoundaryMarkerInfo(
            long stepIndex, long microBatchIdx, long epoch, long flags) {
        void writeTo(MemorySegment seg) {
            NativeInspect.VH_STEP_INDEX.set(seg, 0L, stepIndex);
            NativeInspect.VH_STEP_MICRO_BATCH_IDX.set(seg, 0L, microBatchIdx);
            NativeInspect.VH_STEP_EPOCH.set(seg, 0L, epoch);
            NativeInspect.VH_STEP_FLAGS.set(seg, 0L, flags);
        }

        static StepBoundaryMarkerInfo readFrom(MemorySegment seg) {
            return new StepBoundaryMarkerInfo(
                    (long) NativeInspect.VH_STEP_INDEX.get(seg, 0L),
                    (long) NativeInspect.VH_STEP_MICRO_BATCH_IDX.get(seg, 0L),
                    (long) NativeInspect.VH_STEP_EPOCH.get(seg, 0L),
                    (long) NativeInspect.VH_STEP_FLAGS.get(seg, 0L));
        }
    }

    public record PluginSummaryInfo(String name, String description) {}

    public record InspectRuntimeCatalog(
            int exportedSymbolCount,
            int gradTapBytes,
            int probeWeaveDirectiveBytes,
            int stepBoundaryMarkerBytes,
            int hwTelemetrySampleBytes,
            int paramGeometryConfigBytes) {}
}
