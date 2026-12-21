package rs.synop.inspect;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.core.Tensor;
import rs.synop.inspect.InspectTypes.AttentionForensicsInfo;
import rs.synop.inspect.InspectTypes.GradTapInfo;
import rs.synop.inspect.InspectTypes.HessianSpectrumInfo;
import rs.synop.inspect.InspectTypes.HessianSpectrumResult;
import rs.synop.inspect.InspectTypes.InspectRuntimeCatalog;
import rs.synop.inspect.InspectTypes.MoeRoutingForensicsInfo;
import rs.synop.inspect.InspectTypes.NonFiniteCounts;
import rs.synop.inspect.InspectTypes.ParamDeltaInfo;
import rs.synop.inspect.InspectTypes.ParamDeltaResult;
import rs.synop.inspect.InspectTypes.ParamDistributionInfo;
import rs.synop.inspect.InspectTypes.ParamSpectralInfo;
import rs.synop.inspect.InspectTypes.LogitEntropyForensicsInfo;
import rs.synop.inspect.InspectTypes.SpikeForensicsInfo;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeInspect;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Top-level Layer 3b Introspection & Forensics static facade.
 */
public final class Inspect {
    private Inspect() {}

    public static SynopResult<NonFiniteCounts> scanNonFinite(Tensor tensor) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeInspect.NON_FINITE_COUNTS_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_SCAN_NON_FINITE.invokeExact(
                    TensorBridge.unwrap(tensor), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NonFiniteCounts(
                    (long) NativeInspect.VH_NF_NAN_COUNT.get(out, 0L),
                    (long) NativeInspect.VH_NF_INF_COUNT.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ParamSpectralInfo> analyzeParamSpectral(
            Tensor weight, int pathId, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeInspect.PARAM_SPECTRAL_INFO_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_ANALYZE_PARAM_SPECTRAL.invokeExact(
                    TensorBridge.unwrap(weight), pathId, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ParamSpectralInfo(
                    (double) NativeInspect.VH_SPEC_SIGMA_MAX.get(out, 0L),
                    (double) NativeInspect.VH_SPEC_SIGMA_MIN.get(out, 0L),
                    (double) NativeInspect.VH_SPEC_CONDITION_NUMBER.get(out, 0L),
                    (double) NativeInspect.VH_SPEC_FROBENIUS_NORM.get(out, 0L),
                    (double) NativeInspect.VH_SPEC_STABLE_RANK.get(out, 0L),
                    (double) NativeInspect.VH_SPEC_EFFECTIVE_RANK.get(out, 0L),
                    (double) NativeInspect.VH_SPEC_ORTHOGONALITY_ERROR.get(out, 0L),
                    (double) NativeInspect.VH_SPEC_HEAVY_TAIL_ALPHA.get(out, 0L),
                    (double) NativeInspect.VH_SPEC_MP_LAMBDA_PLUS.get(out, 0L),
                    (int) NativeInspect.VH_SPEC_PATH_ID.get(out, 0L),
                    (int) NativeInspect.VH_SPEC_ROWS.get(out, 0L),
                    (int) NativeInspect.VH_SPEC_COLS.get(out, 0L),
                    (int) NativeInspect.VH_SPEC_MP_OUTLIER_COUNT.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ParamDistributionInfo> analyzeParamDistribution(
            Tensor weight, int pathId, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeInspect.PARAM_DISTRIBUTION_INFO_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_ANALYZE_PARAM_DISTRIBUTION.invokeExact(
                    TensorBridge.unwrap(weight), pathId, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ParamDistributionInfo(
                    (long) NativeInspect.VH_DIST_NUMEL.get(out, 0L),
                    (long) NativeInspect.VH_DIST_NON_FINITE_COUNT.get(out, 0L),
                    (double) NativeInspect.VH_DIST_MEAN.get(out, 0L),
                    (double) NativeInspect.VH_DIST_STD_DEV.get(out, 0L),
                    (double) NativeInspect.VH_DIST_SKEWNESS.get(out, 0L),
                    (double) NativeInspect.VH_DIST_EXCESS_KURTOSIS.get(out, 0L),
                    (double) NativeInspect.VH_DIST_L1_NORM.get(out, 0L),
                    (double) NativeInspect.VH_DIST_L2_NORM.get(out, 0L),
                    (double) NativeInspect.VH_DIST_LINF_NORM.get(out, 0L),
                    (double) NativeInspect.VH_DIST_NEAR_ZERO_RATIO.get(out, 0L),
                    (int) NativeInspect.VH_DIST_PATH_ID.get(out, 0L),
                    (int) NativeInspect.VH_DIST_DEAD_CHANNELS.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ParamDeltaResult> analyzeParamDelta(
            Tensor weightA, Tensor weightB, int pathId, long stepA, long stepB, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment infoSeg = arena.allocate(NativeInspect.PARAM_DELTA_INFO_LAYOUT);
            MemorySegment ptrA = TensorBridge.unwrap(weightA);
            MemorySegment ptrB = TensorBridge.unwrap(weightB);
            int status = (int) NativeInspect.SYNOP_INSPECT_ANALYZE_PARAM_DELTA.invokeExact(
                    ptrA, ptrB, pathId, stepA, stepB, seed, infoSeg, MemorySegment.NULL, 0L);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int angleCount = (int) NativeInspect.VH_DELTA_ANGLE_COUNT.get(infoSeg, 0L);
            double[] angles;
            if (angleCount == 0) {
                angles = new double[0];
            } else {
                MemorySegment anglesSeg = arena.allocate(ValueLayout.JAVA_DOUBLE, angleCount);
                status = (int) NativeInspect.SYNOP_INSPECT_ANALYZE_PARAM_DELTA.invokeExact(
                        ptrA, ptrB, pathId, stepA, stepB, seed, infoSeg, anglesSeg, (long) angleCount);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                angles = anglesSeg.toArray(ValueLayout.JAVA_DOUBLE);
            }
            ParamDeltaInfo info = new ParamDeltaInfo(
                    (long) NativeInspect.VH_DELTA_STEP_A.get(infoSeg, 0L),
                    (long) NativeInspect.VH_DELTA_STEP_B.get(infoSeg, 0L),
                    (double) NativeInspect.VH_DELTA_FRO_NORM.get(infoSeg, 0L),
                    (double) NativeInspect.VH_DELTA_REL_UPDATE_RATIO.get(infoSeg, 0L),
                    (double) NativeInspect.VH_DELTA_COSINE_SIM.get(infoSeg, 0L),
                    (int) NativeInspect.VH_DELTA_PATH_ID.get(infoSeg, 0L),
                    (int) NativeInspect.VH_DELTA_ANGLE_COUNT.get(infoSeg, 0L));
            return SynopResult.ok(new ParamDeltaResult(info, angles));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<HessianSpectrumResult> analyzeHessianMatrix(
            Tensor hessianMatrix, long topK, long traceSamples, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment infoSeg = arena.allocate(NativeInspect.HESSIAN_SPECTRUM_INFO_LAYOUT);
            MemorySegment hPtr = TensorBridge.unwrap(hessianMatrix);
            int status = (int) NativeInspect.SYNOP_INSPECT_ANALYZE_HESSIAN_MATRIX.invokeExact(
                    hPtr, topK, traceSamples, seed, infoSeg, MemorySegment.NULL, 0L);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int eigCount = (int) NativeInspect.VH_HESS_EIGENVALUE_COUNT.get(infoSeg, 0L);
            double[] eigs;
            if (eigCount == 0) {
                eigs = new double[0];
            } else {
                MemorySegment eigsSeg = arena.allocate(ValueLayout.JAVA_DOUBLE, eigCount);
                status = (int) NativeInspect.SYNOP_INSPECT_ANALYZE_HESSIAN_MATRIX.invokeExact(
                        hPtr, topK, traceSamples, seed, infoSeg, eigsSeg, (long) eigCount);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                eigs = eigsSeg.toArray(ValueLayout.JAVA_DOUBLE);
            }
            HessianSpectrumInfo info = new HessianSpectrumInfo(
                    (double) NativeInspect.VH_HESS_LAMBDA_MAX.get(infoSeg, 0L),
                    (double) NativeInspect.VH_HESS_TRACE.get(infoSeg, 0L),
                    (int) NativeInspect.VH_HESS_NEG_CURVATURE_COUNT.get(infoSeg, 0L),
                    (int) NativeInspect.VH_HESS_EIGENVALUE_COUNT.get(infoSeg, 0L));
            return SynopResult.ok(new HessianSpectrumResult(info, eigs));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> linearCka(Tensor x, Tensor y, double epsGuard) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeInspect.SYNOP_INSPECT_LINEAR_CKA.invokeExact(
                    TensorBridge.unwrap(x), TensorBridge.unwrap(y), epsGuard, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> orthogonalProcrustes(Tensor x, Tensor y, double epsGuard) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeInspect.SYNOP_INSPECT_ORTHOGONAL_PROCRUSTES.invokeExact(
                    TensorBridge.unwrap(x), TensorBridge.unwrap(y), epsGuard, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<GradTapInfo> validateGradTap(GradTapInfo input) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment inSeg;
            if (input == null) {
                inSeg = MemorySegment.NULL;
            } else {
                inSeg = arena.allocate(NativeInspect.GRAD_TAP_INFO_LAYOUT);
                input.writeTo(inSeg);
            }
            MemorySegment outSeg = arena.allocate(NativeInspect.GRAD_TAP_INFO_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_GRAD_TAP_VALIDATE.invokeExact(inSeg, outSeg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(GradTapInfo.readFrom(outSeg));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<AttentionForensicsInfo> analyzeAttentionWeights(Tensor attnProbs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeInspect.ATTENTION_FORENSICS_INFO_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_ANALYZE_ATTENTION_WEIGHTS.invokeExact(
                    TensorBridge.unwrap(attnProbs), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new AttentionForensicsInfo(
                    (double) NativeInspect.VH_ATTN_MEAN_ENTROPY.get(out, 0L),
                    (double) NativeInspect.VH_ATTN_SINK_MASS.get(out, 0L),
                    (int) NativeInspect.VH_ATTN_COLLAPSED_HEADS.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<MoeRoutingForensicsInfo> analyzeMoeRouting(long[] expertTokenCounts) {
        try (Arena arena = Arena.ofConfined()) {
            long count = expertTokenCounts == null ? 0L : expertTokenCounts.length;
            MemorySegment countsSeg = count == 0L
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, expertTokenCounts);
            MemorySegment out = arena.allocate(NativeInspect.MOE_ROUTING_FORENSICS_INFO_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_ANALYZE_MOE_ROUTING.invokeExact(
                    countsSeg, count, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MoeRoutingForensicsInfo(
                    (double) NativeInspect.VH_MOE_LOAD_CV.get(out, 0L),
                    (double) NativeInspect.VH_MOE_GINI.get(out, 0L),
                    (int) NativeInspect.VH_MOE_NUM_EXPERTS.get(out, 0L),
                    (int) NativeInspect.VH_MOE_DEAD_EXPERTS.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SpikeForensicsInfo> analyzeSpikeRates(Tensor spikes) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeInspect.SPIKE_FORENSICS_INFO_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_ANALYZE_SPIKE_RATES.invokeExact(
                    TensorBridge.unwrap(spikes), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SpikeForensicsInfo(
                    (double) NativeInspect.VH_SPIKE_FIRING_RATE.get(out, 0L),
                    (double) NativeInspect.VH_SPIKE_SILENT_RATIO.get(out, 0L),
                    (double) NativeInspect.VH_SPIKE_SATURATED_RATIO.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LogitEntropyForensicsInfo> analyzeLogitEntropy(Tensor logits) {
        return analyzeLogitEntropy(logits, 80.0, 0.02, 0.98);
    }

    public static SynopResult<LogitEntropyForensicsInfo> analyzeLogitEntropy(
            Tensor logits,
            double overflowLogitThreshold,
            double lowEntropyRatioThreshold,
            double highEntropyRatioThreshold) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeInspect.LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_ANALYZE_LOGIT_ENTROPY.invokeExact(
                    TensorBridge.unwrap(logits),
                    overflowLogitThreshold,
                    lowEntropyRatioThreshold,
                    highEntropyRatioThreshold,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LogitEntropyForensicsInfo(
                    (double) NativeInspect.VH_LOGIT_MEAN_ENT.get(out, 0L),
                    (double) NativeInspect.VH_LOGIT_MIN_ENT.get(out, 0L),
                    (double) NativeInspect.VH_LOGIT_MAX_ENT.get(out, 0L),
                    (double) NativeInspect.VH_LOGIT_NORM_ENT.get(out, 0L),
                    (double) NativeInspect.VH_LOGIT_PPL.get(out, 0L),
                    (double) NativeInspect.VH_LOGIT_TOP1_PROB.get(out, 0L),
                    (double) NativeInspect.VH_LOGIT_MARGIN.get(out, 0L),
                    (double) NativeInspect.VH_LOGIT_MAX_ABS.get(out, 0L),
                    (double) NativeInspect.VH_LOGIT_Z_LOSS.get(out, 0L),
                    (long) NativeInspect.VH_LOGIT_NON_FINITE.get(out, 0L),
                    (long) NativeInspect.VH_LOGIT_OVERFLOW_POS.get(out, 0L),
                    (long) NativeInspect.VH_LOGIT_LOW_ENT_POS.get(out, 0L),
                    (long) NativeInspect.VH_LOGIT_HIGH_ENT_POS.get(out, 0L),
                    (long) NativeInspect.VH_LOGIT_NUM_POS.get(out, 0L),
                    (long) NativeInspect.VH_LOGIT_VOCAB_SIZE.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<InspectRuntimeCatalog> runtimeCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeInspect.INSPECT_RUNTIME_CATALOG_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_RUNTIME_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new InspectRuntimeCatalog(
                    (int) NativeInspect.VH_CAT_EXPORTED_SYMBOL_COUNT.get(out, 0L),
                    (int) NativeInspect.VH_CAT_GRAD_TAP_BYTES.get(out, 0L),
                    (int) NativeInspect.VH_CAT_PROBE_WEAVE_DIRECTIVE_BYTES.get(out, 0L),
                    (int) NativeInspect.VH_CAT_STEP_BOUNDARY_MARKER_BYTES.get(out, 0L),
                    (int) NativeInspect.VH_CAT_HW_TELEMETRY_SAMPLE_BYTES.get(out, 0L),
                    (int) NativeInspect.VH_CAT_PARAM_GEOMETRY_CONFIG_BYTES.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
