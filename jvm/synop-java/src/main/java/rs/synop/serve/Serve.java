package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.CalibrationMetrics;
import rs.synop.serve.ServeOutputs.CoalescedPageRun;
import rs.synop.serve.ServeOutputs.DecisionScoreResult;
import rs.synop.serve.ServeOutputs.DecisionSummary;
import rs.synop.serve.ServeOutputs.EscalationResult;

/**
 * Idiomatic Java 23 facade for SynOP Layer 5 Pure Inference Serving Engine
 * ({@code synop_c_serve.h}, 149 C99 symbols, 23 POD structs).
 */
public final class Serve {
    private Serve() {}

    public static long monotonicNowNs() {
        try {
            return (long) NativeServe.SYNOP_SERVE_MONOTONIC_NOW_NS.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SamplingParams> samplingParamsGreedy(int maxNewTokens) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeServe.SAMPLING_PARAMS_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_SAMPLING_PARAMS_GREEDY.invokeExact(
                    maxNewTokens, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(SamplingParams.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SamplingParams> samplingParamsStochastic(
            long seed,
            float temperature,
            int topK,
            float topP,
            int maxNewTokens,
            float minP,
            float repetitionPenalty) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeServe.SAMPLING_PARAMS_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_SAMPLING_PARAMS_STOCHASTIC.invokeExact(
                    seed, temperature, topK, topP, maxNewTokens, minP, repetitionPenalty, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(SamplingParams.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Boolean> samplingParamsValidate(SamplingParams params) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pSeg = params == null ? MemorySegment.NULL : params.toNative(arena);
            MemorySegment outGreedy = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeServe.SYNOP_SERVE_SAMPLING_PARAMS_VALIDATE.invokeExact(
                    pSeg, outGreedy);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outGreedy.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> applyNoRepeatNgram(
            float[] logits, int[] historyTokens, int ngramSize) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment logitsSeg = logits == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, logits);
            long vocabSize = logits == null ? 0L : logits.length;
            MemorySegment histSeg = (historyTokens == null || historyTokens.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, historyTokens);
            long histLen = historyTokens == null ? 0L : historyTokens.length;
            int status = (int) NativeServe.SYNOP_SERVE_APPLY_NO_REPEAT_NGRAM.invokeExact(
                    logitsSeg, vocabSize, histSeg, histLen, ngramSize);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            if (logits == null) {
                return SynopResult.ok(new float[0]);
            }
            float[] out = logitsSeg.toArray(ValueLayout.JAVA_FLOAT);
            System.arraycopy(out, 0, logits, 0, logits.length);
            return SynopResult.ok(out);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<TokenBudgetPlanner> tokenBudgetPlannerDefault() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeServe.TOKEN_BUDGET_PLANNER_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_TOKEN_BUDGET_PLANNER_DEFAULT.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TokenBudgetPlanner.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<DisaggConfig> disaggConfigDefault(
            int roleTag, int localPeerId, boolean enableLayerwisePipeline) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeServe.DISAGG_CONFIG_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_DISAGG_CONFIG_DEFAULT.invokeExact(
                    roleTag, localPeerId, enableLayerwisePipeline, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(DisaggConfig.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<List<CoalescedPageRun>> disaggCoalescePageRuns(
            int[] srcPages, int[] dstPages, long pageBytes) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = (srcPages == null || srcPages.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, srcPages);
            MemorySegment dstSeg = (dstPages == null || dstPages.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, dstPages);
            long count = srcPages == null ? 0L : srcPages.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_DISAGG_COALESCE_PAGE_RUNS.invokeExact(
                    srcSeg, dstSeg, count, pageBytes, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long n = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (n == 0L) {
                return SynopResult.ok(List.of());
            }
            MemorySegment outRuns = arena.allocate(NativeServe.COALESCED_PAGE_RUN_LAYOUT, n);
            status = (int) NativeServe.SYNOP_SERVE_DISAGG_COALESCE_PAGE_RUNS.invokeExact(
                    srcSeg, dstSeg, count, pageBytes, outRuns, n, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long stride = NativeServe.COALESCED_PAGE_RUN_LAYOUT.byteSize();
            List<CoalescedPageRun> runs = new ArrayList<>((int) n);
            for (long i = 0; i < n; i++) {
                runs.add(CoalescedPageRun.fromNative(outRuns, i * stride));
            }
            return SynopResult.ok(runs);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ServeCatalog> catalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeServe.CATALOG_INFO_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ServeCatalog.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 8. Calibrated Decision Scoring, Statistical Calibration & Escalation Gate
    // =========================================================================

    public static SynopResult<DecisionScoreResult> scoreDecisionCandidates(
            double[] rawLogScores, double temperature, double[] ordinalLevels) {
        if (rawLogScores != null
                && ordinalLevels != null
                && ordinalLevels.length != rawLogScores.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "ordinalLevels length must match rawLogScores length");
        }
        try (Arena arena = Arena.ofConfined()) {
            long n = rawLogScores == null ? 0L : rawLogScores.length;
            MemorySegment scoresSeg = (rawLogScores == null || rawLogScores.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, rawLogScores);
            MemorySegment ordSeg = (ordinalLevels == null || ordinalLevels.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, ordinalLevels);
            MemorySegment outProbs = n > 0L
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, n)
                    : MemorySegment.NULL;
            MemorySegment outSummary = arena.allocate(NativeServe.DECISION_SUMMARY_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_SCORE_DECISION_CANDIDATES.invokeExact(
                    scoresSeg, n, temperature, ordSeg, outProbs, outSummary);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            double[] probs = n == 0L ? new double[0] : outProbs.toArray(ValueLayout.JAVA_DOUBLE);
            return SynopResult.ok(new DecisionScoreResult(probs, DecisionSummary.fromNative(outSummary)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<CalibrationMetrics> computeCalibrationMetrics(
            double[] probsFlat,
            long numSamples,
            long numClasses,
            long[] targets,
            long numBins) {
        if (probsFlat != null && targets != null) {
            if (numSamples < 0L || numClasses < 0L
                    || (numClasses > 0L && numSamples > Long.MAX_VALUE / numClasses)
                    || numSamples * numClasses != probsFlat.length
                    || targets.length != numSamples) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG,
                        "computeCalibrationMetrics shape mismatch");
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment probsSeg = (probsFlat == null || probsFlat.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, probsFlat);
            MemorySegment targetsSeg = (targets == null || targets.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, targets);
            MemorySegment outMetrics = arena.allocate(NativeServe.CALIBRATION_METRICS_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_COMPUTE_CALIBRATION_METRICS.invokeExact(
                    probsSeg, numSamples, numClasses, targetsSeg, numBins, outMetrics);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(CalibrationMetrics.fromNative(outMetrics));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> fitTemperatureNewton(
            double[] logitsFlat,
            long numSamples,
            long numClasses,
            long[] targets,
            long maxIters) {
        if (logitsFlat != null && targets != null) {
            if (numSamples < 0L || numClasses < 0L
                    || (numClasses > 0L && numSamples > Long.MAX_VALUE / numClasses)
                    || numSamples * numClasses != logitsFlat.length
                    || targets.length != numSamples) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG,
                        "fitTemperatureNewton shape mismatch");
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment logitsSeg = (logitsFlat == null || logitsFlat.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, logitsFlat);
            MemorySegment targetsSeg = (targets == null || targets.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, targets);
            MemorySegment outTemp = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeServe.SYNOP_SERVE_FIT_TEMPERATURE_NEWTON.invokeExact(
                    logitsSeg, numSamples, numClasses, targetsSeg, maxIters, outTemp);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outTemp.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<EscalationResult> evaluateEscalationGate(
            double[] probs,
            double minConfidence,
            double minMargin,
            double maxNormalizedEntropy) {
        try (Arena arena = Arena.ofConfined()) {
            long n = probs == null ? 0L : probs.length;
            MemorySegment probsSeg = (probs == null || probs.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, probs);
            MemorySegment outResult = arena.allocate(NativeServe.ESCALATION_RESULT_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_EVALUATE_ESCALATION_GATE.invokeExact(
                    probsSeg, n, minConfidence, minMargin, maxNormalizedEntropy, outResult);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(EscalationResult.fromNative(outResult));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Long> recurrentKvEffectiveSlots(
            RecurrentKvCacheMode mode,
            long maxLoops) {
        if (mode == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "mode is null");
        }
        return recurrentKvEffectiveSlots(mode.code(), maxLoops);
    }

    public static SynopResult<Long> recurrentKvEffectiveSlots(int modeTag, long maxLoops) {
        if (maxLoops < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "maxLoops must be non-negative");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outSlots = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_RECURRENT_KV_EFFECTIVE_SLOTS.invokeExact(
                    modeTag, maxLoops, outSlots);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outSlots.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 10. SubCubic-LLM (arXiv:2612.40290) Dyadic Weight Input-Sum Eviction Order
    // =========================================================================

    public static SynopResult<long[]> subCubicDyadicEvictionOrder(long numGroups) {
        if (numGroups < 0L || numGroups > Integer.MAX_VALUE) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "numGroups must be in [0, Integer.MAX_VALUE]");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            if (numGroups == 0L) {
                int status = (int) NativeServe.SYNOP_SUBCUBIC_DYADIC_EVICTION_ORDER.invokeExact(
                        0L, MemorySegment.NULL, 0L, outLen);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new long[0]);
            }
            MemorySegment outOrder = arena.allocate(ValueLayout.JAVA_LONG, numGroups);
            int status = (int) NativeServe.SYNOP_SUBCUBIC_DYADIC_EVICTION_ORDER.invokeExact(
                    numGroups, outOrder, numGroups, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long actual = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (actual == 0L) {
                return SynopResult.ok(new long[0]);
            }
            return SynopResult.ok(
                    outOrder.asSlice(0L, actual * ValueLayout.JAVA_LONG.byteSize())
                            .toArray(ValueLayout.JAVA_LONG));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
