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
import rs.synop.serve.ServeOutputs.CoalescedPageRun;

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
}
