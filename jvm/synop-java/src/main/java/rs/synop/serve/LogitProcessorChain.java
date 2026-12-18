package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopServeLogitProcessorChainHandle}.
 */
public final class LogitProcessorChain implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private LogitProcessorChain(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<LogitProcessorChain> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_LOGIT_CHAIN_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LogitProcessorChain(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeServe.SYNOP_SERVE_LOGIT_CHAIN_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> addNoRepeatNgram(int ngramSize) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_LOGIT_CHAIN_ADD_NO_REPEAT_NGRAM.invokeExact(
                    handle.get(), ngramSize);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> addTypicalWarper(float mass, int minTokensToKeep) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_LOGIT_CHAIN_ADD_TYPICAL_WARPER.invokeExact(
                    handle.get(), mass, minTokensToKeep);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> addEtaWarper(float epsilon, int minTokensToKeep) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_LOGIT_CHAIN_ADD_ETA_WARPER.invokeExact(
                    handle.get(), epsilon, minTokensToKeep);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> addEpsilonWarper(float epsilon, int minTokensToKeep) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_LOGIT_CHAIN_ADD_EPSILON_WARPER.invokeExact(
                    handle.get(), epsilon, minTokensToKeep);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> stageCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_LOGIT_CHAIN_STAGE_COUNT.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<float[]> process(
            long seqId,
            int[] historyTokens,
            SamplingParams params,
            GrammarFSM grammar,
            int grammarStateId,
            float[] logits) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment histSeg = (historyTokens == null || historyTokens.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, historyTokens);
            long histLen = historyTokens == null ? 0L : historyTokens.length;
            MemorySegment paramsSeg = params == null ? MemorySegment.NULL : params.toNative(arena);
            MemorySegment grammarPtr = grammar == null ? MemorySegment.NULL : grammar.rawHandle();
            MemorySegment logitsSeg = logits == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, logits);
            long vocabSize = logits == null ? 0L : logits.length;
            int status = (int) NativeServe.SYNOP_SERVE_LOGIT_CHAIN_PROCESS.invokeExact(
                    handle.get(), seqId, histSeg, histLen, paramsSeg, grammarPtr,
                    grammarStateId, logitsSeg, vocabSize);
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
}
