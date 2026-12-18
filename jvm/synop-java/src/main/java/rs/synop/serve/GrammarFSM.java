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
 * RAII wrapper over {@code SynopServeGrammarFsmHandle}.
 */
public final class GrammarFSM implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GrammarFSM(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GrammarFSM> fromAllowed(int vocabSize, int[] allowedTokens) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment allowedSeg = (allowedTokens == null || allowedTokens.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, allowedTokens);
            long allowedLen = allowedTokens == null ? 0L : allowedTokens.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_GRAMMAR_FSM_FROM_ALLOWED.invokeExact(
                    vocabSize, allowedSeg, allowedLen, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GrammarFSM(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    MemorySegment rawHandle() {
        return handle.get();
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeServe.SYNOP_SERVE_GRAMMAR_FSM_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> applyMask(long seqId, int stateId, float[] logits) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment logitsSeg = logits == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, logits);
            long vocabSize = logits == null ? 0L : logits.length;
            MemorySegment outAllowed = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_GRAMMAR_FSM_APPLY_MASK.invokeExact(
                    handle.get(), seqId, stateId, logitsSeg, vocabSize, outAllowed);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            if (logits != null) {
                float[] masked = logitsSeg.toArray(ValueLayout.JAVA_FLOAT);
                System.arraycopy(masked, 0, logits, 0, logits.length);
            }
            return SynopResult.ok(outAllowed.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
