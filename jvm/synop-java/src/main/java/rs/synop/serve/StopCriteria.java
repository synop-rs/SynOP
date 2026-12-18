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
 * RAII wrapper over {@code SynopServeStopCriteriaHandle}.
 */
public final class StopCriteria implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private StopCriteria(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<StopCriteria> create(
            int[] eosTokenIds, int maxNewTokens, int minNewTokens) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment eosSeg = (eosTokenIds == null || eosTokenIds.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, eosTokenIds);
            long eosLen = eosTokenIds == null ? 0L : eosTokenIds.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_STOP_CRITERIA_NEW.invokeExact(
                    eosSeg, eosLen, maxNewTokens, minNewTokens, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new StopCriteria(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_STOP_CRITERIA_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> addSequence(int[] seqTokens) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seqSeg = (seqTokens == null || seqTokens.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, seqTokens);
            long seqLen = seqTokens == null ? 0L : seqTokens.length;
            int status = (int) NativeServe.SYNOP_SERVE_STOP_CRITERIA_ADD_SEQUENCE.invokeExact(
                    handle.get(), seqSeg, seqLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> evaluate(
            int[] prevGenerated,
            int newToken,
            int newGeneratedLen,
            boolean grammarAccept) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment prevSeg = (prevGenerated == null || prevGenerated.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, prevGenerated);
            long prevLen = prevGenerated == null ? 0L : prevGenerated.length;
            MemorySegment outReason = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_STOP_CRITERIA_EVALUATE.invokeExact(
                    handle.get(), prevSeg, prevLen, newToken, newGeneratedLen,
                    grammarAccept, outReason);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outReason.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
