package rs.synop.rl;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeRl;
import rs.synop.rl.RlStructs.ReplayTransitionInfo;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopReplayBatchHandle}.
 */
public final class ReplayBatch implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    ReplayBatch(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeRl.SYNOP_RL_REPLAY_BATCH_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> len() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeRl.SYNOP_RL_REPLAY_BATCH_LEN.invokeExact(handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<ReplayTransitionInfo> itemInfo(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeRl.REPLAY_TRANSITION_INFO_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_REPLAY_BATCH_ITEM_INFO.invokeExact(
                    handle.get(), index, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ReplayTransitionInfo.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<float[]> copyObs(long index, int obsLen) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment buf = obsLen > 0
                    ? arena.allocate(ValueLayout.JAVA_FLOAT, obsLen)
                    : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_REPLAY_BATCH_COPY_OBS.invokeExact(
                    handle.get(), index, buf, (long) obsLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(obsLen == 0 ? new float[0] : buf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<float[]> copyAction(long index, int actionLen) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment buf = actionLen > 0
                    ? arena.allocate(ValueLayout.JAVA_FLOAT, actionLen)
                    : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_REPLAY_BATCH_COPY_ACTION.invokeExact(
                    handle.get(), index, buf, (long) actionLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(actionLen == 0 ? new float[0] : buf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<float[]> copyNextObs(long index, int nextObsLen) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment buf = nextObsLen > 0
                    ? arena.allocate(ValueLayout.JAVA_FLOAT, nextObsLen)
                    : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_REPLAY_BATCH_COPY_NEXT_OBS.invokeExact(
                    handle.get(), index, buf, (long) nextObsLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(nextObsLen == 0 ? new float[0] : buf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
