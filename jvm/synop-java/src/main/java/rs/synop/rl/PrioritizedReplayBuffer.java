package rs.synop.rl;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeRl;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopPrioritizedReplayBufferHandle}.
 */
public final class PrioritizedReplayBuffer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private PrioritizedReplayBuffer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<PrioritizedReplayBuffer> create(
            long capacity, double alpha, double beta, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeRl.SYNOP_RL_PRIORITIZED_REPLAY_NEW.invokeExact(
                    capacity, alpha, beta, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PrioritizedReplayBuffer(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeRl.SYNOP_RL_PRIORITIZED_REPLAY_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> capacity() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeRl.SYNOP_RL_PRIORITIZED_REPLAY_CAPACITY.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> len() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeRl.SYNOP_RL_PRIORITIZED_REPLAY_LEN.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> setBeta(double beta) {
        try {
            int status = (int) NativeRl.SYNOP_RL_PRIORITIZED_REPLAY_SET_BETA.invokeExact(
                    handle.get(), beta);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> push(
            float[] obs,
            float[] action,
            float reward,
            float[] nextObs,
            boolean terminated,
            boolean truncated,
            float logProb,
            float value) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment obsSeg = Rl.allocFloats(arena, obs);
            MemorySegment actSeg = Rl.allocFloats(arena, action);
            MemorySegment nextSeg = Rl.allocFloats(arena, nextObs);
            int status = (int) NativeRl.SYNOP_RL_PRIORITIZED_REPLAY_PUSH.invokeExact(
                    handle.get(),
                    obsSeg,
                    obs == null ? 0L : (long) obs.length,
                    actSeg,
                    action == null ? 0L : (long) action.length,
                    reward,
                    nextSeg,
                    nextObs == null ? 0L : (long) nextObs.length,
                    terminated,
                    truncated,
                    logProb,
                    value);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<ReplayBatch> sample(long batchSize) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeRl.SYNOP_RL_PRIORITIZED_REPLAY_SAMPLE.invokeExact(
                    handle.get(), batchSize, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ReplayBatch(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> updatePriorities(long[] indices, float[] tdErrors) {
        try (Arena arena = Arena.ofConfined()) {
            long count = indices == null ? 0L : indices.length;
            MemorySegment idxSeg = Rl.allocLongs(arena, indices);
            MemorySegment tdSeg = Rl.allocFloats(arena, tdErrors);
            int status = (int) NativeRl.SYNOP_RL_PRIORITIZED_REPLAY_UPDATE_PRIORITIES.invokeExact(
                    handle.get(), idxSeg, tdSeg, count);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
