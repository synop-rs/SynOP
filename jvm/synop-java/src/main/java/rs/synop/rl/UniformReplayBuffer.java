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
 * RAII wrapper over {@code SynopUniformReplayBufferHandle}.
 */
public final class UniformReplayBuffer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private UniformReplayBuffer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<UniformReplayBuffer> create(long capacity, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeRl.SYNOP_RL_UNIFORM_REPLAY_NEW.invokeExact(
                    capacity, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new UniformReplayBuffer(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeRl.SYNOP_RL_UNIFORM_REPLAY_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> capacity() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeRl.SYNOP_RL_UNIFORM_REPLAY_CAPACITY.invokeExact(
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
            int status = (int) NativeRl.SYNOP_RL_UNIFORM_REPLAY_LEN.invokeExact(handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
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
            int status = (int) NativeRl.SYNOP_RL_UNIFORM_REPLAY_PUSH.invokeExact(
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
            int status = (int) NativeRl.SYNOP_RL_UNIFORM_REPLAY_SAMPLE.invokeExact(
                    handle.get(), batchSize, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ReplayBatch(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
