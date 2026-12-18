package rs.synop.rl;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeRl;
import rs.synop.rl.RlStructs.GaeResult;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopGaeEstimatorHandle}.
 */
public final class GaeEstimator implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GaeEstimator(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GaeEstimator> create(
            double gamma, double gaeLambda, boolean normalize) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeRl.SYNOP_RL_GAE_ESTIMATOR_NEW.invokeExact(
                    gamma, gaeLambda, normalize, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GaeEstimator(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeRl.SYNOP_RL_GAE_ESTIMATOR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<GaeResult> compute(
            float[] rewards, float[] values, byte[] dones, float lastValue) {
        try (Arena arena = Arena.ofConfined()) {
            long len = rewards == null ? 0L : rewards.length;
            MemorySegment rSeg = Rl.allocFloats(arena, rewards);
            MemorySegment vSeg = Rl.allocFloats(arena, values);
            MemorySegment dSeg = Rl.allocBytes(arena, dones);
            MemorySegment outAdv = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            MemorySegment outRet = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_GAE_ESTIMATOR_COMPUTE.invokeExact(
                    handle.get(), rSeg, vSeg, dSeg, len, lastValue, outAdv, outRet);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GaeResult(
                    len == 0L ? new float[0] : outAdv.toArray(ValueLayout.JAVA_FLOAT),
                    len == 0L ? new float[0] : outRet.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
