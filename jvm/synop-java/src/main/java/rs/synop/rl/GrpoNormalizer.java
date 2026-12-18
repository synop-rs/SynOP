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
 * RAII wrapper over {@code SynopGrpoNormalizerHandle}.
 */
public final class GrpoNormalizer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GrpoNormalizer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GrpoNormalizer> create(boolean scaleByStd, double eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeRl.SYNOP_RL_GRPO_NORMALIZER_NEW.invokeExact(
                    scaleByStd, eps, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GrpoNormalizer(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeRl.SYNOP_RL_GRPO_NORMALIZER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<float[]> compute(long[] groupIds, float[] rewards) {
        try (Arena arena = Arena.ofConfined()) {
            long len = rewards == null ? 0L : rewards.length;
            MemorySegment gSeg = Rl.allocLongs(arena, groupIds);
            MemorySegment rSeg = Rl.allocFloats(arena, rewards);
            MemorySegment out = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_GRPO_NORMALIZER_COMPUTE.invokeExact(
                    handle.get(), gSeg, rSeg, len, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(len == 0L ? new float[0] : out.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
