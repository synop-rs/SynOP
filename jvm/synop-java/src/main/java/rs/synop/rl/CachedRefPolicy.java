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
 * RAII wrapper over {@code SynopCachedRefPolicyHandle}.
 */
public final class CachedRefPolicy implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private CachedRefPolicy(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<CachedRefPolicy> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeRl.SYNOP_RL_CACHED_REF_POLICY_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CachedRefPolicy(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeRl.SYNOP_RL_CACHED_REF_POLICY_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> insertTokenSample(
            long sampleId,
            long groupId,
            int[] promptIds,
            int[] responseIds,
            float[] oldLogProbs,
            float[] refLogProbs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pSeg = Rl.allocInts(arena, promptIds);
            MemorySegment rSeg = Rl.allocInts(arena, responseIds);
            MemorySegment oldSeg = Rl.allocFloats(arena, oldLogProbs);
            MemorySegment refSeg = Rl.allocFloats(arena, refLogProbs);
            long lpLen = oldLogProbs == null ? 0L : oldLogProbs.length;
            int status = (int) NativeRl.SYNOP_RL_CACHED_REF_POLICY_INSERT_TOKEN_SAMPLE.invokeExact(
                    handle.get(),
                    sampleId,
                    groupId,
                    pSeg,
                    promptIds == null ? 0L : (long) promptIds.length,
                    rSeg,
                    responseIds == null ? 0L : (long) responseIds.length,
                    oldSeg,
                    refSeg,
                    lpLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> len() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeRl.SYNOP_RL_CACHED_REF_POLICY_LEN.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<float[]> lookup(long sampleId) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeRl.SYNOP_RL_CACHED_REF_POLICY_LOOKUP.invokeExact(
                    handle.get(), sampleId, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeRl.SYNOP_RL_CACHED_REF_POLICY_LOOKUP.invokeExact(
                    handle.get(), sampleId, buf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
