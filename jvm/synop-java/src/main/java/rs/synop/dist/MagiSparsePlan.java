package rs.synop.dist;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeDist;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopMagiSparsePlanHandle}
 * (MagiSparse Context Parallelism dispatch plan).
 */
public final class MagiSparsePlan implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private MagiSparsePlan(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /**
     * Plans variable-length document packing across {@code cpSize} CP ranks.
     *
     * @param policy {@code null} defaults to {@code "min_heap"}; also accepts {@code "topology_aware"}.
     */
    public static SynopResult<MagiSparsePlan> plan(
            int[] docLengths,
            int chunkSize,
            int cpSize,
            String policy,
            int ranksPerNode) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment docsSeg = docLengths == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, docLengths);
            long numDocs = docLengths == null ? 0L : docLengths.length;
            MemorySegment policySeg = policy == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(policy, StandardCharsets.UTF_8);
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_PLAN_MAGISPARSE_CP.invokeExact(
                    docsSeg, numDocs, chunkSize, cpSize, policySeg, ranksPerNode, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MagiSparsePlan(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    public MemorySegment rawHandle() {
        return handle.get();
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeDist.SYNOP_DIST_MAGISPARSE_PLAN_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> cpSize() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeDist.SYNOP_DIST_MAGISPARSE_PLAN_CP_SIZE.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> totalTokens() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeDist.SYNOP_DIST_MAGISPARSE_PLAN_TOTAL_TOKENS.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Double> flopImbalanceRatio() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeDist.SYNOP_DIST_MAGISPARSE_PLAN_FLOP_IMBALANCE_RATIO.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
