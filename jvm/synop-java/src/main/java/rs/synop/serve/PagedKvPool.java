package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.PagedKvPoolStats;

/**
 * RAII wrapper over {@code SynopServePagedKvPoolHandle}.
 */
public final class PagedKvPool implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private PagedKvPool(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<PagedKvPool> create(KvQuantDesc quantDesc, int totalBlocks) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment qPtr = quantDesc == null ? MemorySegment.NULL : quantDesc.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_PAGED_KV_POOL_NEW.invokeExact(
                    qPtr, totalBlocks, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PagedKvPool(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_PAGED_KV_POOL_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<PagedKvPoolStats> stats() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTotal = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outFree = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outPinned = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_PAGED_KV_POOL_STATS.invokeExact(
                    handle.get(), outTotal, outFree, outPinned);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PagedKvPoolStats(
                    outTotal.get(ValueLayout.JAVA_INT, 0L),
                    outFree.get(ValueLayout.JAVA_INT, 0L),
                    outPinned.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
