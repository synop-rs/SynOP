package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.OffloadPrefetchStats;

/**
 * RAII wrapper over {@code SynopServeOffloadPrefetcherHandle}.
 */
public final class OffloadPrefetcher implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private OffloadPrefetcher(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<OffloadPrefetcher> create(
            int blockTokens, int headDim, int hbmCacheCapacityPages) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_OFFLOAD_PREFETCHER_NEW.invokeExact(
                    blockTokens, headDim, hbmCacheCapacityPages, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new OffloadPrefetcher(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_OFFLOAD_PREFETCHER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> offloadBlock(short layerIdx, int blockId, float[] values) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment valSeg = (values == null || values.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, values);
            long valLen = values == null ? 0L : values.length;
            MemorySegment outBytes = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_OFFLOAD_PREFETCHER_OFFLOAD_BLOCK.invokeExact(
                    handle.get(), layerIdx, blockId, valSeg, valLen, outBytes);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBytes.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> scheduleLookahead(short targetLayer, int[] blockIds) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment idsSeg = (blockIds == null || blockIds.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, blockIds);
            long idsLen = blockIds == null ? 0L : blockIds.length;
            MemorySegment outPrefetched = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_OFFLOAD_PREFETCHER_SCHEDULE_LOOKAHEAD
                    .invokeExact(handle.get(), targetLayer, idsSeg, idsLen, outPrefetched);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outPrefetched.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<OffloadPrefetchStats> stats() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeServe.OFFLOAD_PREFETCH_STATS_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_OFFLOAD_PREFETCHER_STATS.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(OffloadPrefetchStats.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
