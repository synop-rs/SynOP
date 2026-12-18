package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.PrefixCacheMetrics;
import rs.synop.serve.ServeOutputs.PrefixMatchInfo;

/**
 * RAII wrapper over {@code SynopServePrefixRadixCacheHandle} (4-tuple isolated radix prefix cache).
 */
public final class PrefixRadixCache implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private PrefixRadixCache(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<PrefixRadixCache> create(
            PagedKvPool pool, KvQuantDesc quantDesc, int maxCachedPages) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pPtr = pool == null ? MemorySegment.NULL : pool.rawHandle();
            MemorySegment qPtr = quantDesc == null ? MemorySegment.NULL : quantDesc.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_PREFIX_RADIX_CACHE_NEW.invokeExact(
                    pPtr, qPtr, maxCachedPages, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PrefixRadixCache(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_PREFIX_RADIX_CACHE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> insertPages(
            int[] promptTokens, long adapterSlotId, byte[] mmHashBytes) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment tokSeg = (promptTokens == null || promptTokens.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, promptTokens);
            long tokLen = promptTokens == null ? 0L : promptTokens.length;
            MemorySegment mmSeg = (mmHashBytes == null || mmHashBytes.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_BYTE, mmHashBytes);
            long mmLen = mmHashBytes == null ? 0L : mmHashBytes.length;
            MemorySegment outInserted = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_PREFIX_RADIX_INSERT_PAGES.invokeExact(
                    handle.get(), tokSeg, tokLen, adapterSlotId, mmSeg, mmLen, outInserted);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outInserted.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<PrefixMatchInfo> match(
            int[] promptTokens, long adapterSlotId, byte[] mmHashBytes) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment tokSeg = (promptTokens == null || promptTokens.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, promptTokens);
            long tokLen = promptTokens == null ? 0L : promptTokens.length;
            MemorySegment mmSeg = (mmHashBytes == null || mmHashBytes.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_BYTE, mmHashBytes);
            long mmLen = mmHashBytes == null ? 0L : mmHashBytes.length;
            MemorySegment outMatch = arena.allocate(NativeServe.PREFIX_MATCH_INFO_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_PREFIX_RADIX_MATCH.invokeExact(
                    handle.get(), tokSeg, tokLen, adapterSlotId, mmSeg, mmLen, outMatch);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(PrefixMatchInfo.fromNative(outMatch));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<PrefixCacheMetrics> metrics() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeServe.PREFIX_CACHE_METRICS_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_PREFIX_RADIX_METRICS.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(PrefixCacheMetrics.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
