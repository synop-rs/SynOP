package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.KvCacheManagerStats;
import rs.synop.serve.ServeOutputs.KvPageTensors;
import rs.synop.serve.ServeOutputs.KvRewindInfo;

/**
 * RAII wrapper over {@code SynopServeKvCacheManagerHandle}.
 */
public final class KvCacheManager implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private KvCacheManager(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<KvCacheManager> create(PagedKvPool pool, KvQuantDesc quantDesc) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pPtr = pool == null ? MemorySegment.NULL : pool.rawHandle();
            MemorySegment qPtr = quantDesc == null ? MemorySegment.NULL : quantDesc.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_KV_CACHE_MANAGER_NEW.invokeExact(
                    pPtr, qPtr, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new KvCacheManager(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_KV_CACHE_MANAGER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<KvCacheManagerStats> stats() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outFree = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outUsed = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outPinned = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_KV_CACHE_MANAGER_STATS.invokeExact(
                    handle.get(), outFree, outUsed, outPinned);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new KvCacheManagerStats(
                    outFree.get(ValueLayout.JAVA_INT, 0L),
                    outUsed.get(ValueLayout.JAVA_INT, 0L),
                    outPinned.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> allocateSequence(long reqId, long seqId, int initialPages) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_KV_CACHE_ALLOCATE_SEQUENCE.invokeExact(
                    handle.get(), reqId, seqId, initialPages);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> setTokenLen(long seqId, int tokenLen) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_KV_CACHE_SET_TOKEN_LEN.invokeExact(
                    handle.get(), seqId, tokenLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> writePageTensors(
            long seqId, int logicalPageIdx, Tensor kPage, Tensor vPage) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outBlockId = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_KV_CACHE_WRITE_PAGE_TENSORS.invokeExact(
                    handle.get(),
                    seqId,
                    logicalPageIdx,
                    ServeTensorBridge.unwrap(kPage),
                    ServeTensorBridge.unwrap(vPage),
                    outBlockId);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBlockId.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<KvPageTensors> readPageTensors(long seqId, int logicalPageIdx) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outK = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outV = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            outK.set(ValueLayout.ADDRESS, 0L, MemorySegment.NULL);
            outV.set(ValueLayout.ADDRESS, 0L, MemorySegment.NULL);
            int status = (int) NativeServe.SYNOP_SERVE_KV_CACHE_READ_PAGE_TENSORS.invokeExact(
                    handle.get(), seqId, logicalPageIdx, outK, outV, outFound);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            boolean found = outFound.get(ValueLayout.JAVA_BOOLEAN, 0L);
            Tensor k = ServeTensorBridge.wrap(outK.get(ValueLayout.ADDRESS, 0L));
            Tensor v = ServeTensorBridge.wrap(outV.get(ValueLayout.ADDRESS, 0L));
            return SynopResult.ok(new KvPageTensors(found, k, v));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<KvRewindInfo> rewindSequence(long seqId, int newTokenLen) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outInfo = arena.allocate(NativeServe.KV_REWIND_INFO_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_KV_CACHE_REWIND_SEQUENCE.invokeExact(
                    handle.get(), seqId, newTokenLen, outInfo);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(KvRewindInfo.fromNative(outInfo));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> freeSequence(long seqId) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outFreed = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_KV_CACHE_FREE_SEQUENCE.invokeExact(
                    handle.get(), seqId, outFreed);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outFreed.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
