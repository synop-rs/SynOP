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
import rs.synop.serve.ServeOutputs.StateSlotHandle;

/**
 * RAII wrapper over {@code SynopServePagedStatePoolHandle}.
 */
public final class PagedStatePool implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private PagedStatePool(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<PagedStatePool> create(int maxSlots) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_PAGED_STATE_POOL_NEW.invokeExact(
                    maxSlots, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PagedStatePool(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_PAGED_STATE_POOL_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> available() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outAvail = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_PAGED_STATE_POOL_AVAILABLE.invokeExact(
                    handle.get(), outAvail);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outAvail.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<StateSlotHandle> allocSsm(long seqId, Tensor stateTensor, long seqPos) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outSlot = arena.allocate(NativeServe.STATE_SLOT_HANDLE_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_PAGED_STATE_POOL_ALLOC_SSM.invokeExact(
                    handle.get(), seqId, ServeTensorBridge.unwrap(stateTensor), seqPos, outSlot);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(StateSlotHandle.fromNative(outSlot));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> cowSnapshot(StateSlotHandle slotHandle, byte reasonFlags) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment slotSeg = slotHandle == null
                    ? MemorySegment.NULL
                    : slotHandle.toNative(arena);
            MemorySegment outSnapId = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_PAGED_STATE_POOL_COW_SNAPSHOT.invokeExact(
                    handle.get(), slotSeg, reasonFlags, outSnapId);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outSnapId.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> freeSlot(StateSlotHandle slotHandle) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment slotSeg = slotHandle == null
                    ? MemorySegment.NULL
                    : slotHandle.toNative(arena);
            int status = (int) NativeServe.SYNOP_SERVE_PAGED_STATE_POOL_FREE_SLOT.invokeExact(
                    handle.get(), slotSeg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
