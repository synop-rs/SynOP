package rs.synop.hal;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.OptionalLong;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeHal;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopWorkStealingDequeHandle}
 * (lock-free Chase-Lev work-stealing deque of {@code uint64_t} items).
 */
public final class WorkStealingDeque implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private WorkStealingDeque(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /**
     * Creates a new work-stealing deque ({@code capacity == 0} defaults to 64 in Rust).
     */
    public static SynopResult<WorkStealingDeque> create(long capacity) {
        if (capacity < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "capacity must be non-negative: " + capacity);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeHal.SYNOP_HAL_WORK_STEALING_DEQUE_NEW.invokeExact(capacity, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new WorkStealingDeque(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns {@code true} while this handle owns a live native deque. */
    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    /** Returns the underlying native handle pointer, or {@link MemorySegment#NULL} if closed. */
    public MemorySegment rawHandle() {
        return handle.get();
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeHal.SYNOP_HAL_WORK_STEALING_DEQUE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    /** Pushes {@code item} onto the owner's local bottom end. */
    public SynopResult<Void> pushLocal(long item) {
        try {
            int status = (int) NativeHal.SYNOP_HAL_WORK_STEALING_DEQUE_PUSH_LOCAL.invokeExact(
                    rawHandle(), item);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Pops an item from the owner's local bottom end (LIFO). */
    public SynopResult<OptionalLong> popLocal() {
        return takeItem(NativeHal.SYNOP_HAL_WORK_STEALING_DEQUE_POP_LOCAL);
    }

    /** Steals an item from the top end (FIFO, thread-safe for concurrent thieves). */
    public SynopResult<OptionalLong> steal() {
        return takeItem(NativeHal.SYNOP_HAL_WORK_STEALING_DEQUE_STEAL);
    }

    /** Returns the approximate number of queued items in the deque. */
    public SynopResult<Long> length() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeHal.SYNOP_HAL_WORK_STEALING_DEQUE_LEN.invokeExact(
                    rawHandle(), outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLen.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns whether the deque is currently empty. */
    public SynopResult<Boolean> isEmpty() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outEmpty = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeHal.SYNOP_HAL_WORK_STEALING_DEQUE_IS_EMPTY.invokeExact(
                    rawHandle(), outEmpty);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outEmpty.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private SynopResult<OptionalLong> takeItem(MethodHandle fn) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outItem = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outHasItem = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) fn.invokeExact(rawHandle(), outItem, outHasItem);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            boolean hasItem = outHasItem.get(ValueLayout.JAVA_BOOLEAN, 0L);
            return SynopResult.ok(hasItem
                    ? OptionalLong.of(outItem.get(ValueLayout.JAVA_LONG, 0L))
                    : OptionalLong.empty());
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
