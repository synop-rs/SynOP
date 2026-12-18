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

/**
 * RAII wrapper over {@code SynopServeOnlineStateTableHandle}.
 */
public final class OnlineStateTable implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private OnlineStateTable(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<OnlineStateTable> create(PagedStatePool pool) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pPtr = pool == null ? MemorySegment.NULL : pool.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_ONLINE_STATE_TABLE_NEW.invokeExact(
                    pPtr, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new OnlineStateTable(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_ONLINE_STATE_TABLE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> register(long reqId, long seqId, Tensor stateTensor, long seqPos) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_ONLINE_STATE_TABLE_REGISTER.invokeExact(
                    handle.get(), reqId, seqId, ServeTensorBridge.unwrap(stateTensor), seqPos);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> remove(long seqId) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_ONLINE_STATE_TABLE_REMOVE.invokeExact(
                    handle.get(), seqId);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
