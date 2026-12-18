package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopServeInProcessTransferBackendHandle}.
 */
public final class InProcessTransferBackend implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private InProcessTransferBackend(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<InProcessTransferBackend> create(PagedKvPool srcPool) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcPtr = srcPool == null ? MemorySegment.NULL : srcPool.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_INPROCESS_TRANSFER_BACKEND_NEW.invokeExact(
                    srcPtr, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(
                    new InProcessTransferBackend(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_INPROCESS_TRANSFER_BACKEND_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> registerPeer(int peerId, PagedKvPool peerPool) {
        try {
            MemorySegment peerPtr = peerPool == null ? MemorySegment.NULL : peerPool.rawHandle();
            int status = (int) NativeServe.SYNOP_SERVE_INPROCESS_TRANSFER_BACKEND_REGISTER_PEER
                    .invokeExact(handle.get(), peerId, peerPtr);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
