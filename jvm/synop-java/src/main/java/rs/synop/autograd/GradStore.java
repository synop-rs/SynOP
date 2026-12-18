package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopGradStoreHandle}.
 */
public final class GradStore implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    GradStore(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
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
                NativeAutograd.SYNOP_AUTOGRAD_GRAD_STORE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Optional<Tensor>> get(TrackedTensor tracked) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outGrad = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            MemorySegment trackedPtr = tracked == null ? MemorySegment.NULL : tracked.rawHandle();
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_STORE_GET.invokeExact(
                    rawHandle(), trackedPtr, outGrad, outFound);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            if (!outFound.get(ValueLayout.JAVA_BOOLEAN, 0L)) {
                return SynopResult.ok(Optional.empty());
            }
            return SynopResult.ok(Optional.ofNullable(TensorBridge.wrap(outGrad.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Optional<Tensor>> getById(int nodeId) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outGrad = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_STORE_GET_BY_ID.invokeExact(
                    rawHandle(), nodeId, outGrad, outFound);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            if (!outFound.get(ValueLayout.JAVA_BOOLEAN, 0L)) {
                return SynopResult.ok(Optional.empty());
            }
            return SynopResult.ok(Optional.ofNullable(TensorBridge.wrap(outGrad.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
