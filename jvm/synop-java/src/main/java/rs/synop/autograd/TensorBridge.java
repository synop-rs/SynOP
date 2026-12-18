package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopStatus;

/**
 * Package-private bridge for converting raw {@code SynopTensorHandle*} pointers to/from
 * {@link Tensor} without modifying {@code rs.synop.core.Tensor}.
 */
final class TensorBridge {
    private static final MethodHandle FROM_RAW_HANDLE = resolveFromRawHandle();

    private TensorBridge() {}

    private static MethodHandle resolveFromRawHandle() {
        try {
            MethodHandles.Lookup lookup =
                    MethodHandles.privateLookupIn(Tensor.class, MethodHandles.lookup());
            return lookup.findStatic(
                    Tensor.class,
                    "fromRawHandle",
                    MethodType.methodType(Tensor.class, MemorySegment.class));
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    static Tensor wrap(MemorySegment rawHandle) {
        if (rawHandle == null || rawHandle.equals(MemorySegment.NULL)) {
            return null;
        }
        try {
            return (Tensor) FROM_RAW_HANDLE.invokeExact(rawHandle);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    static MemorySegment unwrap(Tensor tensor) {
        return tensor == null ? MemorySegment.NULL : tensor.rawHandle();
    }

    /** Clones a borrowed or owned raw {@code SynopTensorHandle*} into a fresh Rust-owned handle. */
    static MemorySegment cloneRaw(MemorySegment rawHandle) {
        if (rawHandle == null || rawHandle.equals(MemorySegment.NULL)) {
            return MemorySegment.NULL;
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCore.SYNOP_TENSOR_CLONE.invokeExact(rawHandle, out);
            if (status != SynopStatus.OK.code()) {
                throw new IllegalStateException("synop_tensor_clone failed with status " + status);
            }
            return out.get(ValueLayout.ADDRESS, 0L);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    static MemorySegment allocateHandleArray(Arena arena, Tensor[] tensors) {
        if (tensors == null || tensors.length == 0) {
            return MemorySegment.NULL;
        }
        MemorySegment seg = arena.allocate(ValueLayout.ADDRESS, tensors.length);
        for (int i = 0; i < tensors.length; i++) {
            seg.setAtIndex(ValueLayout.ADDRESS, i, unwrap(tensors[i]));
        }
        return seg;
    }
}
