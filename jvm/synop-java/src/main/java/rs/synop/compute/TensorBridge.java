package rs.synop.compute;

import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;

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

    static void closeQuietly(Tensor... tensors) {
        for (Tensor t : tensors) {
            if (t != null) {
                t.close();
            }
        }
    }
}
