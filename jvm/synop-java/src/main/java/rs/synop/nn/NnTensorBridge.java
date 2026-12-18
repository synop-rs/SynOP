package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.nio.charset.StandardCharsets;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;

/**
 * Package-private bridge for converting raw {@code SynopTensorHandle*} pointers to/from
 * {@link Tensor} and common FFM marshaling helpers for {@code rs.synop.nn}.
 */
final class NnTensorBridge {
    private static final MethodHandle FROM_RAW_HANDLE = resolveFromRawHandle();

    private NnTensorBridge() {}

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

    static MemorySegment allocCString(Arena arena, String value) {
        return value == null ? MemorySegment.NULL : arena.allocateFrom(value, StandardCharsets.UTF_8);
    }

    static MemorySegment allocFloats(Arena arena, float[] values) {
        if (values == null) {
            return MemorySegment.NULL;
        }
        return values.length == 0
                ? arena.allocate(ValueLayout.JAVA_FLOAT, 1L)
                : arena.allocateFrom(ValueLayout.JAVA_FLOAT, values);
    }

    static MemorySegment allocDoubles(Arena arena, double[] values) {
        if (values == null) {
            return MemorySegment.NULL;
        }
        return values.length == 0
                ? arena.allocate(ValueLayout.JAVA_DOUBLE, 1L)
                : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, values);
    }

    static MemorySegment allocInts(Arena arena, int[] values) {
        if (values == null) {
            return MemorySegment.NULL;
        }
        return values.length == 0
                ? arena.allocate(ValueLayout.JAVA_INT, 1L)
                : arena.allocateFrom(ValueLayout.JAVA_INT, values);
    }

    static MemorySegment allocBytes(Arena arena, byte[] values) {
        if (values == null) {
            return MemorySegment.NULL;
        }
        return values.length == 0
                ? arena.allocate(ValueLayout.JAVA_BYTE, 1L)
                : arena.allocateFrom(ValueLayout.JAVA_BYTE, values);
    }

    static MemorySegment allocTensorPointerArray(Arena arena, Tensor[] tensors) {
        if (tensors == null) {
            return MemorySegment.NULL;
        }
        long count = tensors.length;
        MemorySegment arr = arena.allocate(ValueLayout.ADDRESS, Math.max(1L, count));
        for (int i = 0; i < tensors.length; i++) {
            arr.setAtIndex(ValueLayout.ADDRESS, i, unwrap(tensors[i]));
        }
        return arr;
    }

    static float[] readFloatSlice(MemorySegment buf, long count) {
        int n = Math.toIntExact(count);
        float[] out = new float[n];
        if (n > 0) {
            MemorySegment.copy(buf, ValueLayout.JAVA_FLOAT, 0L, out, 0, n);
        }
        return out;
    }

    static int[] readIntSlice(MemorySegment buf, long count) {
        int n = Math.toIntExact(count);
        int[] out = new int[n];
        if (n > 0) {
            MemorySegment.copy(buf, ValueLayout.JAVA_INT, 0L, out, 0, n);
        }
        return out;
    }

    static byte[] readByteSlice(MemorySegment buf, long count) {
        int n = Math.toIntExact(count);
        byte[] out = new byte[n];
        if (n > 0) {
            MemorySegment.copy(buf, ValueLayout.JAVA_BYTE, 0L, out, 0, n);
        }
        return out;
    }

    static String readUtf8Bytes(MemorySegment buf, long byteLen) {
        int n = Math.toIntExact(byteLen);
        if (n == 0) {
            return "";
        }
        byte[] bytes = new byte[n];
        MemorySegment.copy(buf, ValueLayout.JAVA_BYTE, 0L, bytes, 0, n);
        return new String(bytes, StandardCharsets.UTF_8);
    }
}
