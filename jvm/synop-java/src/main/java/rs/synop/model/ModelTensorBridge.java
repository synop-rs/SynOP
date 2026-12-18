package rs.synop.model;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.nio.charset.StandardCharsets;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Package-private FFM marshaling and {@link Tensor} handle bridge for {@code rs.synop.model}.
 */
final class ModelTensorBridge {
    private static final MethodHandle FROM_RAW_HANDLE = resolveFromRawHandle();

    private ModelTensorBridge() {}

    @FunctionalInterface
    interface StringWriter {
        int invoke(MemorySegment outBuf, long cap, MemorySegment outLen) throws Throwable;
    }

    @FunctionalInterface
    interface OptionalStringWriter {
        int invoke(MemorySegment outBuf, long cap, MemorySegment outLen, MemorySegment outFound) throws Throwable;
    }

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

    static MemorySegment allocCString(Arena arena, String value) {
        return value == null ? MemorySegment.NULL : arena.allocateFrom(value, StandardCharsets.UTF_8);
    }

    static MemorySegment allocCStringArray(Arena arena, String[] values) {
        if (values == null) {
            return MemorySegment.NULL;
        }
        MemorySegment arr = arena.allocate(ValueLayout.ADDRESS, Math.max(1L, values.length));
        for (int i = 0; i < values.length; i++) {
            arr.setAtIndex(ValueLayout.ADDRESS, i, allocCString(arena, values[i]));
        }
        return arr;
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

    static MemorySegment allocLongs(Arena arena, long[] values) {
        if (values == null) {
            return MemorySegment.NULL;
        }
        return values.length == 0
                ? arena.allocate(ValueLayout.JAVA_LONG, 1L)
                : arena.allocateFrom(ValueLayout.JAVA_LONG, values);
    }

    static MemorySegment allocBytes(Arena arena, byte[] values) {
        if (values == null) {
            return MemorySegment.NULL;
        }
        return values.length == 0
                ? arena.allocate(ValueLayout.JAVA_BYTE, 1L)
                : arena.allocateFrom(ValueLayout.JAVA_BYTE, values);
    }

    static int[] readIntSlice(MemorySegment buf, long count) {
        int n = Math.toIntExact(count);
        int[] out = new int[n];
        if (n > 0) {
            MemorySegment.copy(buf, ValueLayout.JAVA_INT, 0L, out, 0, n);
        }
        return out;
    }

    static byte[] readFixedBytes(MemorySegment seg, long offset, int length) {
        byte[] out = new byte[length];
        if (length > 0) {
            MemorySegment.copy(seg, ValueLayout.JAVA_BYTE, offset, out, 0, length);
        }
        return out;
    }

    static String readFixedCString(MemorySegment seg, long offset, int maxLen) {
        int len = 0;
        while (len < maxLen && seg.get(ValueLayout.JAVA_BYTE, offset + len) != 0) {
            len++;
        }
        if (len == 0) {
            return "";
        }
        byte[] bytes = new byte[len];
        MemorySegment.copy(seg, ValueLayout.JAVA_BYTE, offset, bytes, 0, len);
        return new String(bytes, StandardCharsets.UTF_8);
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

    static SynopResult<String> readDynamicCString(Arena arena, long initialCap, StringWriter writer)
            throws Throwable {
        long cap = Math.max(16L, initialCap);
        MemorySegment buf = arena.allocate(ValueLayout.JAVA_BYTE, cap);
        MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
        int status = writer.invoke(buf, cap, outLen);
        if (status != SynopStatus.OK.code()) {
            long needed = outLen.get(ValueLayout.JAVA_LONG, 0L) + 1L;
            if (needed > cap) {
                buf = arena.allocate(ValueLayout.JAVA_BYTE, needed);
                status = writer.invoke(buf, needed, outLen);
            }
        }
        if (status != SynopStatus.OK.code()) {
            return SynopResult.fromNativeError(status);
        }
        return SynopResult.ok(readUtf8Bytes(buf, outLen.get(ValueLayout.JAVA_LONG, 0L)));
    }

    static SynopResult<java.util.Optional<String>> readOptionalDynamicCString(
            Arena arena, long initialCap, OptionalStringWriter writer) throws Throwable {
        long cap = Math.max(16L, initialCap);
        MemorySegment buf = arena.allocate(ValueLayout.JAVA_BYTE, cap);
        MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
        MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
        int status = writer.invoke(buf, cap, outLen, outFound);
        if (status != SynopStatus.OK.code()) {
            long needed = outLen.get(ValueLayout.JAVA_LONG, 0L) + 1L;
            if (needed > cap) {
                buf = arena.allocate(ValueLayout.JAVA_BYTE, needed);
                status = writer.invoke(buf, needed, outLen, outFound);
            }
        }
        if (status != SynopStatus.OK.code()) {
            return SynopResult.fromNativeError(status);
        }
        if (!outFound.get(ValueLayout.JAVA_BOOLEAN, 0L)) {
            return SynopResult.ok(java.util.Optional.empty());
        }
        return SynopResult.ok(java.util.Optional.of(readUtf8Bytes(buf, outLen.get(ValueLayout.JAVA_LONG, 0L))));
    }
}
