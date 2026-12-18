package rs.synop.io;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeIo;
import rs.synop.nativeabi.NativeTensor;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopSafetensorsBundleHandle}.
 */
public final class SafetensorsBundle implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private SafetensorsBundle(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<SafetensorsBundle> deserialize(byte[] data) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dataSeg = data == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_BYTE, data);
            long len = data == null ? 1L : data.length;
            MemorySegment outBundle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeIo.SYNOP_IO_DESERIALIZE_SAFETENSORS.invokeExact(
                    dataSeg, len, outBundle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SafetensorsBundle(outBundle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SafetensorsBundle> load(Path path) {
        return load(path == null ? null : path.toString());
    }

    public static SynopResult<SafetensorsBundle> load(String path) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pathSeg = path == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(path, StandardCharsets.UTF_8);
            MemorySegment outBundle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeIo.SYNOP_IO_LOAD_SAFETENSORS.invokeExact(pathSeg, outBundle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SafetensorsBundle(outBundle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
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
                NativeIo.SYNOP_IO_BUNDLE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> length() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeIo.SYNOP_IO_BUNDLE_LEN.invokeExact(rawHandle(), outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLen.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> keyAt(long index) {
        if (index < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "index must be non-negative: " + index);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeIo.SYNOP_IO_BUNDLE_KEY_AT.invokeExact(
                    rawHandle(), index, MemorySegment.NULL, 0L, outLen);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok("");
            }
            MemorySegment outBuf = arena.allocate(len + 1L);
            int status = (int) NativeIo.SYNOP_IO_BUNDLE_KEY_AT.invokeExact(
                    rawHandle(), index, outBuf, len + 1L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            byte[] bytes = outBuf.asSlice(0L, len).toArray(ValueLayout.JAVA_BYTE);
            return SynopResult.ok(new String(bytes, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<List<String>> keys() {
        SynopResult<Long> lenRes = length();
        if (lenRes.isErr()) {
            return SynopResult.err(lenRes.error());
        }
        long count = lenRes.unwrap();
        if (count > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "bundle length overflow: " + count);
        }
        List<String> result = new ArrayList<>((int) count);
        for (long i = 0L; i < count; i++) {
            SynopResult<String> kRes = keyAt(i);
            if (kRes.isErr()) {
                return SynopResult.err(kRes.error());
            }
            result.add(kRes.unwrap());
        }
        return SynopResult.ok(List.copyOf(result));
    }

    public SynopResult<Tensor> getTensor(String name) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = name == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(name, StandardCharsets.UTF_8);
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeIo.SYNOP_IO_BUNDLE_GET_TENSOR.invokeExact(
                    rawHandle(), nameSeg, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
