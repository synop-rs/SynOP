package rs.synop.io;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeIo;
import rs.synop.nativeabi.NativeTensor;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopGgufFileHandle}.
 */
public final class GgufFile implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GgufFile(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GgufFile> parse(byte[] data) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dataSeg = data == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_BYTE, data);
            long len = data == null ? 1L : data.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeIo.SYNOP_IO_GGUF_FILE_PARSE.invokeExact(
                    dataSeg, len, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GgufFile(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<GgufFile> load(Path path) {
        return load(path == null ? null : path.toString());
    }

    public static SynopResult<GgufFile> load(String path) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pathSeg = path == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(path, StandardCharsets.UTF_8);
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeIo.SYNOP_IO_GGUF_FILE_LOAD.invokeExact(pathSeg, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GgufFile(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeIo.SYNOP_IO_GGUF_FILE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> version() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outVer = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeIo.SYNOP_IO_GGUF_FILE_VERSION.invokeExact(rawHandle(), outVer);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outVer.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> dataSectionOffset() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outOff = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeIo.SYNOP_IO_GGUF_FILE_DATA_SECTION_OFFSET.invokeExact(
                    rawHandle(), outOff);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outOff.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> tensorCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeIo.SYNOP_IO_GGUF_FILE_TENSOR_COUNT.invokeExact(
                    rawHandle(), outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outCount.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<GgufTensorInfo> tensorInfoAt(long index) {
        if (index < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "index must be non-negative: " + index);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeIo.GGUF_TENSOR_INFO_LAYOUT);
            int status = (int) NativeIo.SYNOP_IO_GGUF_FILE_TENSOR_INFO_AT.invokeExact(
                    rawHandle(), index, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int rank = (int) NativeIo.VH_GGUF_RANK.get(out, 0L);
            int copyRank = Math.min(Math.max(rank, 0), 8);
            long[] dims = new long[copyRank];
            for (int i = 0; i < copyRank; i++) {
                dims[i] = (long) NativeIo.VH_GGUF_DIMS_ELEM.get(out, 0L, (long) i);
            }
            return SynopResult.ok(new GgufTensorInfo(
                    dims,
                    (long) NativeIo.VH_GGUF_OFFSET.get(out, 0L),
                    (long) NativeIo.VH_GGUF_BYTE_LEN.get(out, 0L),
                    rank,
                    (int) NativeIo.VH_GGUF_GGML_TYPE.get(out, 0L),
                    ((byte) NativeIo.VH_GGUF_HAS_STORAGE_FORMAT.get(out, 0L)) != 0,
                    NativeTensor.readFixedCString(out, NativeIo.OFF_GGUF_NAME, 128L),
                    NativeTensor.readFixedCString(out, NativeIo.OFF_GGUF_STORAGE_FORMAT, 64L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<byte[]> tensorBytes(String name) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = name == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(name, StandardCharsets.UTF_8);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeIo.SYNOP_IO_GGUF_FILE_TENSOR_BYTES.invokeExact(
                    rawHandle(), nameSeg, MemorySegment.NULL, 0L, outLen);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new byte[0]);
            }
            if (len > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "GGUF tensor byte size overflow: " + len);
            }
            MemorySegment buf = arena.allocate(len);
            int status = (int) NativeIo.SYNOP_IO_GGUF_FILE_TENSOR_BYTES.invokeExact(
                    rawHandle(), nameSeg, buf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.toArray(ValueLayout.JAVA_BYTE));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
