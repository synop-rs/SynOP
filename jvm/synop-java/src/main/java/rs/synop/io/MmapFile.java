package rs.synop.io;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeIo;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopMmapFileHandle}.
 */
public final class MmapFile implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private MmapFile(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<MmapFile> open(Path path) {
        return open(path == null ? null : path.toString());
    }

    public static SynopResult<MmapFile> open(String path) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pathSeg = path == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(path, StandardCharsets.UTF_8);
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeIo.SYNOP_IO_MMAP_OPEN.invokeExact(pathSeg, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MmapFile(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeIo.SYNOP_IO_MMAP_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> length() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeIo.SYNOP_IO_MMAP_LEN.invokeExact(rawHandle(), outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLen.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Boolean> isEmpty() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outEmpty = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeIo.SYNOP_IO_MMAP_IS_EMPTY.invokeExact(rawHandle(), outEmpty);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outEmpty.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Reads up to {@code length} bytes starting at {@code offset} ({@code -1L} reads through EOF). */
    public SynopResult<byte[]> readBytes(long offset, long length) {
        if (offset < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "offset must be non-negative: " + offset);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outReadLen = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeIo.SYNOP_IO_MMAP_READ_BYTES.invokeExact(
                    rawHandle(), offset, length, MemorySegment.NULL, 0L, outReadLen);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long readLen = outReadLen.get(ValueLayout.JAVA_LONG, 0L);
            if (readLen == 0L) {
                return SynopResult.ok(new byte[0]);
            }
            if (readLen > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "mmap read length overflow: " + readLen);
            }
            MemorySegment buf = arena.allocate(readLen);
            int status = (int) NativeIo.SYNOP_IO_MMAP_READ_BYTES.invokeExact(
                    rawHandle(), offset, length, buf, readLen, outReadLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.toArray(ValueLayout.JAVA_BYTE));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Reads the entire mapped file from byte 0 through EOF. */
    public SynopResult<byte[]> readAllBytes() {
        return readBytes(0L, -1L);
    }
}
