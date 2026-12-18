package rs.synop.io;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeIo;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopGgufWriterHandle}.
 */
public final class GgufWriter implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GgufWriter(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GgufWriter> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeIo.SYNOP_IO_GGUF_WRITER_NEW.invokeExact(outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GgufWriter(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeIo.SYNOP_IO_GGUF_WRITER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> addMetaStr(String key, String value) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment keySeg = key == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(key, StandardCharsets.UTF_8);
            MemorySegment valSeg = value == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(value, StandardCharsets.UTF_8);
            int status = (int) NativeIo.SYNOP_IO_GGUF_WRITER_ADD_META_STR.invokeExact(
                    rawHandle(), keySeg, valSeg);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> addMetaU32(String key, int value) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment keySeg = key == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(key, StandardCharsets.UTF_8);
            int status = (int) NativeIo.SYNOP_IO_GGUF_WRITER_ADD_META_U32.invokeExact(
                    rawHandle(), keySeg, value);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> addMetaF32(String key, float value) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment keySeg = key == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(key, StandardCharsets.UTF_8);
            int status = (int) NativeIo.SYNOP_IO_GGUF_WRITER_ADD_META_F32.invokeExact(
                    rawHandle(), keySeg, value);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> addMetaBool(String key, boolean value) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment keySeg = key == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(key, StandardCharsets.UTF_8);
            int status = (int) NativeIo.SYNOP_IO_GGUF_WRITER_ADD_META_BOOL.invokeExact(
                    rawHandle(), keySeg, value);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> addDenseTensor(String name, Tensor tensor) {
        MemorySegment tensorPtr = tensor == null ? MemorySegment.NULL : tensor.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = name == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(name, StandardCharsets.UTF_8);
            int status = (int) NativeIo.SYNOP_IO_GGUF_WRITER_ADD_DENSE_TENSOR.invokeExact(
                    rawHandle(), nameSeg, tensorPtr);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<byte[]> finishBytes() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int probeStatus = (int) NativeIo.SYNOP_IO_GGUF_WRITER_FINISH_BYTES.invokeExact(
                    rawHandle(), MemorySegment.NULL, 0L, outLen);
            if (probeStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(probeStatus);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new byte[0]);
            }
            if (len > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "GGUF byte size overflow: " + len);
            }
            MemorySegment buf = arena.allocate(len);
            int status = (int) NativeIo.SYNOP_IO_GGUF_WRITER_FINISH_BYTES.invokeExact(
                    rawHandle(), buf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.toArray(ValueLayout.JAVA_BYTE));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> save(Path path) {
        return save(path == null ? null : path.toString());
    }

    public SynopResult<Void> save(String path) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pathSeg = path == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(path, StandardCharsets.UTF_8);
            int status = (int) NativeIo.SYNOP_IO_GGUF_WRITER_SAVE.invokeExact(
                    rawHandle(), pathSeg);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
