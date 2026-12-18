package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopOptimizerStateDictHandle}.
 */
public final class OptimizerStateDict implements AutoCloseable {
    /** Shape + dense float32 values stored under a key in an {@link OptimizerStateDict}. */
    public record StateTensor(long[] dims, float[] values) {}

    private final AtomicReference<MemorySegment> handle;

    OptimizerStateDict(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<OptimizerStateDict> create(String optimizerType, int stepCount) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment typeSeg = optimizerType == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(optimizerType, StandardCharsets.UTF_8);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_STATE_DICT_NEW.invokeExact(
                    typeSeg, stepCount, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new OptimizerStateDict(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAutograd.SYNOP_AUTOGRAD_STATE_DICT_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<String> optimizerType() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_STATE_DICT_OPTIMIZER_TYPE.invokeExact(
                    rawHandle(), MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok("");
            }
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_BYTE, len + 1L);
            status = (int) NativeAutograd.SYNOP_AUTOGRAD_STATE_DICT_OPTIMIZER_TYPE.invokeExact(
                    rawHandle(), buf, len + 1L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.getString(0L, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> stepCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_STATE_DICT_STEP_COUNT.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> tensorCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_STATE_DICT_TENSOR_COUNT.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> tensorKeyAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_STATE_DICT_TENSOR_KEY_AT.invokeExact(
                    rawHandle(), index, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok("");
            }
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_BYTE, len + 1L);
            status = (int) NativeAutograd.SYNOP_AUTOGRAD_STATE_DICT_TENSOR_KEY_AT.invokeExact(
                    rawHandle(), index, buf, len + 1L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.getString(0L, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> insertTensor(String key, long[] dims, float[] values) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment keySeg = key == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(key, StandardCharsets.UTF_8);
            long rank = dims == null ? 0L : dims.length;
            MemorySegment dimsSeg = rank == 0L
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long valuesLen = values == null ? 0L : values.length;
            MemorySegment valsSeg = valuesLen == 0L
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, values);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_STATE_DICT_INSERT_TENSOR.invokeExact(
                    rawHandle(), keySeg, dimsSeg, rank, valsSeg, valuesLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<StateTensor> getTensor(String key) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment keySeg = key == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(key, StandardCharsets.UTF_8);
            MemorySegment outRank = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outValuesLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_STATE_DICT_GET_TENSOR.invokeExact(
                    rawHandle(),
                    keySeg,
                    MemorySegment.NULL,
                    0L,
                    outRank,
                    MemorySegment.NULL,
                    0L,
                    outValuesLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long rank = outRank.get(ValueLayout.JAVA_LONG, 0L);
            long vlen = outValuesLen.get(ValueLayout.JAVA_LONG, 0L);
            MemorySegment dimsSeg = rank == 0L
                    ? MemorySegment.NULL
                    : arena.allocate(ValueLayout.JAVA_LONG, rank);
            MemorySegment valsSeg = vlen == 0L
                    ? MemorySegment.NULL
                    : arena.allocate(ValueLayout.JAVA_FLOAT, vlen);
            status = (int) NativeAutograd.SYNOP_AUTOGRAD_STATE_DICT_GET_TENSOR.invokeExact(
                    rawHandle(), keySeg, dimsSeg, rank, outRank, valsSeg, vlen, outValuesLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long[] dims = rank == 0L ? new long[0] : dimsSeg.toArray(ValueLayout.JAVA_LONG);
            float[] values = vlen == 0L ? new float[0] : valsSeg.toArray(ValueLayout.JAVA_FLOAT);
            return SynopResult.ok(new StateTensor(dims, values));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
