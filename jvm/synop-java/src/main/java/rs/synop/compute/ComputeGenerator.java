package rs.synop.compute;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCompute;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopGeneratorHandle}
 * (deterministic Philox-4x32-10 RNG generator).
 */
public final class ComputeGenerator implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ComputeGenerator(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /** Creates a new deterministic Philox generator seeded with {@code seed}. */
    public static SynopResult<ComputeGenerator> create(long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_GENERATOR_NEW.invokeExact(seed, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ComputeGenerator(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns {@code true} while this handle owns a live native generator. */
    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    /** Returns the underlying native handle pointer, or {@link MemorySegment#NULL} if closed. */
    public MemorySegment rawHandle() {
        return handle.get();
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeCompute.SYNOP_GENERATOR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    /** Queries the generator's initial seed. */
    public SynopResult<Long> seed() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outSeed = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeCompute.SYNOP_GENERATOR_SEED.invokeExact(rawHandle(), outSeed);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outSeed.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Reseeds the generator in-place and resets its draw counter. */
    public SynopResult<Void> reseed(long seed) {
        try {
            int status = (int) NativeCompute.SYNOP_GENERATOR_RESEED.invokeExact(rawHandle(), seed);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Forks an independent child generator via cryptographic {@code fold_in(tag)}. */
    public SynopResult<ComputeGenerator> fork(long tag) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_GENERATOR_FORK.invokeExact(
                    rawHandle(), tag, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ComputeGenerator(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Draws a uniform {@code [0, 1)} F32 tensor of shape {@code dims}. */
    public SynopResult<Tensor> uniformF32(long[] dims) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dimsSeg = dims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long rank = dims == null ? 1L : dims.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_GENERATOR_UNIFORM_F32.invokeExact(
                    rawHandle(), dimsSeg, rank, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Draws a standard normal {@code N(0, 1)} F32 tensor of shape {@code dims}. */
    public SynopResult<Tensor> randnF32(long[] dims) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dimsSeg = dims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long rank = dims == null ? 1L : dims.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_GENERATOR_RANDN_F32.invokeExact(
                    rawHandle(), dimsSeg, rank, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Draws a Bernoulli {@code {0.0, 1.0}} F32 tensor from elementwise probabilities {@code probs}. */
    public SynopResult<Tensor> bernoulliF32(Tensor probs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCompute.SYNOP_GENERATOR_BERNOULLI_F32.invokeExact(
                    rawHandle(), TensorBridge.unwrap(probs), outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /**
     * Draws {@code numSamples} categorical indices per row from row-major {@code probs2d[rows, cols]}.
     */
    public SynopResult<int[]> multinomialRows(
            float[] probs2d,
            long rows,
            long cols,
            long numSamples,
            boolean replacement) {
        if (rows < 0L || cols < 0L || numSamples < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "multinomial dimensions must be non-negative");
        }
        long outCap;
        try {
            outCap = Math.multiplyExact(rows, numSamples);
        } catch (ArithmeticException e) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "rows * numSamples overflow");
        }
        if (outCap > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "multinomial output exceeds int range");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment probsSeg = probs2d == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, probs2d);
            long probsLen = probs2d == null ? 1L : probs2d.length;
            MemorySegment outIdx = arena.allocate(ValueLayout.JAVA_INT, Math.max(outCap, 1L));
            int status = (int) NativeCompute.SYNOP_GENERATOR_MULTINOMIAL_ROWS.invokeExact(
                    rawHandle(), probsSeg, probsLen, rows, cols, numSamples, replacement, outIdx, outCap);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int[] result = outCap == 0L
                    ? new int[0]
                    : outIdx.asSlice(0L, outCap * ValueLayout.JAVA_INT.byteSize()).toArray(ValueLayout.JAVA_INT);
            return SynopResult.ok(result);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
