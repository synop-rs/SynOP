package rs.synop.graph;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeGraph;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopTieredJitEngineHandle}
 * (4-tier adaptive JIT execution engine).
 */
public final class TieredJitEngine implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private TieredJitEngine(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /**
     * Creates a 4-tier adaptive JIT engine for {@code graph}. Passing {@code 0} for thresholds
     * uses native defaults ({@code tier1 = 2}, {@code tier2 = 8}).
     */
    public static SynopResult<TieredJitEngine> create(
            IrGraph graph,
            long tier1Threshold,
            long tier2Threshold) {
        MemorySegment graphHandle = graph == null ? MemorySegment.NULL : graph.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_TIERED_JIT_NEW.invokeExact(
                    graphHandle, tier1Threshold, tier2Threshold, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TieredJitEngine(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeGraph.SYNOP_TIERED_JIT_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> callCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeGraph.SYNOP_TIERED_JIT_CALL_COUNT.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> artifactCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_TIERED_JIT_ARTIFACT_COUNT.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /**
     * Executes one step of the tiered JIT engine and returns the flattened F32 outputs.
     *
     * @param outputCapacity maximum expected flattened output float count ({@code >= actual}).
     */
    public SynopResult<float[]> runF32(float[][] inputs, int outputCapacity) {
        if (outputCapacity < 0) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "outputCapacity must be non-negative: " + outputCapacity);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ptrsSeg;
            MemorySegment lensSeg;
            long numInputs;
            if (inputs == null) {
                ptrsSeg = MemorySegment.NULL;
                lensSeg = MemorySegment.NULL;
                numInputs = 1L;
            } else {
                numInputs = inputs.length;
                ptrsSeg = numInputs == 0L ? MemorySegment.NULL : arena.allocate(ValueLayout.ADDRESS, numInputs);
                lensSeg = numInputs == 0L ? MemorySegment.NULL : arena.allocate(ValueLayout.JAVA_LONG, numInputs);
                for (int i = 0; i < inputs.length; i++) {
                    if (inputs[i] == null) {
                        ptrsSeg.setAtIndex(ValueLayout.ADDRESS, i, MemorySegment.NULL);
                        lensSeg.setAtIndex(ValueLayout.JAVA_LONG, i, 0L);
                    } else {
                        MemorySegment inBuf = arena.allocateFrom(ValueLayout.JAVA_FLOAT, inputs[i]);
                        ptrsSeg.setAtIndex(ValueLayout.ADDRESS, i, inBuf);
                        lensSeg.setAtIndex(ValueLayout.JAVA_LONG, i, (long) inputs[i].length);
                    }
                }
            }
            MemorySegment outBuf = outputCapacity == 0
                    ? MemorySegment.NULL
                    : arena.allocate(ValueLayout.JAVA_FLOAT, outputCapacity);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeGraph.SYNOP_TIERED_JIT_RUN_F32.invokeExact(
                    rawHandle(), ptrsSeg, lensSeg, numInputs, outBuf, (long) outputCapacity, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int actualLen = Math.toIntExact(outLen.get(ValueLayout.JAVA_LONG, 0L));
            if (outputCapacity == 0) {
                return SynopResult.ok(new float[0]);
            }
            float[] full = outBuf.toArray(ValueLayout.JAVA_FLOAT);
            return SynopResult.ok(actualLen == full.length ? full : Arrays.copyOf(full, actualLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /**
     * Executes one step without copying output floats ({@code out_buf = NULL, out_cap = 0})
     * and returns the total output float count.
     */
    public SynopResult<Long> runF32ProbeLength(float[][] inputs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ptrsSeg;
            MemorySegment lensSeg;
            long numInputs;
            if (inputs == null) {
                ptrsSeg = MemorySegment.NULL;
                lensSeg = MemorySegment.NULL;
                numInputs = 1L;
            } else {
                numInputs = inputs.length;
                ptrsSeg = numInputs == 0L ? MemorySegment.NULL : arena.allocate(ValueLayout.ADDRESS, numInputs);
                lensSeg = numInputs == 0L ? MemorySegment.NULL : arena.allocate(ValueLayout.JAVA_LONG, numInputs);
                for (int i = 0; i < inputs.length; i++) {
                    if (inputs[i] == null) {
                        ptrsSeg.setAtIndex(ValueLayout.ADDRESS, i, MemorySegment.NULL);
                        lensSeg.setAtIndex(ValueLayout.JAVA_LONG, i, 0L);
                    } else {
                        MemorySegment inBuf = arena.allocateFrom(ValueLayout.JAVA_FLOAT, inputs[i]);
                        ptrsSeg.setAtIndex(ValueLayout.ADDRESS, i, inBuf);
                        lensSeg.setAtIndex(ValueLayout.JAVA_LONG, i, (long) inputs[i].length);
                    }
                }
            }
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeGraph.SYNOP_TIERED_JIT_RUN_F32.invokeExact(
                    rawHandle(), ptrsSeg, lensSeg, numInputs, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLen.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
