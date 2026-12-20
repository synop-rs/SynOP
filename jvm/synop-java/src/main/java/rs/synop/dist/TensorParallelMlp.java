package rs.synop.dist;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeDist;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopTensorParallelMlpHandle}.
 */
public final class TensorParallelMlp implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private TensorParallelMlp(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<TensorParallelMlp> fromFullWeights(
            DeviceMesh mesh,
            String tpDimName,
            float[] w1Full,
            float[] w2Full,
            int hiddenDim,
            int ffnDim,
            boolean sequenceParallel) {
        MemorySegment meshHandle = mesh == null ? MemorySegment.NULL : mesh.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dimSeg = tpDimName == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(tpDimName, StandardCharsets.UTF_8);
            MemorySegment w1Seg = w1Full == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, w1Full);
            long w1Len = w1Full == null ? 0L : w1Full.length;
            MemorySegment w2Seg = w2Full == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, w2Full);
            long w2Len = w2Full == null ? 0L : w2Full.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_TP_MLP_FROM_FULL_WEIGHTS.invokeExact(
                    meshHandle,
                    dimSeg,
                    w1Seg,
                    w1Len,
                    w2Seg,
                    w2Len,
                    hiddenDim,
                    ffnDim,
                    sequenceParallel,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TensorParallelMlp(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeDist.SYNOP_DIST_TP_MLP_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<List<DistTensor>> forward(Tensor[] inputs) {
        if (inputs == null) {
            return forwardHandles(null);
        }
        MemorySegment[] raw = new MemorySegment[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            raw[i] = inputs[i] == null ? MemorySegment.NULL : inputs[i].rawHandle();
        }
        return forwardHandles(raw);
    }

    public SynopResult<List<DistTensor>> forward(List<Tensor> inputs) {
        return forward(inputs == null ? null : inputs.toArray(Tensor[]::new));
    }

    public SynopResult<List<DistTensor>> forwardDist(List<DistTensor> inputs) {
        if (inputs == null) {
            return forwardHandles(null);
        }
        MemorySegment[] raw = new MemorySegment[inputs.size()];
        for (int i = 0; i < inputs.size(); i++) {
            DistTensor t = inputs.get(i);
            raw[i] = t == null ? MemorySegment.NULL : t.rawHandle();
        }
        return forwardHandles(raw);
    }

    private SynopResult<List<DistTensor>> forwardHandles(MemorySegment[] inputHandles) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment inSeg;
            MemorySegment outSeg;
            long count;
            if (inputHandles == null) {
                inSeg = MemorySegment.NULL;
                outSeg = MemorySegment.NULL;
                count = 1L;
            } else {
                count = inputHandles.length;
                inSeg = count == 0L ? MemorySegment.NULL : arena.allocate(ValueLayout.ADDRESS, count);
                outSeg = count == 0L ? MemorySegment.NULL : arena.allocate(ValueLayout.ADDRESS, count);
                for (int i = 0; i < inputHandles.length; i++) {
                    inSeg.setAtIndex(ValueLayout.ADDRESS, i, inputHandles[i]);
                }
            }
            int status = (int) NativeDist.SYNOP_DIST_TP_MLP_FORWARD.invokeExact(
                    rawHandle(), inSeg, count, outSeg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int n = Math.toIntExact(count);
            List<DistTensor> outputs = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                outputs.add(new DistTensor(outSeg.getAtIndex(ValueLayout.ADDRESS, i)));
            }
            return SynopResult.ok(outputs);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
