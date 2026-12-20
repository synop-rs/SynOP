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
 * RAII wrapper over an opaque 8-byte Rust {@code SynopRowwiseParallelLinearHandle}.
 */
public final class RowwiseParallelLinear implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private RowwiseParallelLinear(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<RowwiseParallelLinear> fromFullWeight(
            DeviceMesh mesh,
            String tpDimName,
            float[] wFull,
            int outFeatures,
            int inFeatures,
            boolean sequenceParallelOutput) {
        MemorySegment meshHandle = mesh == null ? MemorySegment.NULL : mesh.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dimSeg = tpDimName == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(tpDimName, StandardCharsets.UTF_8);
            MemorySegment wSeg = wFull == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, wFull);
            long wLen = wFull == null ? 0L : wFull.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_ROWWISE_LINEAR_FROM_FULL_WEIGHT.invokeExact(
                    meshHandle, dimSeg, wSeg, wLen, outFeatures, inFeatures, sequenceParallelOutput, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RowwiseParallelLinear(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeDist.SYNOP_DIST_ROWWISE_LINEAR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> inFeaturesLocal() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeDist.SYNOP_DIST_ROWWISE_LINEAR_IN_FEATURES_LOCAL.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<List<DistTensor>> forward(List<DistTensor> shardedInputs) {
        if (shardedInputs == null) {
            return forwardHandles(null);
        }
        MemorySegment[] raw = new MemorySegment[shardedInputs.size()];
        for (int i = 0; i < shardedInputs.size(); i++) {
            DistTensor t = shardedInputs.get(i);
            raw[i] = t == null ? MemorySegment.NULL : t.rawHandle();
        }
        return forwardHandles(raw);
    }

    public SynopResult<List<DistTensor>> forwardTensors(Tensor[] shardedInputs) {
        if (shardedInputs == null) {
            return forwardHandles(null);
        }
        MemorySegment[] raw = new MemorySegment[shardedInputs.length];
        for (int i = 0; i < shardedInputs.length; i++) {
            raw[i] = shardedInputs[i] == null ? MemorySegment.NULL : shardedInputs[i].rawHandle();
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
            int status = (int) NativeDist.SYNOP_DIST_ROWWISE_LINEAR_FORWARD.invokeExact(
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
