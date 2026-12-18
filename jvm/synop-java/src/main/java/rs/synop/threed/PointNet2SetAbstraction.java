package rs.synop.threed;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeThreeD;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.threed.ThreeDOutputs.PointNet2Output;

/**
 * RAII wrapper over {@code SynopPointNet2SetAbstractionHandle}.
 */
public final class PointNet2SetAbstraction implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private PointNet2SetAbstraction(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<PointNet2SetAbstraction> create(
            int numCentroids,
            float radius,
            int maxSamples,
            int coordDim,
            int inFeatDim,
            int hiddenDim,
            int outDim,
            long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_POINTNET2_NEW.invokeExact(
                    numCentroids, radius, maxSamples, coordDim, inFeatDim, hiddenDim, outDim, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PointNet2SetAbstraction(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeThreeD.SYNOP_3D_POINTNET2_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> numCentroids() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeThreeD.SYNOP_3D_POINTNET2_NUM_CENTROIDS.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<PointNet2Output> forward(Tensor coords, Tensor featuresOpt) {
        SynopResult<Long> ncRes = numCentroids();
        if (ncRes.isErr()) {
            return SynopResult.err(ncRes.error());
        }
        long cap = Math.max(1L, ncRes.unwrap());
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCc = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outPf = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outIdx = arena.allocate(ValueLayout.JAVA_INT, cap);
            MemorySegment outNum = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeThreeD.SYNOP_3D_POINTNET2_FORWARD.invokeExact(
                    handle.get(),
                    ThreeDTensorBridge.unwrap(coords),
                    ThreeDTensorBridge.unwrap(featuresOpt),
                    outCc,
                    outPf,
                    outIdx,
                    cap,
                    outNum);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int actual = (int) outNum.get(ValueLayout.JAVA_LONG, 0L);
            int[] all = outIdx.toArray(ValueLayout.JAVA_INT);
            int[] trimmed = actual == all.length ? all : Arrays.copyOf(all, actual);
            return SynopResult.ok(new PointNet2Output(
                    ThreeDTensorBridge.wrap(outCc.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outPf.get(ValueLayout.ADDRESS, 0L)),
                    trimmed));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
