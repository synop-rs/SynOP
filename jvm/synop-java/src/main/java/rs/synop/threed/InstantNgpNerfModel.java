package rs.synop.threed;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeThreeD;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.threed.ThreeDOutputs.NerfQueryPointsOutput;
import rs.synop.threed.ThreeDOutputs.NerfRaysRenderOutput;

/**
 * RAII wrapper over {@code SynopInstantNgpNerfModelHandle}.
 */
public final class InstantNgpNerfModel implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private InstantNgpNerfModel(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<InstantNgpNerfModel> create(
            HashGridConfig cfg, int hiddenDim, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toNative(arena);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_NERF_MODEL_NEW.invokeExact(
                    cfgSeg, hiddenDim, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new InstantNgpNerfModel(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeThreeD.SYNOP_3D_NERF_MODEL_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<NerfQueryPointsOutput> queryPoints(Tensor coords) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cPtr = ThreeDTensorBridge.unwrap(coords);
            MemorySegment outNum = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeThreeD.SYNOP_3D_NERF_MODEL_QUERY_POINTS.invokeExact(
                    handle.get(), cPtr, MemorySegment.NULL, 0L, MemorySegment.NULL, 0L, outNum);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long n = outNum.get(ValueLayout.JAVA_LONG, 0L);
            if (n == 0L) {
                return SynopResult.ok(new NerfQueryPointsOutput(new float[0], new float[0]));
            }
            MemorySegment sigBuf = arena.allocate(ValueLayout.JAVA_FLOAT, n);
            MemorySegment rgbBuf = arena.allocate(ValueLayout.JAVA_FLOAT, n * 3L);
            status = (int) NativeThreeD.SYNOP_3D_NERF_MODEL_QUERY_POINTS.invokeExact(
                    handle.get(), cPtr, sigBuf, n, rgbBuf, n * 3L, outNum);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NerfQueryPointsOutput(
                    sigBuf.toArray(ValueLayout.JAVA_FLOAT),
                    rgbBuf.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<NerfRaysRenderOutput> renderRays(
            Tensor coords,
            float[] deltas,
            float[] zVals,
            int nRays,
            int nSamples,
            float[] bgRgb) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dSeg = deltas == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, deltas);
            MemorySegment zSeg = zVals == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, zVals);
            MemorySegment bgSeg = bgRgb == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, bgRgb);
            MemorySegment outRgb = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDepth = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outAcc = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_NERF_MODEL_RENDER_RAYS.invokeExact(
                    handle.get(),
                    ThreeDTensorBridge.unwrap(coords),
                    dSeg,
                    zSeg,
                    nRays,
                    nSamples,
                    bgSeg,
                    outRgb,
                    outDepth,
                    outAcc);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NerfRaysRenderOutput(
                    ThreeDTensorBridge.wrap(outRgb.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outDepth.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outAcc.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
