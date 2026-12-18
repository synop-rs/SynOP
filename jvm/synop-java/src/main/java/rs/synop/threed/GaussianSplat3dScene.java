package rs.synop.threed;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeThreeD;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.threed.ThreeDOutputs.DensifyPruneStats;
import rs.synop.threed.ThreeDOutputs.SceneRenderOutput;

/**
 * RAII wrapper over {@code SynopGaussianSplat3dSceneHandle}.
 */
public final class GaussianSplat3dScene implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GaussianSplat3dScene(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GaussianSplat3dScene> create(int numGaussians, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_GS3D_SCENE_NEW.invokeExact(
                    numGaussians, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GaussianSplat3dScene(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeThreeD.SYNOP_3D_GS3D_SCENE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> numGaussians() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeThreeD.SYNOP_3D_GS3D_SCENE_NUM_GAUSSIANS.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<SceneRenderOutput> renderCamera(CameraIntrinsics cam, float[] bgRgb) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment camSeg = cam == null ? MemorySegment.NULL : cam.toNative(arena);
            MemorySegment bgSeg = bgRgb == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, bgRgb);
            MemorySegment outImg = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outTr = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outProj = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_GS3D_SCENE_RENDER_CAMERA.invokeExact(
                    handle.get(), camSeg, bgSeg, outImg, outTr, outProj);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SceneRenderOutput(
                    ThreeDTensorBridge.wrap(outImg.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outTr.get(ValueLayout.ADDRESS, 0L)),
                    new ProjectedSplatSet(outProj.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<DensifyPruneStats> densifyAndPrune(
            float[] gradNorms, float gradThreshold, float minOpacity) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment gSeg = gradNorms == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, gradNorms);
            long len = gradNorms == null ? 0L : gradNorms.length;
            MemorySegment outAdded = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outPruned = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeThreeD.SYNOP_3D_GS3D_SCENE_DENSIFY_AND_PRUNE.invokeExact(
                    handle.get(), gSeg, len, gradThreshold, minOpacity, outAdded, outPruned);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DensifyPruneStats(
                    outAdded.get(ValueLayout.JAVA_LONG, 0L),
                    outPruned.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
