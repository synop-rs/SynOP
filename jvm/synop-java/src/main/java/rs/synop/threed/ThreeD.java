package rs.synop.threed;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeThreeD;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.threed.ThreeDOutputs.NerfRenderGradsFlat;
import rs.synop.threed.ThreeDOutputs.NerfRenderGradsTensor;
import rs.synop.threed.ThreeDOutputs.NerfRenderOutputFlat;
import rs.synop.threed.ThreeDOutputs.NerfRenderOutputTensor;
import rs.synop.threed.ThreeDOutputs.RasterizeGradsFlat;
import rs.synop.threed.ThreeDOutputs.RasterizeGradsTensor;
import rs.synop.threed.ThreeDOutputs.RasterizeOutput;

/**
 * Idiomatic Java 23 facade for SynOP Layer 3 3D &amp; Neural Rendering Ecosystem
 * ({@code synop_c_three_d.h}, 36 symbols, 3 PODs).
 */
public final class ThreeD {
    private ThreeD() {}

    // =========================================================================
    // 2. 3D Gaussian Splatting (3DGS) Static Ops
    // =========================================================================

    public static SynopResult<ProjectedSplatSet> gaussianProjectSplats(
            float[] means3d,
            float[] logScales,
            float[] quatsWxyz,
            float[] shDc,
            float[] opacityLogits,
            int numGaussians,
            CameraIntrinsics cam) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment mSeg = means3d == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, means3d);
            MemorySegment sSeg = logScales == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, logScales);
            MemorySegment qSeg = quatsWxyz == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, quatsWxyz);
            MemorySegment cSeg = shDc == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, shDc);
            MemorySegment oSeg = opacityLogits == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, opacityLogits);
            MemorySegment camSeg = cam == null ? MemorySegment.NULL : cam.toNative(arena);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_GAUSSIAN_PROJECT_SPLATS.invokeExact(
                    mSeg, sSeg, qSeg, cSeg, oSeg, (long) numGaussians, camSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ProjectedSplatSet(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<RasterizeOutput> gaussianSplatRasterizeFwd(
            Tensor means2d,
            Tensor conics,
            Tensor colors,
            Tensor opacities,
            int height,
            int width,
            float[] bgRgb) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bgSeg = bgRgb == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, bgRgb);
            MemorySegment outImg = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outTr = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_GAUSSIAN_SPLAT_RASTERIZE_FWD.invokeExact(
                    ThreeDTensorBridge.unwrap(means2d),
                    ThreeDTensorBridge.unwrap(conics),
                    ThreeDTensorBridge.unwrap(colors),
                    ThreeDTensorBridge.unwrap(opacities),
                    height,
                    width,
                    bgSeg,
                    outImg,
                    outTr);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RasterizeOutput(
                    ThreeDTensorBridge.wrap(outImg.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outTr.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<RasterizeGradsTensor> gaussianSplatRasterizeBwdTensor(
            Tensor dImg,
            Tensor means2d,
            Tensor conics,
            Tensor colors,
            Tensor opacities,
            int height,
            int width,
            float[] bgRgb) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bgSeg = bgRgb == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, bgRgb);
            MemorySegment outDm = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDc = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDcol = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDop = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_GAUSSIAN_SPLAT_RASTERIZE_BWD_TENSOR.invokeExact(
                    ThreeDTensorBridge.unwrap(dImg),
                    ThreeDTensorBridge.unwrap(means2d),
                    ThreeDTensorBridge.unwrap(conics),
                    ThreeDTensorBridge.unwrap(colors),
                    ThreeDTensorBridge.unwrap(opacities),
                    height,
                    width,
                    bgSeg,
                    outDm,
                    outDc,
                    outDcol,
                    outDop);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RasterizeGradsTensor(
                    ThreeDTensorBridge.wrap(outDm.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outDc.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outDcol.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outDop.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<RasterizeGradsFlat> gaussianSplatRasterizeBwdFlat(
            float[] dImg,
            float[] means2d,
            float[] conics,
            float[] colors,
            float[] opacities,
            int numSplats,
            int height,
            int width,
            float[] bgRgb) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment diSeg = dImg == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, dImg);
            MemorySegment mSeg = means2d == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, means2d);
            MemorySegment cSeg = conics == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, conics);
            MemorySegment colSeg = colors == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, colors);
            MemorySegment opSeg = opacities == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, opacities);
            MemorySegment bgSeg = bgRgb == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, bgRgb);
            long n = Math.max(0, numSplats);
            MemorySegment outDm = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, n * 2L));
            MemorySegment outDc = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, n * 3L));
            MemorySegment outDcol = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, n * 3L));
            MemorySegment outDop = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, n));
            int status = (int) NativeThreeD.SYNOP_3D_GAUSSIAN_SPLAT_RASTERIZE_BWD_FLAT.invokeExact(
                    diSeg, mSeg, cSeg, colSeg, opSeg, n, height, width, bgSeg,
                    outDm, outDc, outDcol, outDop);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            if (n == 0L) {
                return SynopResult.ok(new RasterizeGradsFlat(
                        new float[0], new float[0], new float[0], new float[0]));
            }
            return SynopResult.ok(new RasterizeGradsFlat(
                    outDm.toArray(ValueLayout.JAVA_FLOAT),
                    outDc.toArray(ValueLayout.JAVA_FLOAT),
                    outDcol.toArray(ValueLayout.JAVA_FLOAT),
                    outDop.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 3. Instant-NGP HashGrid & NeRF Volume Rendering Static Ops
    // =========================================================================

    public static SynopResult<Tensor> hashGridEncodeFwd(
            Tensor coords, Tensor table, HashGridConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toNative(arena);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_HASH_GRID_ENCODE_FWD.invokeExact(
                    ThreeDTensorBridge.unwrap(coords),
                    ThreeDTensorBridge.unwrap(table),
                    cfgSeg,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ThreeDTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> hashGridEncodeBwd(
            Tensor coords, Tensor dOut, HashGridConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toNative(arena);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_HASH_GRID_ENCODE_BWD.invokeExact(
                    ThreeDTensorBridge.unwrap(coords),
                    ThreeDTensorBridge.unwrap(dOut),
                    cfgSeg,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ThreeDTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<NerfRenderOutputTensor> nerfVolumeRenderFwdTensor(
            Tensor sigmas,
            Tensor rgbs,
            Tensor deltas,
            Tensor zVals,
            int nRays,
            int nSamples,
            float[] bgRgb) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bgSeg = bgRgb == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, bgRgb);
            MemorySegment outRgb = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDepth = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outAcc = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outW = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_NERF_VOLUME_RENDER_FWD_TENSOR.invokeExact(
                    ThreeDTensorBridge.unwrap(sigmas),
                    ThreeDTensorBridge.unwrap(rgbs),
                    ThreeDTensorBridge.unwrap(deltas),
                    ThreeDTensorBridge.unwrap(zVals),
                    nRays,
                    nSamples,
                    bgSeg,
                    outRgb,
                    outDepth,
                    outAcc,
                    outW);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NerfRenderOutputTensor(
                    ThreeDTensorBridge.wrap(outRgb.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outDepth.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outAcc.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outW.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<NerfRenderOutputFlat> nerfVolumeRenderFwdFlat(
            float[] sigmas,
            float[] rgbs,
            float[] deltas,
            float[] zVals,
            int nRays,
            int nSamples,
            float[] bgRgb) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sSeg = sigmas == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, sigmas);
            MemorySegment rSeg = rgbs == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, rgbs);
            MemorySegment dSeg = deltas == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, deltas);
            MemorySegment zSeg = zVals == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, zVals);
            MemorySegment bgSeg = bgRgb == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, bgRgb);
            long nr = Math.max(0, nRays);
            long total = nr * Math.max(0, nSamples);
            MemorySegment outRgb = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, nr * 3L));
            MemorySegment outDepth = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, nr));
            MemorySegment outAcc = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, nr));
            MemorySegment outW = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, total));
            int status = (int) NativeThreeD.SYNOP_3D_NERF_VOLUME_RENDER_FWD_FLAT.invokeExact(
                    sSeg, rSeg, dSeg, zSeg, nRays, nSamples, bgSeg,
                    outRgb, outDepth, outAcc, outW);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NerfRenderOutputFlat(
                    nr == 0L ? new float[0] : outRgb.toArray(ValueLayout.JAVA_FLOAT),
                    nr == 0L ? new float[0] : outDepth.toArray(ValueLayout.JAVA_FLOAT),
                    nr == 0L ? new float[0] : outAcc.toArray(ValueLayout.JAVA_FLOAT),
                    total == 0L ? new float[0] : outW.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<NerfRenderGradsFlat> nerfVolumeRenderBwdFlat(
            float[] dRgb,
            float[] sigmas,
            float[] rgbs,
            float[] deltas,
            int nRays,
            int nSamples,
            float[] bgRgb) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment drSeg = dRgb == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, dRgb);
            MemorySegment sSeg = sigmas == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, sigmas);
            MemorySegment rSeg = rgbs == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, rgbs);
            MemorySegment dSeg = deltas == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, deltas);
            MemorySegment bgSeg = bgRgb == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, bgRgb);
            long total = (long) Math.max(0, nRays) * Math.max(0, nSamples);
            MemorySegment outDs = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, total));
            MemorySegment outDr = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, total * 3L));
            int status = (int) NativeThreeD.SYNOP_3D_NERF_VOLUME_RENDER_BWD_FLAT.invokeExact(
                    drSeg, sSeg, rSeg, dSeg, nRays, nSamples, bgSeg, outDs, outDr);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NerfRenderGradsFlat(
                    total == 0L ? new float[0] : outDs.toArray(ValueLayout.JAVA_FLOAT),
                    total == 0L ? new float[0] : outDr.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<NerfRenderGradsTensor> nerfVolumeRenderBwdTensor(
            Tensor dRgb,
            Tensor sigmas,
            Tensor rgbs,
            Tensor deltas,
            int nRays,
            int nSamples,
            float[] bgRgb) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bgSeg = bgRgb == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, bgRgb);
            MemorySegment outDs = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outDr = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeThreeD.SYNOP_3D_NERF_VOLUME_RENDER_BWD_TENSOR.invokeExact(
                    ThreeDTensorBridge.unwrap(dRgb),
                    ThreeDTensorBridge.unwrap(sigmas),
                    ThreeDTensorBridge.unwrap(rgbs),
                    ThreeDTensorBridge.unwrap(deltas),
                    nRays,
                    nSamples,
                    bgSeg,
                    outDs,
                    outDr);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NerfRenderGradsTensor(
                    ThreeDTensorBridge.wrap(outDs.get(ValueLayout.ADDRESS, 0L)),
                    ThreeDTensorBridge.wrap(outDr.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 5. Full 13-Symbol 3D Catalog (1 function)
    // =========================================================================

    public static SynopResult<ThreeDCatalog> catalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeThreeD.THREE_D_CATALOG_LAYOUT);
            int status = (int) NativeThreeD.SYNOP_3D_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ThreeDCatalog(
                    (int) NativeThreeD.VH_CAT_PUB_USE_SYMBOL_COUNT.get(out, 0L),
                    (int) NativeThreeD.VH_CAT_OP_FN_COUNT.get(out, 0L),
                    (int) NativeThreeD.VH_CAT_STRUCT_COUNT.get(out, 0L),
                    (int) NativeThreeD.VH_CAT_CAMERA_INTRINSICS_BYTES.get(out, 0L),
                    (int) NativeThreeD.VH_CAT_HASH_GRID_CONFIG_BYTES.get(out, 0L),
                    (int) NativeThreeD.VH_CAT_PROJECTED_SPLAT_SET_BYTES.get(out, 0L),
                    (int) NativeThreeD.VH_CAT_GS3D_SCENE_BYTES.get(out, 0L),
                    (int) NativeThreeD.VH_CAT_NERF_MODEL_BYTES.get(out, 0L),
                    (int) NativeThreeD.VH_CAT_POINTNET2_BYTES.get(out, 0L),
                    (int) NativeThreeD.VH_CAT_DEFAULT_HASH_GRID_LEVELS.get(out, 0L),
                    (int) NativeThreeD.VH_CAT_DEFAULT_HASH_GRID_OUT_DIM.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
