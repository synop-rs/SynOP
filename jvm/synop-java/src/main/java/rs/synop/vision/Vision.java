package rs.synop.vision;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeVision;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Idiomatic Java 23 facade for SynOP Layer 3 Vision Ecosystem
 * ({@code synop_c_vision.h}, 67 symbols, 2 PODs).
 */
public final class Vision {
    private Vision() {}

    // =========================================================================
    // 1. Spatial, Detection & Window Ops (14 functions)
    // =========================================================================

    public static SynopResult<Tensor> roiAlign2d(
            Tensor feat,
            Tensor rois,
            int pooledH,
            int pooledW,
            float spatialScale,
            int samplingRatio,
            boolean aligned) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_ROI_ALIGN_2D.invokeExact(
                    VisionTensorBridge.unwrap(feat),
                    VisionTensorBridge.unwrap(rois),
                    pooledH,
                    pooledW,
                    spatialScale,
                    samplingRatio,
                    aligned,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> gridSample2d(
            Tensor input,
            Tensor grid,
            boolean nearest,
            int paddingMode,
            boolean alignCorners) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_GRID_SAMPLE_2D.invokeExact(
                    VisionTensorBridge.unwrap(input),
                    VisionTensorBridge.unwrap(grid),
                    nearest,
                    paddingMode,
                    alignCorners,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> boxIouMatrix(VisionBox4[] boxes1, VisionBox4[] boxes2) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment b1 = VisionBox4.toNativeArray(arena, boxes1);
            MemorySegment b2 = VisionBox4.toNativeArray(arena, boxes2);
            long n1 = boxes1 == null ? 0L : boxes1.length;
            long n2 = boxes2 == null ? 0L : boxes2.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeVision.SYNOP_VISION_BOX_IOU_MATRIX.invokeExact(
                    b1, n1, b2, n2, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeVision.SYNOP_VISION_BOX_IOU_MATRIX.invokeExact(
                    b1, n1, b2, n2, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> boxIouMatrixTensor(Tensor boxes1, Tensor boxes2) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_BOX_IOU_MATRIX_TENSOR.invokeExact(
                    VisionTensorBridge.unwrap(boxes1),
                    VisionTensorBridge.unwrap(boxes2),
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<int[]> nms2d(VisionBox4[] boxes, float[] scores, float iouThreshold) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bSeg = VisionBox4.toNativeArray(arena, boxes);
            MemorySegment sSeg = scores == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, scores);
            long count = boxes == null ? 0L : boxes.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeVision.SYNOP_VISION_NMS_2D.invokeExact(
                    bSeg, sSeg, count, iouThreshold, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new int[0]);
            }
            MemorySegment outKeep = arena.allocate(ValueLayout.JAVA_INT, len);
            status = (int) NativeVision.SYNOP_VISION_NMS_2D.invokeExact(
                    bSeg, sSeg, count, iouThreshold, outKeep, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outKeep.toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> giouLossBoxes(VisionBox4[] pred, VisionBox4[] target) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pSeg = VisionBox4.toNativeArray(arena, pred);
            MemorySegment tSeg = VisionBox4.toNativeArray(arena, target);
            long count = pred == null ? 0L : pred.length;
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeVision.SYNOP_VISION_GIOU_LOSS_BOXES.invokeExact(
                    pSeg, tSeg, count, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> windowPartition2dTensor(Tensor x, int windowSize) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_WINDOW_PARTITION_2D_TENSOR.invokeExact(
                    VisionTensorBridge.unwrap(x), windowSize, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> windowPartition2dFlat(
            float[] x, int batch, int height, int width, int channels, int windowSize) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xSeg = x == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, x);
            long xLen = x == null ? 0L : x.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeVision.SYNOP_VISION_WINDOW_PARTITION_2D_FLAT.invokeExact(
                    xSeg, xLen, batch, height, width, channels, windowSize,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeVision.SYNOP_VISION_WINDOW_PARTITION_2D_FLAT.invokeExact(
                    xSeg, xLen, batch, height, width, channels, windowSize,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> windowReverse2dTensor(
            Tensor windows, int batch, int height, int width, int channels, int windowSize) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_WINDOW_REVERSE_2D_TENSOR.invokeExact(
                    VisionTensorBridge.unwrap(windows), batch, height, width, channels, windowSize, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> windowReverse2dFlat(
            float[] windows, int batch, int height, int width, int channels, int windowSize) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment wSeg = windows == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, windows);
            long wLen = windows == null ? 0L : windows.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeVision.SYNOP_VISION_WINDOW_REVERSE_2D_FLAT.invokeExact(
                    wSeg, wLen, batch, height, width, channels, windowSize,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeVision.SYNOP_VISION_WINDOW_REVERSE_2D_FLAT.invokeExact(
                    wSeg, wLen, batch, height, width, channels, windowSize,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> cyclicShift2dTensor(Tensor x, int shiftH, int shiftW) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_CYCLIC_SHIFT_2D_TENSOR.invokeExact(
                    VisionTensorBridge.unwrap(x), shiftH, shiftW, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> cyclicShift2dFlat(
            float[] x, int batch, int height, int width, int channels, int shiftH, int shiftW) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xSeg = x == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, x);
            long xLen = x == null ? 0L : x.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeVision.SYNOP_VISION_CYCLIC_SHIFT_2D_FLAT.invokeExact(
                    xSeg, xLen, batch, height, width, channels, shiftH, shiftW,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeVision.SYNOP_VISION_CYCLIC_SHIFT_2D_FLAT.invokeExact(
                    xSeg, xLen, batch, height, width, channels, shiftH, shiftW,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> flipNchwTensor(Tensor x, boolean vertical) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_FLIP_NCHW_TENSOR.invokeExact(
                    VisionTensorBridge.unwrap(x), vertical, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> normalizeNchwTensor(Tensor x, float[] mean, float[] std) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment mSeg = mean == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, mean);
            MemorySegment sSeg = std == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, std);
            long channels = mean == null ? 0L : mean.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_NORMALIZE_NCHW_TENSOR.invokeExact(
                    VisionTensorBridge.unwrap(x), mSeg, sSeg, channels, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 2. VisionTransforms Static Ops (12 functions)
    // =========================================================================

    public static SynopResult<Tensor> horizontalFlipNchw(Tensor x) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_HORIZONTAL_FLIP_NCHW.invokeExact(
                    VisionTensorBridge.unwrap(x), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> verticalFlipNchw(Tensor x) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_VERTICAL_FLIP_NCHW.invokeExact(
                    VisionTensorBridge.unwrap(x), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> randomHorizontalFlipNchw(Tensor x, float p, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_RANDOM_HORIZONTAL_FLIP_NCHW.invokeExact(
                    VisionTensorBridge.unwrap(x), p, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> randomVerticalFlipNchw(Tensor x, float p, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_RANDOM_VERTICAL_FLIP_NCHW.invokeExact(
                    VisionTensorBridge.unwrap(x), p, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> padNchw(
            Tensor x,
            int padTop,
            int padBottom,
            int padLeft,
            int padRight,
            int padMode,
            float fill) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_PAD_NCHW.invokeExact(
                    VisionTensorBridge.unwrap(x),
                    padTop, padBottom, padLeft, padRight, padMode, fill, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> centerCropNchw(Tensor x, int outH, int outW) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_CENTER_CROP_NCHW.invokeExact(
                    VisionTensorBridge.unwrap(x), outH, outW, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> randomCropNchw(Tensor x, int outH, int outW, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_RANDOM_CROP_NCHW.invokeExact(
                    VisionTensorBridge.unwrap(x), outH, outW, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> randomResizedCropNchw(
            Tensor x, int outH, int outW, float scaleMin, float scaleMax, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_RANDOM_RESIZED_CROP_NCHW.invokeExact(
                    VisionTensorBridge.unwrap(x), outH, outW, scaleMin, scaleMax, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> colorJitterNchw(
            Tensor x, float brightness, float contrast, float saturation, float hue, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_COLOR_JITTER_NCHW.invokeExact(
                    VisionTensorBridge.unwrap(x), brightness, contrast, saturation, hue, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> randomErasingNchw(
            Tensor x, float p, float scaleMin, float scaleMax, float value, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_RANDOM_ERASING_NCHW.invokeExact(
                    VisionTensorBridge.unwrap(x), p, scaleMin, scaleMax, value, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> normalizeImageNchw(Tensor x, float[] mean, float[] std) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment mSeg = mean == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, mean);
            MemorySegment sSeg = std == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, std);
            long channels = mean == null ? 0L : mean.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_NORMALIZE_IMAGE_NCHW.invokeExact(
                    VisionTensorBridge.unwrap(x), mSeg, sSeg, channels, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<MixupCutmixResult> mixupCutmixBatch(
            Tensor images, int[] labels, int numClasses, boolean useCutmix, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment lblSeg = labels == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, labels);
            long numLabels = labels == null ? 0L : labels.length;
            MemorySegment outImg = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outLbl = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outLam = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeVision.SYNOP_VISION_MIXUP_CUTMIX_BATCH.invokeExact(
                    VisionTensorBridge.unwrap(images),
                    lblSeg,
                    numLabels,
                    numClasses,
                    useCutmix,
                    seed,
                    outImg,
                    outLbl,
                    outLam);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MixupCutmixResult(
                    VisionTensorBridge.wrap(outImg.get(ValueLayout.ADDRESS, 0L)),
                    VisionTensorBridge.wrap(outLbl.get(ValueLayout.ADDRESS, 0L)),
                    outLam.get(ValueLayout.JAVA_FLOAT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 5. Full 43-Symbol Layer Catalog (1 function)
    // =========================================================================

    public static SynopResult<VisionLayerCatalog> layerCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeVision.VISION_LAYER_CATALOG_LAYOUT);
            int status = (int) NativeVision.SYNOP_VISION_LAYER_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new VisionLayerCatalog(
                    (int) NativeVision.VH_CAT_PUB_USE_SYMBOL_COUNT.get(out, 0L),
                    (int) NativeVision.VH_CAT_BLOCK_COUNT.get(out, 0L),
                    (int) NativeVision.VH_CAT_REEXPORTED_NN_LAYER_COUNT.get(out, 0L),
                    (int) NativeVision.VH_CAT_OP_FN_COUNT.get(out, 0L),
                    (int) NativeVision.VH_CAT_ADAPTIVE_AVG_POOL2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_AVG_POOL2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_BATCH_NORM1D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_BATCH_NORM2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_CONV1D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_CONV2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_DROP_PATH_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_DROPOUT2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_GROUP_NORM_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_INSTANCE_NORM2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_LAYER_NORM_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_MAX_POOL2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_PAD2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_PIXEL_SHUFFLE_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_PIXEL_UNSHUFFLE_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_UPSAMPLE2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_CONVNEXT_BLOCK_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_FPN_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_LAYER_SCALE2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_MBCONV_BLOCK_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_PATCH_EMBED2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_SQUEEZE_EXCITE2D_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_SWIN_BLOCK_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_VIT_BLOCK_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_GRID_PADDING_MODE_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_PAD_MODE_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_VISION_PIPELINE_BYTES.get(out, 0L),
                    (int) NativeVision.VH_CAT_VISION_TRANSFORM_OP_BYTES.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
