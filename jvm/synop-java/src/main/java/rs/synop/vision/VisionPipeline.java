package rs.synop.vision;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeVision;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Composable vision augmentation pipeline wrapping {@code SynopVisionPipelineHandle}.
 */
public final class VisionPipeline implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private VisionPipeline(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<VisionPipeline> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new VisionPipeline(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeVision.SYNOP_VISION_PIPELINE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> numOps() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_NUM_OPS.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VisionPipeline> addHorizontalFlip() {
        try {
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_ADD_HORIZONTAL_FLIP.invokeExact(rawHandle());
            return status == SynopStatus.OK.code() ? SynopResult.ok(this) : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VisionPipeline> addVerticalFlip() {
        try {
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_ADD_VERTICAL_FLIP.invokeExact(rawHandle());
            return status == SynopStatus.OK.code() ? SynopResult.ok(this) : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VisionPipeline> addRandomHorizontalFlip(float p) {
        try {
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_ADD_RANDOM_HORIZONTAL_FLIP.invokeExact(
                    rawHandle(), p);
            return status == SynopStatus.OK.code() ? SynopResult.ok(this) : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VisionPipeline> addRandomVerticalFlip(float p) {
        try {
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_ADD_RANDOM_VERTICAL_FLIP.invokeExact(
                    rawHandle(), p);
            return status == SynopStatus.OK.code() ? SynopResult.ok(this) : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VisionPipeline> addCenterCrop(int outH, int outW) {
        try {
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_ADD_CENTER_CROP.invokeExact(
                    rawHandle(), outH, outW);
            return status == SynopStatus.OK.code() ? SynopResult.ok(this) : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VisionPipeline> addRandomCrop(int outH, int outW) {
        try {
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_ADD_RANDOM_CROP.invokeExact(
                    rawHandle(), outH, outW);
            return status == SynopStatus.OK.code() ? SynopResult.ok(this) : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VisionPipeline> addRandomResizedCrop(
            int outH, int outW, float scaleMin, float scaleMax) {
        try {
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_ADD_RANDOM_RESIZED_CROP.invokeExact(
                    rawHandle(), outH, outW, scaleMin, scaleMax);
            return status == SynopStatus.OK.code() ? SynopResult.ok(this) : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VisionPipeline> addColorJitter(
            float brightness, float contrast, float saturation, float hue) {
        try {
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_ADD_COLOR_JITTER.invokeExact(
                    rawHandle(), brightness, contrast, saturation, hue);
            return status == SynopStatus.OK.code() ? SynopResult.ok(this) : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VisionPipeline> addRandomErasing(
            float p, float scaleMin, float scaleMax, float value) {
        try {
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_ADD_RANDOM_ERASING.invokeExact(
                    rawHandle(), p, scaleMin, scaleMax, value);
            return status == SynopStatus.OK.code() ? SynopResult.ok(this) : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VisionPipeline> addPad(
            int padTop, int padBottom, int padLeft, int padRight, int padMode, float fill) {
        try {
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_ADD_PAD.invokeExact(
                    rawHandle(), padTop, padBottom, padLeft, padRight, padMode, fill);
            return status == SynopStatus.OK.code() ? SynopResult.ok(this) : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VisionPipeline> addNormalize(float[] mean, float[] std) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment mSeg = mean == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, mean);
            MemorySegment sSeg = std == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, std);
            long channels = mean == null ? 0L : mean.length;
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_ADD_NORMALIZE.invokeExact(
                    rawHandle(), mSeg, sSeg, channels);
            return status == SynopStatus.OK.code() ? SynopResult.ok(this) : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> apply(Tensor x, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_PIPELINE_APPLY.invokeExact(
                    rawHandle(), VisionTensorBridge.unwrap(x), seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
