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
 * RAII wrapper over {@code SynopVisionConvNeXtBlockHandle}.
 */
public final class ConvNeXtBlock implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ConvNeXtBlock(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ConvNeXtBlock> create(
            int channels,
            int gridH,
            int gridW,
            int kernelSize,
            int mlpRatio,
            float layerScaleInit,
            long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_CONVNEXT_BLOCK_NEW.invokeExact(
                    channels, gridH, gridW, kernelSize, mlpRatio, layerScaleInit, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ConvNeXtBlock(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeVision.SYNOP_VISION_CONVNEXT_BLOCK_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Tensor> forward(Tensor x) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_CONVNEXT_BLOCK_FORWARD.invokeExact(
                    handle.get(), VisionTensorBridge.unwrap(x), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(VisionTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
