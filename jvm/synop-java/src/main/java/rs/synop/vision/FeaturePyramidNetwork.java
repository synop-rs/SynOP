package rs.synop.vision;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeVision;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopVisionFpnHandle}.
 */
public final class FeaturePyramidNetwork implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private FeaturePyramidNetwork(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<FeaturePyramidNetwork> create(
            int[] inChannelsList, int outChannels, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment chSeg = inChannelsList == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, inChannelsList);
            long numLevels = inChannelsList == null ? 0L : inChannelsList.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeVision.SYNOP_VISION_FPN_NEW.invokeExact(
                    chSeg, numLevels, outChannels, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FeaturePyramidNetwork(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeVision.SYNOP_VISION_FPN_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<List<Tensor>> forwardPyramid(Tensor... features) {
        try (Arena arena = Arena.ofConfined()) {
            long numLevels = features == null ? 0L : features.length;
            MemorySegment inSeg = features == null
                    ? MemorySegment.NULL
                    : arena.allocate(ValueLayout.ADDRESS, numLevels);
            if (features != null) {
                for (int i = 0; i < features.length; i++) {
                    inSeg.setAtIndex(ValueLayout.ADDRESS, i, VisionTensorBridge.unwrap(features[i]));
                }
            }
            MemorySegment outSeg = arena.allocate(ValueLayout.ADDRESS, Math.max(1L, numLevels));
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeVision.SYNOP_VISION_FPN_FORWARD_PYRAMID.invokeExact(
                    handle.get(), inSeg, numLevels, outSeg, numLevels, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int count = (int) outCount.get(ValueLayout.JAVA_LONG, 0L);
            List<Tensor> result = new ArrayList<>(count);
            for (int i = 0; i < count; i++) {
                result.add(VisionTensorBridge.wrap(outSeg.getAtIndex(ValueLayout.ADDRESS, i)));
            }
            return SynopResult.ok(result);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
