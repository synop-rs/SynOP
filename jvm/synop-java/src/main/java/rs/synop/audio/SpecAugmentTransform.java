package rs.synop.audio;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAudio;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopAudioSpecAugmentTransformHandle}.
 */
public final class SpecAugmentTransform implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private SpecAugmentTransform(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<SpecAugmentTransform> create(
            int freqMaskParam,
            int numFreqMasks,
            int timeMaskParam,
            int numTimeMasks,
            float maskValue) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_SPEC_AUGMENT_TRANSFORM_NEW.invokeExact(
                    freqMaskParam, numFreqMasks, timeMaskParam, numTimeMasks, maskValue, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SpecAugmentTransform(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAudio.SYNOP_AUDIO_SPEC_AUGMENT_TRANSFORM_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Tensor> apply(Tensor spec, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_SPEC_AUGMENT_TRANSFORM_APPLY.invokeExact(
                    handle.get(), AudioTensorBridge.unwrap(spec), seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(AudioTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
