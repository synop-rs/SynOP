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
 * RAII wrapper over {@code SynopAudioMfccFrontendHandle}.
 */
public final class MfccFrontend implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private MfccFrontend(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<MfccFrontend> speech16k() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_MFCC_FRONTEND_SPEECH_16K.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MfccFrontend(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAudio.SYNOP_AUDIO_MFCC_FRONTEND_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> outDim() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAudio.SYNOP_AUDIO_MFCC_FRONTEND_OUT_DIM.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> extract(float[] waveform) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment wSeg = waveform == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, waveform);
            long len = waveform == null ? 0L : waveform.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_MFCC_FRONTEND_EXTRACT.invokeExact(
                    handle.get(), wSeg, len, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(AudioTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
