package rs.synop.audio;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeAudio;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopAudioGriffinLimVocoderHandle}.
 */
public final class GriffinLimVocoder implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GriffinLimVocoder(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GriffinLimVocoder> create(
            int nFft, int hopLength, int nIter, float momentum) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_GRIFFIN_LIM_VOCODER_NEW.invokeExact(
                    nFft, hopLength, nIter, momentum, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GriffinLimVocoder(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAudio.SYNOP_AUDIO_GRIFFIN_LIM_VOCODER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<float[]> synthesize(float[] magnitude, int nFrames, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment mSeg = magnitude == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, magnitude);
            long mLen = magnitude == null ? 0L : magnitude.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_GRIFFIN_LIM_VOCODER_SYNTHESIZE.invokeExact(
                    handle.get(), mSeg, mLen, nFrames, seed, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_GRIFFIN_LIM_VOCODER_SYNTHESIZE.invokeExact(
                    handle.get(), mSeg, mLen, nFrames, seed, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
