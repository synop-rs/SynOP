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
 * RAII wrapper over {@code SynopAudioTimeStretchTransformHandle}.
 */
public final class TimeStretchTransform implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private TimeStretchTransform(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<TimeStretchTransform> create(int hopLength) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_TIME_STRETCH_TRANSFORM_NEW.invokeExact(
                    hopLength, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TimeStretchTransform(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAudio.SYNOP_AUDIO_TIME_STRETCH_TRANSFORM_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<ComplexSpectrogram> stretch(
            double[] real, double[] imag, int nFrames, int nBins, float rate) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rSeg = real == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, real);
            MemorySegment iSeg = imag == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, imag);
            long specLen = real == null ? 0L : real.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outFrames = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAudio.SYNOP_AUDIO_TIME_STRETCH_TRANSFORM_STRETCH.invokeExact(
                    handle.get(), rSeg, iSeg, specLen, nFrames, nBins, rate,
                    MemorySegment.NULL, MemorySegment.NULL, 0L, outLen, outFrames);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new ComplexSpectrogram(
                        new double[0], new double[0], outFrames.get(ValueLayout.JAVA_INT, 0L), nBins));
            }
            MemorySegment outR = arena.allocate(ValueLayout.JAVA_DOUBLE, len);
            MemorySegment outI = arena.allocate(ValueLayout.JAVA_DOUBLE, len);
            status = (int) NativeAudio.SYNOP_AUDIO_TIME_STRETCH_TRANSFORM_STRETCH.invokeExact(
                    handle.get(), rSeg, iSeg, specLen, nFrames, nBins, rate,
                    outR, outI, len, outLen, outFrames);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ComplexSpectrogram(
                    outR.toArray(ValueLayout.JAVA_DOUBLE),
                    outI.toArray(ValueLayout.JAVA_DOUBLE),
                    outFrames.get(ValueLayout.JAVA_INT, 0L),
                    nBins));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
