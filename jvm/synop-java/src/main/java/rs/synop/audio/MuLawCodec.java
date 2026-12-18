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
 * RAII wrapper over {@code SynopAudioMuLawCodecHandle}.
 */
public final class MuLawCodec implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private MuLawCodec(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<MuLawCodec> create(int quantizationChannels) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_MU_LAW_CODEC_NEW.invokeExact(
                    quantizationChannels, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MuLawCodec(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAudio.SYNOP_AUDIO_MU_LAW_CODEC_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<int[]> encode(float[] signal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sSeg = signal == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, signal);
            long sLen = signal == null ? 0L : signal.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_MU_LAW_CODEC_ENCODE.invokeExact(
                    handle.get(), sSeg, sLen, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new int[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_INT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_MU_LAW_CODEC_ENCODE.invokeExact(
                    handle.get(), sSeg, sLen, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<float[]> decode(int[] codes) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cSeg = codes == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, codes);
            long cLen = codes == null ? 0L : codes.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_MU_LAW_CODEC_DECODE.invokeExact(
                    handle.get(), cSeg, cLen, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_MU_LAW_CODEC_DECODE.invokeExact(
                    handle.get(), cSeg, cLen, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
