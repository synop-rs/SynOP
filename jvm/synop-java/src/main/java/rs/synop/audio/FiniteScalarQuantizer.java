package rs.synop.audio;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAudio;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopAudioFsqHandle} (Finite Scalar Quantizer).
 */
public final class FiniteScalarQuantizer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private FiniteScalarQuantizer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<FiniteScalarQuantizer> create(int[] levels) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment lSeg = levels == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, levels);
            long numLevels = levels == null ? 0L : levels.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_FSQ_NEW.invokeExact(lSeg, numLevels, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FiniteScalarQuantizer(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAudio.SYNOP_AUDIO_FSQ_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> codebookSize() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_FSQ_CODEBOOK_SIZE.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<FsqQuantizeOutput> quantize(Tensor z) {
        long estTokens = 1L;
        if (z != null) {
            SynopResult<long[]> shapeRes = z.shape();
            if (shapeRes.isOk()) {
                long[] s = shapeRes.unwrap();
                if (s.length >= 2) {
                    estTokens = 1L;
                    for (int i = 0; i < s.length - 1; i++) {
                        estTokens *= s[i];
                    }
                } else if (s.length == 1) {
                    estTokens = s[0];
                }
            }
        }
        long codesCap = Math.max(1L, estTokens);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outQuant = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outCodes = arena.allocate(ValueLayout.JAVA_INT, codesCap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_FSQ_QUANTIZE.invokeExact(
                    handle.get(),
                    AudioTensorBridge.unwrap(z),
                    outQuant,
                    outCodes,
                    codesCap,
                    outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int len = (int) outLen.get(ValueLayout.JAVA_LONG, 0L);
            int[] all = outCodes.toArray(ValueLayout.JAVA_INT);
            int[] trimmed = len == all.length ? all : Arrays.copyOf(all, len);
            return SynopResult.ok(new FsqQuantizeOutput(
                    AudioTensorBridge.wrap(outQuant.get(ValueLayout.ADDRESS, 0L)),
                    trimmed));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> decodeCodes(int[] codes) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cSeg = codes == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, codes);
            long len = codes == null ? 0L : codes.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_FSQ_DECODE_CODES.invokeExact(
                    handle.get(), cSeg, len, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(AudioTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
