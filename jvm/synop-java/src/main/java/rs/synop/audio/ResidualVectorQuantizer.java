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
 * RAII wrapper over {@code SynopAudioRvqHandle} (Residual Vector Quantizer).
 */
public final class ResidualVectorQuantizer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ResidualVectorQuantizer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ResidualVectorQuantizer> create(
            int numQuantizers, int codebookSize, int dim, float emaDecay, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_RVQ_NEW.invokeExact(
                    numQuantizers, codebookSize, dim, emaDecay, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ResidualVectorQuantizer(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAudio.SYNOP_AUDIO_RVQ_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> numQuantizers() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAudio.SYNOP_AUDIO_RVQ_NUM_QUANTIZERS.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RvqQuantizeOutput> quantize(Tensor x, boolean updateEma) {
        SynopResult<Integer> nqRes = numQuantizers();
        if (nqRes.isErr()) {
            return SynopResult.err(nqRes.error());
        }
        long estTokens = 1L;
        if (x != null) {
            SynopResult<long[]> shapeRes = x.shape();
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
        long codesCap = Math.max(1L, (long) nqRes.unwrap() * estTokens);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outQuant = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outCodes = arena.allocate(ValueLayout.JAVA_INT, codesCap);
            MemorySegment outNq = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outNt = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAudio.SYNOP_AUDIO_RVQ_QUANTIZE.invokeExact(
                    handle.get(),
                    AudioTensorBridge.unwrap(x),
                    updateEma,
                    outQuant,
                    outCodes,
                    codesCap,
                    outNq,
                    outNt,
                    outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int nq = outNq.get(ValueLayout.JAVA_INT, 0L);
            int nt = outNt.get(ValueLayout.JAVA_INT, 0L);
            int total = nq * nt;
            int[] all = outCodes.toArray(ValueLayout.JAVA_INT);
            int[] trimmed = total == all.length ? all : Arrays.copyOf(all, total);
            return SynopResult.ok(new RvqQuantizeOutput(
                    AudioTensorBridge.wrap(outQuant.get(ValueLayout.ADDRESS, 0L)),
                    trimmed,
                    nq,
                    nt,
                    outLoss.get(ValueLayout.JAVA_FLOAT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> decodeCodes(int[] codesFlat, int numQuantizers, int numTokens) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cSeg = codesFlat == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, codesFlat);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_RVQ_DECODE_CODES.invokeExact(
                    handle.get(), cSeg, numQuantizers, numTokens, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(AudioTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
