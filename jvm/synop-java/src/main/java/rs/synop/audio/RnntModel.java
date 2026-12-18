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
 * RAII wrapper over {@code SynopAudioRnntModelHandle}.
 */
public final class RnntModel implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private RnntModel(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<RnntModel> create(
            int dModel, int jointDim, int vocabSize, int blankId, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_RNNT_MODEL_NEW.invokeExact(
                    dModel, jointDim, vocabSize, blankId, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RnntModel(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAudio.SYNOP_AUDIO_RNNT_MODEL_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Tensor> forwardJoint(
            Tensor encFrames, int[] predTokens, int batch, int uLen) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pSeg = predTokens == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, predTokens);
            long pLen = predTokens == null ? 0L : predTokens.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_RNNT_MODEL_FORWARD_JOINT.invokeExact(
                    handle.get(), AudioTensorBridge.unwrap(encFrames), pSeg, pLen, batch, uLen, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(AudioTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<int[]> greedyDecode(Tensor encFrames, int maxSymbolsPerStep) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_RNNT_MODEL_GREEDY_DECODE.invokeExact(
                    handle.get(), AudioTensorBridge.unwrap(encFrames), maxSymbolsPerStep,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new int[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_INT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_RNNT_MODEL_GREEDY_DECODE.invokeExact(
                    handle.get(), AudioTensorBridge.unwrap(encFrames), maxSymbolsPerStep,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
