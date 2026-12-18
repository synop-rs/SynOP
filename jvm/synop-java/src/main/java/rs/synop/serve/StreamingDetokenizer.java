package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopServeDetokenizerHandle}.
 */
public final class StreamingDetokenizer implements AutoCloseable {
    private static final int DEFAULT_DELTA_CAP = 4096;

    private final AtomicReference<MemorySegment> handle;

    private StreamingDetokenizer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<StreamingDetokenizer> create(String[] vocab, int[] specialIds) {
        byte[][] bytes = null;
        if (vocab != null) {
            bytes = new byte[vocab.length][];
            for (int i = 0; i < vocab.length; i++) {
                bytes[i] = vocab[i] == null ? new byte[0] : vocab[i].getBytes(StandardCharsets.UTF_8);
            }
        }
        return createFromBytes(bytes, specialIds);
    }

    public static SynopResult<StreamingDetokenizer> createFromBytes(
            byte[][] vocabPieces, int[] specialIds) {
        try (Arena arena = Arena.ofConfined()) {
            long vocabCount = vocabPieces == null ? 0L : vocabPieces.length;
            MemorySegment ptrsSeg = MemorySegment.NULL;
            MemorySegment lensSeg = MemorySegment.NULL;
            if (vocabPieces != null && vocabPieces.length > 0) {
                ptrsSeg = arena.allocate(ValueLayout.ADDRESS, vocabPieces.length);
                lensSeg = arena.allocate(ValueLayout.JAVA_LONG, vocabPieces.length);
                for (int i = 0; i < vocabPieces.length; i++) {
                    byte[] piece = vocabPieces[i] == null ? new byte[0] : vocabPieces[i];
                    MemorySegment pSeg = piece.length == 0
                            ? arena.allocate(1L)
                            : arena.allocateFrom(ValueLayout.JAVA_BYTE, piece);
                    ptrsSeg.setAtIndex(ValueLayout.ADDRESS, i, pSeg);
                    lensSeg.setAtIndex(ValueLayout.JAVA_LONG, i, piece.length);
                }
            }
            MemorySegment specialSeg = (specialIds == null || specialIds.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, specialIds);
            long specialLen = specialIds == null ? 0L : specialIds.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_DETOKENIZER_NEW.invokeExact(
                    ptrsSeg, lensSeg, vocabCount, specialSeg, specialLen, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new StreamingDetokenizer(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_DETOKENIZER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<String> pushToken(int tokenId) {
        return pushToken(tokenId, DEFAULT_DELTA_CAP);
    }

    public SynopResult<String> pushToken(int tokenId, int bufCap) {
        try (Arena arena = Arena.ofConfined()) {
            long cap = Math.max(16, bufCap);
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_BYTE, cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_DETOKENIZER_PUSH_TOKEN.invokeExact(
                    handle.get(), tokenId, outBuf, cap, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            byte[] bytes = outBuf.asSlice(0L, len).toArray(ValueLayout.JAVA_BYTE);
            return SynopResult.ok(new String(bytes, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> flush() {
        return flush(DEFAULT_DELTA_CAP);
    }

    public SynopResult<String> flush(int bufCap) {
        try (Arena arena = Arena.ofConfined()) {
            long cap = Math.max(16, bufCap);
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_BYTE, cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_DETOKENIZER_FLUSH.invokeExact(
                    handle.get(), outBuf, cap, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            byte[] bytes = outBuf.asSlice(0L, len).toArray(ValueLayout.JAVA_BYTE);
            return SynopResult.ok(new String(bytes, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
