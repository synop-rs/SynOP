package rs.synop.model;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeModel;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Pure-Rust multilingual tokenizer handle ({@code SynopModelTokenizerHandle}):
 * HuggingFace JSON loader, Byte-Level BPE, WordPiece, and SentencePiece Unigram.
 */
public final class Tokenizer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    Tokenizer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<Tokenizer> fromHfJson(String json) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment jsonSeg = ModelTensorBridge.allocCString(arena, json);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_TOKENIZER_FROM_HF_JSON
                    .invokeExact(jsonSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tokenizer(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tokenizer> byteLevelBpe(
            String[] vocabTokens,
            int[] vocabIds,
            String[] mergeLefts,
            String[] mergeRights,
            int[] specialIds) {
        try (Arena arena = Arena.ofConfined()) {
            String[] safeTokens = vocabTokens == null ? new String[0] : vocabTokens;
            int[] safeIds = vocabIds == null ? new int[0] : vocabIds;
            String[] safeLefts = mergeLefts == null ? new String[0] : mergeLefts;
            String[] safeRights = mergeRights == null ? new String[0] : mergeRights;
            int[] safeSpecials = specialIds == null ? new int[0] : specialIds;
            MemorySegment tokArr = ModelTensorBridge.allocCStringArray(arena, safeTokens);
            MemorySegment idArr = ModelTensorBridge.allocInts(arena, safeIds);
            MemorySegment leftArr = ModelTensorBridge.allocCStringArray(arena, safeLefts);
            MemorySegment rightArr = ModelTensorBridge.allocCStringArray(arena, safeRights);
            MemorySegment specialArr = ModelTensorBridge.allocInts(arena, safeSpecials);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_TOKENIZER_BYTE_LEVEL_BPE_NEW.invokeExact(
                    tokArr,
                    idArr,
                    (long) Math.min(safeTokens.length, safeIds.length),
                    leftArr,
                    rightArr,
                    (long) Math.min(safeLefts.length, safeRights.length),
                    specialArr,
                    (long) safeSpecials.length,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tokenizer(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tokenizer> wordPiece(
            String[] vocabTokens,
            int[] vocabIds,
            String continuingPrefix,
            int[] specialIds,
            boolean lowercase) {
        try (Arena arena = Arena.ofConfined()) {
            String[] safeTokens = vocabTokens == null ? new String[0] : vocabTokens;
            int[] safeIds = vocabIds == null ? new int[0] : vocabIds;
            int[] safeSpecials = specialIds == null ? new int[0] : specialIds;
            MemorySegment tokArr = ModelTensorBridge.allocCStringArray(arena, safeTokens);
            MemorySegment idArr = ModelTensorBridge.allocInts(arena, safeIds);
            MemorySegment prefixSeg = ModelTensorBridge.allocCString(arena, continuingPrefix);
            MemorySegment specialArr = ModelTensorBridge.allocInts(arena, safeSpecials);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_TOKENIZER_WORDPIECE_NEW.invokeExact(
                    tokArr,
                    idArr,
                    (long) Math.min(safeTokens.length, safeIds.length),
                    prefixSeg,
                    specialArr,
                    (long) safeSpecials.length,
                    lowercase,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tokenizer(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tokenizer> unigram(
            String[] pieces,
            double[] scores,
            int[] specialIds,
            boolean addDummyPrefix) {
        try (Arena arena = Arena.ofConfined()) {
            String[] safePieces = pieces == null ? new String[0] : pieces;
            double[] safeScores = scores == null ? new double[0] : scores;
            int[] safeSpecials = specialIds == null ? new int[0] : specialIds;
            MemorySegment pieceArr = ModelTensorBridge.allocCStringArray(arena, safePieces);
            MemorySegment scoreArr = ModelTensorBridge.allocDoubles(arena, safeScores);
            MemorySegment specialArr = ModelTensorBridge.allocInts(arena, safeSpecials);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_TOKENIZER_UNIGRAM_NEW.invokeExact(
                    pieceArr,
                    scoreArr,
                    (long) Math.min(safePieces.length, safeScores.length),
                    specialArr,
                    (long) safeSpecials.length,
                    addDummyPrefix,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tokenizer(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    public MemorySegment rawHandle() {
        return handle.get();
    }

    public SynopResult<String> algorithmName() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    64L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_TOKENIZER_ALGORITHM_NAME
                            .invokeExact(h, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> vocabSize() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeModel.SYNOP_MODEL_TOKENIZER_VOCAB_SIZE
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<OptionalInt> tokenToId(String token) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment tokSeg = ModelTensorBridge.allocCString(arena, token);
            MemorySegment outId = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeModel.SYNOP_MODEL_TOKENIZER_TOKEN_TO_ID
                    .invokeExact(rawHandle(), tokSeg, outId, outFound);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(
                    outFound.get(ValueLayout.JAVA_BOOLEAN, 0L)
                            ? OptionalInt.of(outId.get(ValueLayout.JAVA_INT, 0L))
                            : OptionalInt.empty());
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Optional<String>> idToToken(int id) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            return ModelTensorBridge.readOptionalDynamicCString(
                    arena,
                    64L,
                    (buf, cap, outLen, outFound) -> (int) NativeModel.SYNOP_MODEL_TOKENIZER_ID_TO_TOKEN
                            .invokeExact(h, id, buf, cap, outLen, outFound));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Boolean> isSpecialToken(int id) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeModel.SYNOP_MODEL_TOKENIZER_IS_SPECIAL_TOKEN
                    .invokeExact(rawHandle(), id, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<int[]> encode(String text, boolean addSpecialTokens) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment textSeg = ModelTensorBridge.allocCString(arena, text);
            long cap = Math.max(64L, text == null ? 64L : (long) text.length() * 2L + 16L);
            MemorySegment outIds = arena.allocate(ValueLayout.JAVA_INT, cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeModel.SYNOP_MODEL_TOKENIZER_ENCODE.invokeExact(
                    rawHandle(), textSeg, addSpecialTokens, outIds, cap, outLen);
            if (status != SynopStatus.OK.code()) {
                long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                if (needed > cap) {
                    outIds = arena.allocate(ValueLayout.JAVA_INT, needed);
                    status = (int) NativeModel.SYNOP_MODEL_TOKENIZER_ENCODE.invokeExact(
                            rawHandle(), textSeg, addSpecialTokens, outIds, needed, outLen);
                }
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(
                    ModelTensorBridge.readIntSlice(outIds, outLen.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> decode(int[] ids, boolean skipSpecialTokens) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            int[] safeIds = ids == null ? new int[0] : ids;
            MemorySegment idsSeg = ModelTensorBridge.allocInts(arena, safeIds);
            long idsLen = safeIds.length;
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    Math.max(64L, idsLen * 8L + 16L),
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_TOKENIZER_DECODE
                            .invokeExact(h, idsSeg, idsLen, skipSpecialTokens, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_TOKENIZER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
