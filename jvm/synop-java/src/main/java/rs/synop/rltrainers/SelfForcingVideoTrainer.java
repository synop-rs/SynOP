package rs.synop.rltrainers;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.List;
import java.util.Objects;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeRlTrainers;
import rs.synop.rltrainers.RlTrainerTypes.*;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Live Panama FFM callback-bridged Self-Forcing Video trainer
 * ({@code SynopSelfForcingVideoTrainerHandle}).
 */
public final class SelfForcingVideoTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private SelfForcingVideoTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<SelfForcingVideoTrainer> create(
            SelfForcingConfig config,
            GeneratorCallback generatorFn,
            GeneratorApplyStepCallback generatorApplyStepFn,
            GeneratorCallback realScoreFn,
            GeneratorCallback fakeScoreFn,
            ScoreCriticUpdateCallback updateFakeScoreFn
    ) {
        return create(
                config, generatorFn, generatorApplyStepFn, realScoreFn, fakeScoreFn, updateFakeScoreFn, null);
    }

    public static SynopResult<SelfForcingVideoTrainer> create(
            SelfForcingConfig config,
            GeneratorCallback generatorFn,
            GeneratorApplyStepCallback generatorApplyStepFn,
            GeneratorCallback realScoreFn,
            GeneratorCallback fakeScoreFn,
            ScoreCriticUpdateCallback updateFakeScoreFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(generatorFn, "generatorFn");
        Objects.requireNonNull(generatorApplyStepFn, "generatorApplyStepFn");
        Objects.requireNonNull(realScoreFn, "realScoreFn");
        Objects.requireNonNull(fakeScoreFn, "fakeScoreFn");
        Objects.requireNonNull(updateFakeScoreFn, "updateFakeScoreFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.SELF_FORCING_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment genStub = RlUpcalls.generatorStub(arena, generatorFn);
            MemorySegment genStepStub = RlUpcalls.generatorApplyStepStub(arena, generatorApplyStepFn);
            MemorySegment realStub = RlUpcalls.generatorStub(arena, realScoreFn);
            MemorySegment fakeStub = RlUpcalls.generatorStub(arena, fakeScoreFn);
            MemorySegment updFakeStub = RlUpcalls.scoreCriticUpdateStub(arena, updateFakeScoreFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_SELF_FORCING_VIDEO_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    genStub,
                    genStepStub,
                    realStub,
                    fakeStub,
                    updFakeStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(
                    new SelfForcingVideoTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step(List<SelfForcingVideoItemInput> items) {
        ensureOpen();
        Objects.requireNonNull(items, "items");
        int n = items.size();
        if (n == 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "items must not be empty");
        }
        long[] chunksPerItem = new long[n];
        long[] condLens = new long[n];
        int chunkLatentDim = -1;
        int totalChunks = 0;
        int totalConds = 0;
        for (int i = 0; i < n; i++) {
            SelfForcingVideoItemInput item = items.get(i);
            int k = item.chunkNoises().length;
            if (item.chunkDiffNoises().length != k || item.chunkTimesteps().length != k) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "Mismatched chunk counts in item");
            }
            for (int c = 0; c < k; c++) {
                int d = item.chunkNoises()[c].length;
                if (item.chunkDiffNoises()[c].length != d) {
                    return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "Mismatched chunk latent dims");
                }
                if (chunkLatentDim < 0) {
                    chunkLatentDim = d;
                } else if (d != chunkLatentDim) {
                    return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "Inconsistent chunk latent dims");
                }
            }
            chunksPerItem[i] = k;
            totalChunks += k;
            int cl = item.promptConditioning() == null ? 0 : item.promptConditioning().length;
            condLens[i] = cl;
            totalConds += cl;
        }
        if (chunkLatentDim <= 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "chunkLatentDim must be >= 1");
        }
        float[] noisesFlat = new float[totalChunks * chunkLatentDim];
        float[] diffNoisesFlat = new float[totalChunks * chunkLatentDim];
        float[] timestepsFlat = new float[totalChunks];
        float[] condsFlat = new float[totalConds];
        int chunkOff = 0;
        int condOff = 0;
        for (int i = 0; i < n; i++) {
            SelfForcingVideoItemInput item = items.get(i);
            int k = item.chunkNoises().length;
            for (int c = 0; c < k; c++) {
                System.arraycopy(
                        item.chunkNoises()[c], 0, noisesFlat, (chunkOff + c) * chunkLatentDim, chunkLatentDim);
                System.arraycopy(
                        item.chunkDiffNoises()[c], 0, diffNoisesFlat, (chunkOff + c) * chunkLatentDim, chunkLatentDim);
                timestepsFlat[chunkOff + c] = item.chunkTimesteps()[c];
            }
            chunkOff += k;
            if (item.promptConditioning() != null && item.promptConditioning().length > 0) {
                System.arraycopy(item.promptConditioning(), 0, condsFlat, condOff, item.promptConditioning().length);
                condOff += item.promptConditioning().length;
            }
        }
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRlTrainers.SYNOP_RL_SELF_FORCING_VIDEO_TRAINER_STEP.invokeExact(
                    handle,
                    RlUpcalls.allocFloats(callArena, noisesFlat),
                    RlUpcalls.allocFloats(callArena, diffNoisesFlat),
                    RlUpcalls.allocFloats(callArena, timestepsFlat),
                    RlUpcalls.allocLongs(callArena, chunksPerItem),
                    (long) chunkLatentDim,
                    RlUpcalls.allocFloats(callArena, condsFlat),
                    RlUpcalls.allocLongs(callArena, condLens),
                    (long) n,
                    outSummary);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(RlStepSummary.fromSegment(outSummary));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public boolean isOpen() {
        return !closed;
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("SelfForcingVideoTrainer is already closed");
        }
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        MemorySegment h = handle;
        handle = MemorySegment.NULL;
        try {
            if (h != null && !h.equals(MemorySegment.NULL)) {
                NativeRlTrainers.SYNOP_RL_SELF_FORCING_VIDEO_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
