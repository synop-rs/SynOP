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
 * Live Panama FFM callback-bridged DMD / DMD2 distillation trainer ({@code SynopDmdTrainerHandle}).
 */
public final class DmdTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private DmdTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<DmdTrainer> create(
            DmdConfig config,
            GeneratorCallback generatorFn,
            GeneratorApplyStepCallback generatorApplyStepFn,
            GeneratorCallback realScoreFn,
            GeneratorCallback fakeScoreFn,
            ScoreCriticUpdateCallback updateFakeScoreFn
    ) {
        return create(
                config, generatorFn, generatorApplyStepFn, realScoreFn, fakeScoreFn,
                updateFakeScoreFn, null, null, null);
    }

    public static SynopResult<DmdTrainer> create(
            DmdConfig config,
            GeneratorCallback generatorFn,
            GeneratorApplyStepCallback generatorApplyStepFn,
            GeneratorCallback realScoreFn,
            GeneratorCallback fakeScoreFn,
            ScoreCriticUpdateCallback updateFakeScoreFn,
            GanLogitCallback ganLogitFn,
            GanUpdateCallback updateGanFn,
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
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.DMD_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment genStub = RlUpcalls.generatorStub(arena, generatorFn);
            MemorySegment genStepStub = RlUpcalls.generatorApplyStepStub(arena, generatorApplyStepFn);
            MemorySegment realStub = RlUpcalls.generatorStub(arena, realScoreFn);
            MemorySegment fakeStub = RlUpcalls.generatorStub(arena, fakeScoreFn);
            MemorySegment updFakeStub = RlUpcalls.scoreCriticUpdateStub(arena, updateFakeScoreFn);
            MemorySegment ganLogitStub = RlUpcalls.ganLogitStub(arena, ganLogitFn);
            MemorySegment updGanStub = RlUpcalls.ganUpdateStub(arena, updateGanFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_DMD_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    genStub,
                    genStepStub,
                    realStub,
                    fakeStub,
                    updFakeStub,
                    ganLogitStub,
                    updGanStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DmdTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step(List<DmdBatchItemInput> batch) {
        ensureOpen();
        Objects.requireNonNull(batch, "batch");
        int n = batch.size();
        long[] latentLens = new long[n];
        long[] condLens = new long[n];
        float[] timesteps = new float[n];
        int totalLatent = 0;
        int totalCond = 0;
        boolean hasReal = n > 0;
        boolean hasAnchor = n > 0;
        for (int i = 0; i < n; i++) {
            DmdBatchItemInput item = batch.get(i);
            int ll = item.noise().length;
            if (item.diffNoise().length != ll) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "noise and diffNoise lengths must match");
            }
            if (item.realSample() == null) {
                hasReal = false;
            } else if (item.realSample().length != ll) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "realSample length mismatch");
            }
            if (item.odeAnchor() == null) {
                hasAnchor = false;
            } else if (item.odeAnchor().length != ll) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "odeAnchor length mismatch");
            }
            latentLens[i] = ll;
            int cl = item.conditioning() == null ? 0 : item.conditioning().length;
            condLens[i] = cl;
            timesteps[i] = item.timestep();
            totalLatent += ll;
            totalCond += cl;
        }
        float[] noisesFlat = new float[totalLatent];
        float[] diffNoisesFlat = new float[totalLatent];
        float[] condsFlat = new float[totalCond];
        float[] realsFlat = hasReal ? new float[totalLatent] : null;
        float[] anchorsFlat = hasAnchor ? new float[totalLatent] : null;
        int lOff = 0;
        int cOff = 0;
        for (int i = 0; i < n; i++) {
            DmdBatchItemInput item = batch.get(i);
            int ll = item.noise().length;
            System.arraycopy(item.noise(), 0, noisesFlat, lOff, ll);
            System.arraycopy(item.diffNoise(), 0, diffNoisesFlat, lOff, ll);
            if (hasReal) {
                System.arraycopy(item.realSample(), 0, realsFlat, lOff, ll);
            }
            if (hasAnchor) {
                System.arraycopy(item.odeAnchor(), 0, anchorsFlat, lOff, ll);
            }
            lOff += ll;
            if (item.conditioning() != null && item.conditioning().length > 0) {
                System.arraycopy(item.conditioning(), 0, condsFlat, cOff, item.conditioning().length);
                cOff += item.conditioning().length;
            }
        }
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            MemorySegment realSeg = hasReal ? RlUpcalls.allocFloats(callArena, realsFlat) : MemorySegment.NULL;
            MemorySegment anchorSeg = hasAnchor ? RlUpcalls.allocFloats(callArena, anchorsFlat) : MemorySegment.NULL;
            int status = (int) NativeRlTrainers.SYNOP_RL_DMD_TRAINER_STEP.invokeExact(
                    handle,
                    RlUpcalls.allocFloats(callArena, noisesFlat),
                    RlUpcalls.allocFloats(callArena, diffNoisesFlat),
                    RlUpcalls.allocLongs(callArena, latentLens),
                    RlUpcalls.allocFloats(callArena, condsFlat),
                    RlUpcalls.allocLongs(callArena, condLens),
                    RlUpcalls.allocFloats(callArena, timesteps),
                    realSeg,
                    anchorSeg,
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
            throw new IllegalStateException("DmdTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_DMD_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
