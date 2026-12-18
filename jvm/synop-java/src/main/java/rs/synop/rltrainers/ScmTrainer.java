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
 * Live Panama FFM callback-bridged sCM continuous-time consistency trainer
 * ({@code SynopScmTrainerHandle}).
 */
public final class ScmTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private ScmTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<ScmTrainer> create(
            ScmConfig config,
            GeneratorCallback generatorFn,
            GeneratorApplyStepCallback generatorApplyStepFn
    ) {
        return create(config, generatorFn, generatorApplyStepFn, null);
    }

    public static SynopResult<ScmTrainer> create(
            ScmConfig config,
            GeneratorCallback generatorFn,
            GeneratorApplyStepCallback generatorApplyStepFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(generatorFn, "generatorFn");
        Objects.requireNonNull(generatorApplyStepFn, "generatorApplyStepFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.SCM_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment genStub = RlUpcalls.generatorStub(arena, generatorFn);
            MemorySegment genStepStub = RlUpcalls.generatorApplyStepStub(arena, generatorApplyStepFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_SCM_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    genStub,
                    genStepStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ScmTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step(List<ScmBatchItemInput> batch) {
        ensureOpen();
        Objects.requireNonNull(batch, "batch");
        int n = batch.size();
        long[] latentLens = new long[n];
        long[] condLens = new long[n];
        float[] tHighs = new float[n];
        float[] tLows = new float[n];
        int totalLatent = 0;
        int totalCond = 0;
        for (int i = 0; i < n; i++) {
            ScmBatchItemInput item = batch.get(i);
            int ll = item.cleanSample().length;
            if (item.noise().length != ll) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "cleanSample and noise lengths must match");
            }
            latentLens[i] = ll;
            int cl = item.conditioning() == null ? 0 : item.conditioning().length;
            condLens[i] = cl;
            tHighs[i] = item.tHigh();
            tLows[i] = item.tLow();
            totalLatent += ll;
            totalCond += cl;
        }
        float[] cleanFlat = new float[totalLatent];
        float[] noisesFlat = new float[totalLatent];
        float[] condsFlat = new float[totalCond];
        int lOff = 0;
        int cOff = 0;
        for (int i = 0; i < n; i++) {
            ScmBatchItemInput item = batch.get(i);
            int ll = item.cleanSample().length;
            System.arraycopy(item.cleanSample(), 0, cleanFlat, lOff, ll);
            System.arraycopy(item.noise(), 0, noisesFlat, lOff, ll);
            lOff += ll;
            if (item.conditioning() != null && item.conditioning().length > 0) {
                System.arraycopy(item.conditioning(), 0, condsFlat, cOff, item.conditioning().length);
                cOff += item.conditioning().length;
            }
        }
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRlTrainers.SYNOP_RL_SCM_TRAINER_STEP.invokeExact(
                    handle,
                    RlUpcalls.allocFloats(callArena, cleanFlat),
                    RlUpcalls.allocFloats(callArena, noisesFlat),
                    RlUpcalls.allocLongs(callArena, latentLens),
                    RlUpcalls.allocFloats(callArena, condsFlat),
                    RlUpcalls.allocLongs(callArena, condLens),
                    RlUpcalls.allocFloats(callArena, tHighs),
                    RlUpcalls.allocFloats(callArena, tLows),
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
            throw new IllegalStateException("ScmTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_SCM_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
