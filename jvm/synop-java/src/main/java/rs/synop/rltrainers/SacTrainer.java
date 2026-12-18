package rs.synop.rltrainers;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Objects;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeRlTrainers;
import rs.synop.rltrainers.RlTrainerTypes.*;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Live Panama FFM callback-bridged Soft Actor-Critic trainer ({@code SynopSacTrainerHandle}).
 */
public final class SacTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private SacTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<SacTrainer> create(
            SacConfig config,
            SacSampleCallback sampleFn,
            SacEvalQCallback evalQFn,
            SacEvalQCallback evalTargetQFn,
            SacUpdateCriticsCallback updateCriticsFn,
            SacUpdateActorCallback updateActorFn,
            SoftTargetUpdateCallback softUpdateFn,
            EnvResetCallback envResetFn,
            EnvStepCallback envStepFn
    ) {
        return create(
                config, sampleFn, evalQFn, evalTargetQFn, updateCriticsFn,
                updateActorFn, softUpdateFn, envResetFn, envStepFn, null);
    }

    public static SynopResult<SacTrainer> create(
            SacConfig config,
            SacSampleCallback sampleFn,
            SacEvalQCallback evalQFn,
            SacEvalQCallback evalTargetQFn,
            SacUpdateCriticsCallback updateCriticsFn,
            SacUpdateActorCallback updateActorFn,
            SoftTargetUpdateCallback softUpdateFn,
            EnvResetCallback envResetFn,
            EnvStepCallback envStepFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(sampleFn, "sampleFn");
        Objects.requireNonNull(evalQFn, "evalQFn");
        Objects.requireNonNull(evalTargetQFn, "evalTargetQFn");
        Objects.requireNonNull(updateCriticsFn, "updateCriticsFn");
        Objects.requireNonNull(updateActorFn, "updateActorFn");
        Objects.requireNonNull(softUpdateFn, "softUpdateFn");
        Objects.requireNonNull(envResetFn, "envResetFn");
        Objects.requireNonNull(envStepFn, "envStepFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.SAC_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment sampleStub = RlUpcalls.sacSampleStub(arena, sampleFn);
            MemorySegment evalQStub = RlUpcalls.sacEvalQStub(arena, evalQFn);
            MemorySegment evalTargetQStub = RlUpcalls.sacEvalQStub(arena, evalTargetQFn);
            MemorySegment updCriticsStub = RlUpcalls.sacUpdateCriticsStub(arena, updateCriticsFn);
            MemorySegment updActorStub = RlUpcalls.sacUpdateActorStub(arena, updateActorFn);
            MemorySegment softUpdStub = RlUpcalls.softTargetUpdateStub(arena, softUpdateFn);
            MemorySegment resetStub = RlUpcalls.envResetStub(arena, envResetFn);
            MemorySegment stepStub = RlUpcalls.envStepStub(arena, envStepFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_SAC_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    sampleStub,
                    evalQStub,
                    evalTargetQStub,
                    updCriticsStub,
                    updActorStub,
                    softUpdStub,
                    resetStub,
                    stepStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SacTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step(long collectSteps) {
        ensureOpen();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRlTrainers.SYNOP_RL_SAC_TRAINER_STEP.invokeExact(
                    handle, collectSteps, outSummary);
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
            throw new IllegalStateException("SacTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_SAC_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
