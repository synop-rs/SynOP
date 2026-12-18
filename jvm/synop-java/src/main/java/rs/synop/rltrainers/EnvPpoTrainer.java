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
 * Live Panama FFM callback-bridged Environment PPO trainer ({@code SynopEnvPpoTrainerHandle}).
 */
public final class EnvPpoTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private EnvPpoTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<EnvPpoTrainer> create(
            EnvPpoConfig config,
            ControlActCallback actFn,
            ControlValueCallback valueFn,
            ControlEvalCallback evalFn,
            ControlUpdateCallback updateFn,
            EnvResetCallback envResetFn,
            EnvStepCallback envStepFn
    ) {
        return create(config, actFn, valueFn, evalFn, updateFn, envResetFn, envStepFn, null);
    }

    public static SynopResult<EnvPpoTrainer> create(
            EnvPpoConfig config,
            ControlActCallback actFn,
            ControlValueCallback valueFn,
            ControlEvalCallback evalFn,
            ControlUpdateCallback updateFn,
            EnvResetCallback envResetFn,
            EnvStepCallback envStepFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(actFn, "actFn");
        Objects.requireNonNull(valueFn, "valueFn");
        Objects.requireNonNull(evalFn, "evalFn");
        Objects.requireNonNull(updateFn, "updateFn");
        Objects.requireNonNull(envResetFn, "envResetFn");
        Objects.requireNonNull(envStepFn, "envStepFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.ENV_PPO_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment actStub = RlUpcalls.controlActStub(arena, actFn);
            MemorySegment valStub = RlUpcalls.controlValueStub(arena, valueFn);
            MemorySegment evalStub = RlUpcalls.controlEvalStub(arena, evalFn);
            MemorySegment updStub = RlUpcalls.controlUpdateStub(arena, updateFn);
            MemorySegment resetStub = RlUpcalls.envResetStub(arena, envResetFn);
            MemorySegment stepStub = RlUpcalls.envStepStub(arena, envStepFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_ENV_PPO_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    actStub,
                    valStub,
                    evalStub,
                    updStub,
                    resetStub,
                    stepStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new EnvPpoTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step() {
        ensureOpen();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRlTrainers.SYNOP_RL_ENV_PPO_TRAINER_STEP.invokeExact(handle, outSummary);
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
            throw new IllegalStateException("EnvPpoTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_ENV_PPO_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
