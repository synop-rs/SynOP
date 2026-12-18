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
 * Live Panama FFM callback-bridged Double-DQN trainer ({@code SynopDqnTrainerHandle}).
 */
public final class DqnTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private DqnTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<DqnTrainer> create(
            DqnConfig config,
            DqnQValuesCallback qValuesFn,
            DqnQValuesCallback targetQValuesFn,
            DqnUpdateCallback updateQFn,
            SoftTargetUpdateCallback syncTargetFn,
            EnvResetCallback envResetFn,
            EnvStepCallback envStepFn
    ) {
        return create(
                config, qValuesFn, targetQValuesFn, updateQFn, syncTargetFn, envResetFn, envStepFn, null);
    }

    public static SynopResult<DqnTrainer> create(
            DqnConfig config,
            DqnQValuesCallback qValuesFn,
            DqnQValuesCallback targetQValuesFn,
            DqnUpdateCallback updateQFn,
            SoftTargetUpdateCallback syncTargetFn,
            EnvResetCallback envResetFn,
            EnvStepCallback envStepFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(qValuesFn, "qValuesFn");
        Objects.requireNonNull(targetQValuesFn, "targetQValuesFn");
        Objects.requireNonNull(updateQFn, "updateQFn");
        Objects.requireNonNull(syncTargetFn, "syncTargetFn");
        Objects.requireNonNull(envResetFn, "envResetFn");
        Objects.requireNonNull(envStepFn, "envStepFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.DQN_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment qStub = RlUpcalls.dqnQValuesStub(arena, qValuesFn);
            MemorySegment targetQStub = RlUpcalls.dqnQValuesStub(arena, targetQValuesFn);
            MemorySegment updQStub = RlUpcalls.dqnUpdateStub(arena, updateQFn);
            MemorySegment syncStub = RlUpcalls.softTargetUpdateStub(arena, syncTargetFn);
            MemorySegment resetStub = RlUpcalls.envResetStub(arena, envResetFn);
            MemorySegment stepStub = RlUpcalls.envStepStub(arena, envStepFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_DQN_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    qStub,
                    targetQStub,
                    updQStub,
                    syncStub,
                    resetStub,
                    stepStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DqnTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step(long collectSteps) {
        ensureOpen();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRlTrainers.SYNOP_RL_DQN_TRAINER_STEP.invokeExact(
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
            throw new IllegalStateException("DqnTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_DQN_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
