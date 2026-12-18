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
 * Live Panama FFM callback-bridged DreamerV3 world-model trainer ({@code SynopDreamerTrainerHandle}).
 */
public final class DreamerTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private DreamerTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<DreamerTrainer> create(
            DreamerConfig config,
            WorldUpdateCallback updateWmFn,
            WorldImagineCallback imagineFn,
            WorldUpdateAcCallback updateAcFn,
            ControlActCallback actRealFn,
            EnvResetCallback envResetFn,
            EnvStepCallback envStepFn
    ) {
        return create(config, updateWmFn, imagineFn, updateAcFn, actRealFn, envResetFn, envStepFn, null);
    }

    public static SynopResult<DreamerTrainer> create(
            DreamerConfig config,
            WorldUpdateCallback updateWmFn,
            WorldImagineCallback imagineFn,
            WorldUpdateAcCallback updateAcFn,
            ControlActCallback actRealFn,
            EnvResetCallback envResetFn,
            EnvStepCallback envStepFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(updateWmFn, "updateWmFn");
        Objects.requireNonNull(imagineFn, "imagineFn");
        Objects.requireNonNull(updateAcFn, "updateAcFn");
        Objects.requireNonNull(actRealFn, "actRealFn");
        Objects.requireNonNull(envResetFn, "envResetFn");
        Objects.requireNonNull(envStepFn, "envStepFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.DREAMER_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment wmStub = RlUpcalls.worldUpdateStub(arena, updateWmFn);
            MemorySegment imagineStub = RlUpcalls.worldImagineStub(arena, imagineFn);
            MemorySegment acStub = RlUpcalls.worldUpdateAcStub(arena, updateAcFn);
            MemorySegment actStub = RlUpcalls.controlActStub(arena, actRealFn);
            MemorySegment resetStub = RlUpcalls.envResetStub(arena, envResetFn);
            MemorySegment stepStub = RlUpcalls.envStepStub(arena, envStepFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_DREAMER_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    wmStub,
                    imagineStub,
                    acStub,
                    actStub,
                    resetStub,
                    stepStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DreamerTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step(long collectSteps) {
        ensureOpen();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRlTrainers.SYNOP_RL_DREAMER_TRAINER_STEP.invokeExact(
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
            throw new IllegalStateException("DreamerTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_DREAMER_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
