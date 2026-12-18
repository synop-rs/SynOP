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
 * Live Panama FFM callback-bridged ReFL trainer ({@code SynopReflTrainerHandle}).
 */
public final class ReflTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private ReflTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<ReflTrainer> create(
            ReflConfig config,
            DenoisingVecCallback policyPredFn,
            ApplyStepCallback policyApplyStepFn,
            DiffRewardCallback diffRewardFn
    ) {
        return create(config, policyPredFn, policyApplyStepFn, diffRewardFn, null);
    }

    public static SynopResult<ReflTrainer> create(
            ReflConfig config,
            DenoisingVecCallback policyPredFn,
            ApplyStepCallback policyApplyStepFn,
            DiffRewardCallback diffRewardFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(policyPredFn, "policyPredFn");
        Objects.requireNonNull(policyApplyStepFn, "policyApplyStepFn");
        Objects.requireNonNull(diffRewardFn, "diffRewardFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.REFL_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment predStub = RlUpcalls.denoisingVecStub(arena, policyPredFn);
            MemorySegment stepStub = RlUpcalls.applyStepStub(arena, policyApplyStepFn);
            MemorySegment rewStub = RlUpcalls.diffRewardStub(arena, diffRewardFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_REFL_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    predStub,
                    stepStub,
                    rewStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ReflTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step(List<ReflTrajectoryInput> trajectories) {
        ensureOpen();
        Objects.requireNonNull(trajectories, "trajectories");
        int n = trajectories.size();
        long[] predLens = new long[n];
        long[] finalLens = new long[n];
        long[] embLens = new long[n];
        int totalPred = 0;
        int totalFinal = 0;
        int totalEmb = 0;
        for (int i = 0; i < n; i++) {
            ReflTrajectoryInput t = trajectories.get(i);
            int pl = t.pred().length;
            if (t.refPred().length != pl) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "pred and refPred lengths must match");
            }
            int fl = t.finalSample() == null ? 0 : t.finalSample().length;
            int el = t.promptEmbedding() == null ? 0 : t.promptEmbedding().length;
            predLens[i] = pl;
            finalLens[i] = fl;
            embLens[i] = el;
            totalPred += pl;
            totalFinal += fl;
            totalEmb += el;
        }
        float[] predFlat = new float[totalPred];
        float[] refFlat = new float[totalPred];
        float[] finalFlat = new float[totalFinal];
        float[] embFlat = new float[totalEmb];
        int pOff = 0;
        int fOff = 0;
        int eOff = 0;
        for (int i = 0; i < n; i++) {
            ReflTrajectoryInput t = trajectories.get(i);
            int pl = t.pred().length;
            System.arraycopy(t.pred(), 0, predFlat, pOff, pl);
            System.arraycopy(t.refPred(), 0, refFlat, pOff, pl);
            pOff += pl;
            if (t.finalSample() != null && t.finalSample().length > 0) {
                System.arraycopy(t.finalSample(), 0, finalFlat, fOff, t.finalSample().length);
                fOff += t.finalSample().length;
            }
            if (t.promptEmbedding() != null && t.promptEmbedding().length > 0) {
                System.arraycopy(t.promptEmbedding(), 0, embFlat, eOff, t.promptEmbedding().length);
                eOff += t.promptEmbedding().length;
            }
        }
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRlTrainers.SYNOP_RL_REFL_TRAINER_STEP.invokeExact(
                    handle,
                    RlUpcalls.allocFloats(callArena, predFlat),
                    RlUpcalls.allocFloats(callArena, refFlat),
                    RlUpcalls.allocLongs(callArena, predLens),
                    RlUpcalls.allocFloats(callArena, finalFlat),
                    RlUpcalls.allocLongs(callArena, finalLens),
                    RlUpcalls.allocFloats(callArena, embFlat),
                    RlUpcalls.allocLongs(callArena, embLens),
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
            throw new IllegalStateException("ReflTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_REFL_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
