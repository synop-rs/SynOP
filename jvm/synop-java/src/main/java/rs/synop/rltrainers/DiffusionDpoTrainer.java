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
 * Live Panama FFM callback-bridged Diffusion-DPO trainer ({@code SynopDiffusionDpoTrainerHandle}).
 */
public final class DiffusionDpoTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private DiffusionDpoTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<DiffusionDpoTrainer> create(
            DiffusionDpoConfig config,
            DenoisingVecCallback policyPredFn,
            ApplyStepCallback policyApplyStepFn
    ) {
        return create(config, policyPredFn, policyApplyStepFn, null);
    }

    public static SynopResult<DiffusionDpoTrainer> create(
            DiffusionDpoConfig config,
            DenoisingVecCallback policyPredFn,
            ApplyStepCallback policyApplyStepFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(policyPredFn, "policyPredFn");
        Objects.requireNonNull(policyApplyStepFn, "policyApplyStepFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.DIFFUSION_DPO_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment predStub = RlUpcalls.denoisingVecStub(arena, policyPredFn);
            MemorySegment stepStub = RlUpcalls.applyStepStub(arena, policyApplyStepFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_DIFFUSION_DPO_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    predStub,
                    stepStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DiffusionDpoTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step(List<DiffusionDpoPairInput> pairs) {
        ensureOpen();
        Objects.requireNonNull(pairs, "pairs");
        int n = pairs.size();
        long[] promptIds = new long[n];
        long[] chosenLens = new long[n];
        long[] rejectedLens = new long[n];
        int totalChosen = 0;
        int totalRejected = 0;
        for (int i = 0; i < n; i++) {
            DiffusionDpoPairInput p = pairs.get(i);
            promptIds[i] = p.promptId();
            int cl = p.chosenPred().length;
            int rl = p.rejectedPred().length;
            if (p.chosenTarget().length != cl || p.chosenRef().length != cl
                    || p.rejectedTarget().length != rl || p.rejectedRef().length != rl) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "Mismatched chosen/rejected vector lengths");
            }
            chosenLens[i] = cl;
            rejectedLens[i] = rl;
            totalChosen += cl;
            totalRejected += rl;
        }
        float[] chosenPred = new float[totalChosen];
        float[] chosenTarget = new float[totalChosen];
        float[] chosenRef = new float[totalChosen];
        float[] rejectedPred = new float[totalRejected];
        float[] rejectedTarget = new float[totalRejected];
        float[] rejectedRef = new float[totalRejected];
        int cOff = 0;
        int rOff = 0;
        for (int i = 0; i < n; i++) {
            DiffusionDpoPairInput p = pairs.get(i);
            int cl = p.chosenPred().length;
            int rl = p.rejectedPred().length;
            System.arraycopy(p.chosenPred(), 0, chosenPred, cOff, cl);
            System.arraycopy(p.chosenTarget(), 0, chosenTarget, cOff, cl);
            System.arraycopy(p.chosenRef(), 0, chosenRef, cOff, cl);
            System.arraycopy(p.rejectedPred(), 0, rejectedPred, rOff, rl);
            System.arraycopy(p.rejectedTarget(), 0, rejectedTarget, rOff, rl);
            System.arraycopy(p.rejectedRef(), 0, rejectedRef, rOff, rl);
            cOff += cl;
            rOff += rl;
        }
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRlTrainers.SYNOP_RL_DIFFUSION_DPO_TRAINER_STEP.invokeExact(
                    handle,
                    RlUpcalls.allocLongs(callArena, promptIds),
                    RlUpcalls.allocFloats(callArena, chosenPred),
                    RlUpcalls.allocFloats(callArena, chosenTarget),
                    RlUpcalls.allocFloats(callArena, chosenRef),
                    RlUpcalls.allocLongs(callArena, chosenLens),
                    RlUpcalls.allocFloats(callArena, rejectedPred),
                    RlUpcalls.allocFloats(callArena, rejectedTarget),
                    RlUpcalls.allocFloats(callArena, rejectedRef),
                    RlUpcalls.allocLongs(callArena, rejectedLens),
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
            throw new IllegalStateException("DiffusionDpoTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_DIFFUSION_DPO_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
