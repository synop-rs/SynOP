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
 * Live Panama FFM callback-bridged Flow-GRPO trainer ({@code SynopFlowGrpoTrainerHandle}).
 */
public final class FlowGrpoTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private FlowGrpoTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<FlowGrpoTrainer> create(
            FlowGrpoConfig config,
            DenoisingVecCallback policyLogProbsFn,
            ApplyStepCallback policyApplyStepFn,
            DenoisingRolloutCallback rolloutFn,
            DenoisingRewardCallback rewardFn
    ) {
        return create(config, policyLogProbsFn, policyApplyStepFn, rolloutFn, rewardFn, null, null);
    }

    public static SynopResult<FlowGrpoTrainer> create(
            FlowGrpoConfig config,
            DenoisingVecCallback policyLogProbsFn,
            ApplyStepCallback policyApplyStepFn,
            DenoisingRolloutCallback rolloutFn,
            DenoisingRewardCallback rewardFn,
            DenoisingVecCallback refLogProbsFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(policyLogProbsFn, "policyLogProbsFn");
        Objects.requireNonNull(policyApplyStepFn, "policyApplyStepFn");
        Objects.requireNonNull(rolloutFn, "rolloutFn");
        Objects.requireNonNull(rewardFn, "rewardFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.FLOW_GRPO_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment lpStub = RlUpcalls.denoisingVecStub(arena, policyLogProbsFn);
            MemorySegment stepStub = RlUpcalls.applyStepStub(arena, policyApplyStepFn);
            MemorySegment rollStub = RlUpcalls.denoisingRolloutStub(arena, rolloutFn);
            MemorySegment rewStub = RlUpcalls.denoisingRewardStub(arena, rewardFn);
            MemorySegment refStub = RlUpcalls.denoisingVecStub(arena, refLogProbsFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_FLOW_GRPO_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    lpStub,
                    stepStub,
                    rollStub,
                    rewStub,
                    refStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FlowGrpoTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step(List<ConditioningPrompt> prompts) {
        ensureOpen();
        Objects.requireNonNull(prompts, "prompts");
        int n = prompts.size();
        long[] ids = new long[n];
        long[] condLens = new long[n];
        int totalCond = 0;
        for (int i = 0; i < n; i++) {
            ConditioningPrompt p = prompts.get(i);
            ids[i] = p.promptId();
            int len = p.conditioning() == null ? 0 : p.conditioning().length;
            condLens[i] = len;
            totalCond += len;
        }
        float[] condsFlat = new float[totalCond];
        int off = 0;
        for (int i = 0; i < n; i++) {
            float[] c = prompts.get(i).conditioning();
            if (c != null && c.length > 0) {
                System.arraycopy(c, 0, condsFlat, off, c.length);
                off += c.length;
            }
        }
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment idsSeg = RlUpcalls.allocLongs(callArena, ids);
            MemorySegment condsSeg = RlUpcalls.allocFloats(callArena, condsFlat);
            MemorySegment lensSeg = RlUpcalls.allocLongs(callArena, condLens);
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRlTrainers.SYNOP_RL_FLOW_GRPO_TRAINER_STEP.invokeExact(
                    handle, idsSeg, condsSeg, lensSeg, (long) n, outSummary);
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
            throw new IllegalStateException("FlowGrpoTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_FLOW_GRPO_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
