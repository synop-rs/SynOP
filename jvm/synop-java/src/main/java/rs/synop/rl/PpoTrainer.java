package rs.synop.rl;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeRl;
import rs.synop.rl.RlCallbacks.ApplyStepCallback;
import rs.synop.rl.RlCallbacks.RewardSampleCallback;
import rs.synop.rl.RlCallbacks.RolloutSampleCallback;
import rs.synop.rl.RlCallbacks.SampleVecCallback;
import rs.synop.rl.RlStructs.PpoConfig;
import rs.synop.rl.RlStructs.RlStepSummary;
import rs.synop.rl.RlStructs.RolloutPrompt;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Live callback-bridged RAII wrapper over {@code SynopPpoTrainerHandle}.
 */
public final class PpoTrainer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;
    private final AtomicReference<Arena> callbackArena;

    private PpoTrainer(MemorySegment rawHandle, Arena callbackArena) {
        this.handle = new AtomicReference<>(rawHandle);
        this.callbackArena = new AtomicReference<>(callbackArena);
    }

    public static SynopResult<PpoTrainer> create(
            PpoConfig config,
            SampleVecCallback policyLogProbsFn,
            SampleVecCallback policyValuesFn,
            ApplyStepCallback policyApplyStepFn,
            RolloutSampleCallback rolloutFn,
            RewardSampleCallback rewardFn,
            SampleVecCallback refLogProbsFn,
            Runnable onDrop) {
        Arena cbArena = Arena.ofShared();
        boolean committed = false;
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(callArena);
            MemorySegment lpStub = RlCallbacks.sampleVecStub(cbArena, policyLogProbsFn);
            MemorySegment valStub = RlCallbacks.sampleVecStub(cbArena, policyValuesFn);
            MemorySegment applyStub = RlCallbacks.applyStepStub(cbArena, policyApplyStepFn);
            MemorySegment rolloutStub = RlCallbacks.rolloutStub(cbArena, rolloutFn);
            MemorySegment rewardStub = RlCallbacks.rewardStub(cbArena, rewardFn);
            MemorySegment refStub = RlCallbacks.sampleVecStub(cbArena, refLogProbsFn);
            MemorySegment dropStub = RlCallbacks.dropStub(cbArena, onDrop);
            MemorySegment out = callArena.allocate(ValueLayout.ADDRESS);

            int status = (int) NativeRl.SYNOP_RL_PPO_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    lpStub,
                    valStub,
                    applyStub,
                    rolloutStub,
                    rewardStub,
                    refStub,
                    MemorySegment.NULL,
                    dropStub,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            committed = true;
            return SynopResult.ok(new PpoTrainer(out.get(ValueLayout.ADDRESS, 0L), cbArena));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            if (!committed && cbArena.scope().isAlive()) {
                cbArena.close();
            }
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        try {
            if (!h.equals(MemorySegment.NULL)) {
                NativeRl.SYNOP_RL_PPO_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            Arena a = callbackArena.getAndSet(null);
            if (a != null && a.scope().isAlive()) {
                a.close();
            }
        }
    }

    public SynopResult<RlStepSummary> step(List<RolloutPrompt> prompts) {
        try (Arena arena = Arena.ofConfined()) {
            Rl.PackedPrompts packed = Rl.packPrompts(arena, prompts);
            MemorySegment out = arena.allocate(NativeRl.RL_STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_PPO_TRAINER_STEP.invokeExact(
                    handle.get(),
                    packed.promptIds(),
                    packed.tokensFlat(),
                    packed.tokenLens(),
                    packed.count(),
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(RlStepSummary.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
