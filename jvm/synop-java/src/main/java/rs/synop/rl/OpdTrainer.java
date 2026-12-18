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
import rs.synop.rl.RlStructs.OpdConfig;
import rs.synop.rl.RlStructs.RlStepSummary;
import rs.synop.rl.RlStructs.RolloutPrompt;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Live callback-bridged RAII wrapper over {@code SynopOpdTrainerHandle}.
 */
public final class OpdTrainer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;
    private final AtomicReference<Arena> callbackArena;

    private OpdTrainer(MemorySegment rawHandle, Arena callbackArena) {
        this.handle = new AtomicReference<>(rawHandle);
        this.callbackArena = new AtomicReference<>(callbackArena);
    }

    public static SynopResult<OpdTrainer> create(
            OpdConfig config,
            SampleVecCallback studentLogProbsFn,
            ApplyStepCallback studentApplyStepFn,
            RolloutSampleCallback rolloutFn,
            SampleVecCallback teacherLogProbsFn,
            RewardSampleCallback rewardFn,
            Runnable onDrop) {
        Arena cbArena = Arena.ofShared();
        boolean committed = false;
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(callArena);
            MemorySegment stuLpStub = RlCallbacks.sampleVecStub(cbArena, studentLogProbsFn);
            MemorySegment stuApplyStub = RlCallbacks.applyStepStub(cbArena, studentApplyStepFn);
            MemorySegment rolloutStub = RlCallbacks.rolloutStub(cbArena, rolloutFn);
            MemorySegment teacherStub = RlCallbacks.sampleVecStub(cbArena, teacherLogProbsFn);
            MemorySegment rewardStub = RlCallbacks.rewardStub(cbArena, rewardFn);
            MemorySegment dropStub = RlCallbacks.dropStub(cbArena, onDrop);
            MemorySegment out = callArena.allocate(ValueLayout.ADDRESS);

            int status = (int) NativeRl.SYNOP_RL_OPD_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    stuLpStub,
                    stuApplyStub,
                    rolloutStub,
                    teacherStub,
                    rewardStub,
                    MemorySegment.NULL,
                    dropStub,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            committed = true;
            return SynopResult.ok(new OpdTrainer(out.get(ValueLayout.ADDRESS, 0L), cbArena));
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
                NativeRl.SYNOP_RL_OPD_TRAINER_FREE.invokeExact(h);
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
            int status = (int) NativeRl.SYNOP_RL_OPD_TRAINER_STEP.invokeExact(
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
