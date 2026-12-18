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
 * Live Panama FFM callback-bridged Audio-LM GRPO trainer ({@code SynopAudioLmGrpoTrainerHandle}).
 */
public final class AudioLmGrpoTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private AudioLmGrpoTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<AudioLmGrpoTrainer> create(
            AudioLmGrpoConfig config,
            AudioLmVecCallback policyLogProbsFn,
            ApplyStepCallback policyApplyStepFn,
            AudioLmRolloutCallback rolloutFn,
            AudioLmRewardCallback rewardFn
    ) {
        return create(config, policyLogProbsFn, policyApplyStepFn, rolloutFn, rewardFn, null, null);
    }

    public static SynopResult<AudioLmGrpoTrainer> create(
            AudioLmGrpoConfig config,
            AudioLmVecCallback policyLogProbsFn,
            ApplyStepCallback policyApplyStepFn,
            AudioLmRolloutCallback rolloutFn,
            AudioLmRewardCallback rewardFn,
            AudioLmVecCallback refLogProbsFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(policyLogProbsFn, "policyLogProbsFn");
        Objects.requireNonNull(policyApplyStepFn, "policyApplyStepFn");
        Objects.requireNonNull(rolloutFn, "rolloutFn");
        Objects.requireNonNull(rewardFn, "rewardFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.AUDIO_LM_GRPO_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment lpStub = RlUpcalls.audioLmVecStub(arena, policyLogProbsFn);
            MemorySegment stepStub = RlUpcalls.applyStepStub(arena, policyApplyStepFn);
            MemorySegment rollStub = RlUpcalls.audioLmRolloutStub(arena, rolloutFn);
            MemorySegment rewStub = RlUpcalls.audioLmRewardStub(arena, rewardFn);
            MemorySegment refStub = RlUpcalls.audioLmVecStub(arena, refLogProbsFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_AUDIO_LM_GRPO_TRAINER_NEW.invokeExact(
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
            return SynopResult.ok(new AudioLmGrpoTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step(List<RolloutPrompt> prompts) {
        ensureOpen();
        Objects.requireNonNull(prompts, "prompts");
        int n = prompts.size();
        long[] ids = new long[n];
        long[] tokenLens = new long[n];
        int totalToks = 0;
        for (int i = 0; i < n; i++) {
            RolloutPrompt p = prompts.get(i);
            ids[i] = p.promptId();
            int len = p.tokenIds() == null ? 0 : p.tokenIds().length;
            tokenLens[i] = len;
            totalToks += len;
        }
        int[] toksFlat = new int[totalToks];
        int off = 0;
        for (int i = 0; i < n; i++) {
            int[] toks = prompts.get(i).tokenIds();
            if (toks != null && toks.length > 0) {
                System.arraycopy(toks, 0, toksFlat, off, toks.length);
                off += toks.length;
            }
        }
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRlTrainers.SYNOP_RL_AUDIO_LM_GRPO_TRAINER_STEP.invokeExact(
                    handle,
                    RlUpcalls.allocLongs(callArena, ids),
                    RlUpcalls.allocInts(callArena, toksFlat),
                    RlUpcalls.allocLongs(callArena, tokenLens),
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
            throw new IllegalStateException("AudioLmGrpoTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_AUDIO_LM_GRPO_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
