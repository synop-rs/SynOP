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
 * Live Panama FFM callback-bridged Audio-LM OPD trainer ({@code SynopAudioLmOpdTrainerHandle}).
 */
public final class AudioLmOpdTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private AudioLmOpdTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<AudioLmOpdTrainer> create(
            AudioLmOpdConfig config,
            AudioLmVecCallback studentLogProbsFn,
            ApplyStepCallback studentApplyStepFn,
            AudioLmRolloutCallback rolloutFn,
            AudioLmVecCallback teacherLogProbsFn
    ) {
        return create(config, studentLogProbsFn, studentApplyStepFn, rolloutFn, teacherLogProbsFn, null, null);
    }

    public static SynopResult<AudioLmOpdTrainer> create(
            AudioLmOpdConfig config,
            AudioLmVecCallback studentLogProbsFn,
            ApplyStepCallback studentApplyStepFn,
            AudioLmRolloutCallback rolloutFn,
            AudioLmVecCallback teacherLogProbsFn,
            AudioLmVecCallback acousticRefLogProbsFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(studentLogProbsFn, "studentLogProbsFn");
        Objects.requireNonNull(studentApplyStepFn, "studentApplyStepFn");
        Objects.requireNonNull(rolloutFn, "rolloutFn");
        Objects.requireNonNull(teacherLogProbsFn, "teacherLogProbsFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.AUDIO_LM_OPD_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment studentStub = RlUpcalls.audioLmVecStub(arena, studentLogProbsFn);
            MemorySegment stepStub = RlUpcalls.applyStepStub(arena, studentApplyStepFn);
            MemorySegment rollStub = RlUpcalls.audioLmRolloutStub(arena, rolloutFn);
            MemorySegment teacherStub = RlUpcalls.audioLmVecStub(arena, teacherLogProbsFn);
            MemorySegment acousticRefStub = RlUpcalls.audioLmVecStub(arena, acousticRefLogProbsFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_AUDIO_LM_OPD_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    studentStub,
                    stepStub,
                    rollStub,
                    teacherStub,
                    acousticRefStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new AudioLmOpdTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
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
            int status = (int) NativeRlTrainers.SYNOP_RL_AUDIO_LM_OPD_TRAINER_STEP.invokeExact(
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
            throw new IllegalStateException("AudioLmOpdTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_AUDIO_LM_OPD_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
