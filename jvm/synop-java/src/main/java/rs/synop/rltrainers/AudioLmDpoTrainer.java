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
 * Live Panama FFM callback-bridged Audio-LM DPO trainer ({@code SynopAudioLmDpoTrainerHandle}).
 */
public final class AudioLmDpoTrainer implements AutoCloseable {
    private final Arena arena;
    private MemorySegment handle;
    private boolean closed;

    private AudioLmDpoTrainer(Arena arena, MemorySegment handle) {
        this.arena = arena;
        this.handle = handle;
    }

    public static SynopResult<AudioLmDpoTrainer> create(
            AudioLmDpoConfig config,
            AudioLmVecCallback policyLogProbsFn,
            ApplyStepCallback policyApplyStepFn
    ) {
        return create(config, policyLogProbsFn, policyApplyStepFn, null, null);
    }

    public static SynopResult<AudioLmDpoTrainer> create(
            AudioLmDpoConfig config,
            AudioLmVecCallback policyLogProbsFn,
            ApplyStepCallback policyApplyStepFn,
            AudioLmVecCallback refLogProbsFn,
            Runnable onDrop
    ) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(policyLogProbsFn, "policyLogProbsFn");
        Objects.requireNonNull(policyApplyStepFn, "policyApplyStepFn");

        Arena arena = Arena.ofShared();
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = callArena.allocate(NativeRlTrainers.AUDIO_LM_DPO_CONFIG_LAYOUT);
            config.writeTo(cfgSeg);
            MemorySegment outHandle = callArena.allocate(ValueLayout.ADDRESS);

            MemorySegment lpStub = RlUpcalls.audioLmVecStub(arena, policyLogProbsFn);
            MemorySegment stepStub = RlUpcalls.applyStepStub(arena, policyApplyStepFn);
            MemorySegment refStub = RlUpcalls.audioLmVecStub(arena, refLogProbsFn);
            MemorySegment dropStub = RlUpcalls.dropStub(arena, onDrop);

            int status = (int) NativeRlTrainers.SYNOP_RL_AUDIO_LM_DPO_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    lpStub,
                    stepStub,
                    refStub,
                    MemorySegment.NULL,
                    dropStub,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                arena.close();
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new AudioLmDpoTrainer(arena, outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            arena.close();
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RlStepSummary> step(List<AudioLmDpoPairInput> pairs) {
        ensureOpen();
        Objects.requireNonNull(pairs, "pairs");
        int n = pairs.size();
        long[] promptIds = new long[n];
        long[] chosenTextLens = new long[n];
        long[] chosenAudioFrames = new long[n];
        long[] rejectedTextLens = new long[n];
        long[] rejectedAudioFrames = new long[n];
        int totalCt = 0;
        int totalCa = 0;
        int totalRt = 0;
        int totalRa = 0;
        for (int i = 0; i < n; i++) {
            AudioLmDpoPairInput p = pairs.get(i);
            promptIds[i] = p.promptId();
            int ctl = p.chosenTextIds() == null ? 0 : p.chosenTextIds().length;
            int rtl = p.rejectedTextIds() == null ? 0 : p.rejectedTextIds().length;
            int cal = p.chosenCodebookTokensFlat() == null ? 0 : p.chosenCodebookTokensFlat().length;
            int ral = p.rejectedCodebookTokensFlat() == null ? 0 : p.rejectedCodebookTokensFlat().length;
            chosenTextLens[i] = ctl;
            chosenAudioFrames[i] = p.chosenAudioFrames();
            rejectedTextLens[i] = rtl;
            rejectedAudioFrames[i] = p.rejectedAudioFrames();
            totalCt += ctl;
            totalCa += cal;
            totalRt += rtl;
            totalRa += ral;
        }
        int[] ctFlat = new int[totalCt];
        int[] caFlat = new int[totalCa];
        int[] rtFlat = new int[totalRt];
        int[] raFlat = new int[totalRa];
        int ctOff = 0;
        int caOff = 0;
        int rtOff = 0;
        int raOff = 0;
        for (int i = 0; i < n; i++) {
            AudioLmDpoPairInput p = pairs.get(i);
            if (p.chosenTextIds() != null && p.chosenTextIds().length > 0) {
                System.arraycopy(p.chosenTextIds(), 0, ctFlat, ctOff, p.chosenTextIds().length);
                ctOff += p.chosenTextIds().length;
            }
            if (p.chosenCodebookTokensFlat() != null && p.chosenCodebookTokensFlat().length > 0) {
                System.arraycopy(
                        p.chosenCodebookTokensFlat(), 0, caFlat, caOff, p.chosenCodebookTokensFlat().length);
                caOff += p.chosenCodebookTokensFlat().length;
            }
            if (p.rejectedTextIds() != null && p.rejectedTextIds().length > 0) {
                System.arraycopy(p.rejectedTextIds(), 0, rtFlat, rtOff, p.rejectedTextIds().length);
                rtOff += p.rejectedTextIds().length;
            }
            if (p.rejectedCodebookTokensFlat() != null && p.rejectedCodebookTokensFlat().length > 0) {
                System.arraycopy(
                        p.rejectedCodebookTokensFlat(), 0, raFlat, raOff, p.rejectedCodebookTokensFlat().length);
                raOff += p.rejectedCodebookTokensFlat().length;
            }
        }
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment outSummary = callArena.allocate(NativeRlTrainers.STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRlTrainers.SYNOP_RL_AUDIO_LM_DPO_TRAINER_STEP.invokeExact(
                    handle,
                    RlUpcalls.allocLongs(callArena, promptIds),
                    RlUpcalls.allocInts(callArena, ctFlat),
                    RlUpcalls.allocLongs(callArena, chosenTextLens),
                    RlUpcalls.allocInts(callArena, caFlat),
                    RlUpcalls.allocLongs(callArena, chosenAudioFrames),
                    RlUpcalls.allocInts(callArena, rtFlat),
                    RlUpcalls.allocLongs(callArena, rejectedTextLens),
                    RlUpcalls.allocInts(callArena, raFlat),
                    RlUpcalls.allocLongs(callArena, rejectedAudioFrames),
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
            throw new IllegalStateException("AudioLmDpoTrainer is already closed");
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
                NativeRlTrainers.SYNOP_RL_AUDIO_LM_DPO_TRAINER_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            arena.close();
        }
    }
}
