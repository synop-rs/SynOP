package rs.synop.rl;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeRl;
import rs.synop.rl.RlCallbacks.ApplyStepCallback;
import rs.synop.rl.RlCallbacks.SampleVecCallback;
import rs.synop.rl.RlStructs.PreferencePair;
import rs.synop.rl.RlStructs.RewardConfig;
import rs.synop.rl.RlStructs.RlStepSummary;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Live callback-bridged RAII wrapper over {@code SynopRewardTrainerHandle}.
 */
public final class RewardTrainer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;
    private final AtomicReference<Arena> callbackArena;

    private RewardTrainer(MemorySegment rawHandle, Arena callbackArena) {
        this.handle = new AtomicReference<>(rawHandle);
        this.callbackArena = new AtomicReference<>(callbackArena);
    }

    public static SynopResult<RewardTrainer> create(
            RewardConfig config,
            SampleVecCallback modelLogProbsFn,
            SampleVecCallback modelValuesFn,
            ApplyStepCallback modelApplyStepFn,
            Runnable onDrop) {
        Arena cbArena = Arena.ofShared();
        boolean committed = false;
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(callArena);
            MemorySegment lpStub = RlCallbacks.sampleVecStub(cbArena, modelLogProbsFn);
            MemorySegment valStub = RlCallbacks.sampleVecStub(cbArena, modelValuesFn);
            MemorySegment applyStub = RlCallbacks.applyStepStub(cbArena, modelApplyStepFn);
            MemorySegment dropStub = RlCallbacks.dropStub(cbArena, onDrop);
            MemorySegment out = callArena.allocate(ValueLayout.ADDRESS);

            int status = (int) NativeRl.SYNOP_RL_REWARD_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    lpStub,
                    valStub,
                    applyStub,
                    MemorySegment.NULL,
                    dropStub,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            committed = true;
            return SynopResult.ok(new RewardTrainer(out.get(ValueLayout.ADDRESS, 0L), cbArena));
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
                NativeRl.SYNOP_RL_REWARD_TRAINER_FREE.invokeExact(h);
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

    public SynopResult<RlStepSummary> step(List<PreferencePair> pairs) {
        try (Arena arena = Arena.ofConfined()) {
            int n = pairs == null ? 0 : pairs.size();
            long[] promptIds = new long[n];
            long[] promptLens = new long[n];
            long[] chosenLens = new long[n];
            long[] rejectedLens = new long[n];
            int pTotal = 0;
            int cTotal = 0;
            int rTotal = 0;
            for (int i = 0; i < n; i++) {
                PreferencePair p = pairs.get(i);
                promptIds[i] = p.promptId();
                int pl = p.promptTokens() == null ? 0 : p.promptTokens().length;
                int cl = p.chosenIds() == null ? 0 : p.chosenIds().length;
                int rl = p.rejectedIds() == null ? 0 : p.rejectedIds().length;
                promptLens[i] = pl;
                chosenLens[i] = cl;
                rejectedLens[i] = rl;
                pTotal += pl;
                cTotal += cl;
                rTotal += rl;
            }
            int[] pFlat = new int[pTotal];
            int[] cFlat = new int[cTotal];
            int[] rFlat = new int[rTotal];
            int pOff = 0;
            int cOff = 0;
            int rOff = 0;
            for (int i = 0; i < n; i++) {
                PreferencePair p = pairs.get(i);
                if (p.promptTokens() != null && p.promptTokens().length > 0) {
                    System.arraycopy(p.promptTokens(), 0, pFlat, pOff, p.promptTokens().length);
                    pOff += p.promptTokens().length;
                }
                if (p.chosenIds() != null && p.chosenIds().length > 0) {
                    System.arraycopy(p.chosenIds(), 0, cFlat, cOff, p.chosenIds().length);
                    cOff += p.chosenIds().length;
                }
                if (p.rejectedIds() != null && p.rejectedIds().length > 0) {
                    System.arraycopy(p.rejectedIds(), 0, rFlat, rOff, p.rejectedIds().length);
                    rOff += p.rejectedIds().length;
                }
            }
            MemorySegment out = arena.allocate(NativeRl.RL_STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_REWARD_TRAINER_STEP.invokeExact(
                    handle.get(),
                    Rl.allocLongs(arena, promptIds),
                    Rl.allocInts(arena, pFlat),
                    Rl.allocLongs(arena, promptLens),
                    Rl.allocInts(arena, cFlat),
                    Rl.allocLongs(arena, chosenLens),
                    Rl.allocInts(arena, rFlat),
                    Rl.allocLongs(arena, rejectedLens),
                    (long) n,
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
