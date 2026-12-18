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
import rs.synop.rl.RlStructs.DpoConfig;
import rs.synop.rl.RlStructs.KtoSample;
import rs.synop.rl.RlStructs.PreferencePair;
import rs.synop.rl.RlStructs.RlStepSummary;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Live callback-bridged RAII wrapper over {@code SynopDpoTrainerHandle} supporting both
 * preference-pair ({@link #step}) and KTO ({@link #ktoStep}) updates.
 */
public final class DpoTrainer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;
    private final AtomicReference<Arena> callbackArena;

    private DpoTrainer(MemorySegment rawHandle, Arena callbackArena) {
        this.handle = new AtomicReference<>(rawHandle);
        this.callbackArena = new AtomicReference<>(callbackArena);
    }

    public static SynopResult<DpoTrainer> create(
            DpoConfig config,
            SampleVecCallback policyLogProbsFn,
            ApplyStepCallback policyApplyStepFn,
            SampleVecCallback refLogProbsFn,
            Runnable onDrop) {
        Arena cbArena = Arena.ofShared();
        boolean committed = false;
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(callArena);
            MemorySegment lpStub = RlCallbacks.sampleVecStub(cbArena, policyLogProbsFn);
            MemorySegment applyStub = RlCallbacks.applyStepStub(cbArena, policyApplyStepFn);
            MemorySegment refStub = RlCallbacks.sampleVecStub(cbArena, refLogProbsFn);
            MemorySegment dropStub = RlCallbacks.dropStub(cbArena, onDrop);
            MemorySegment out = callArena.allocate(ValueLayout.ADDRESS);

            int status = (int) NativeRl.SYNOP_RL_DPO_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    lpStub,
                    applyStub,
                    refStub,
                    MemorySegment.NULL,
                    dropStub,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            committed = true;
            return SynopResult.ok(new DpoTrainer(out.get(ValueLayout.ADDRESS, 0L), cbArena));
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
                NativeRl.SYNOP_RL_DPO_TRAINER_FREE.invokeExact(h);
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
            boolean hasChosenRef = n > 0;
            boolean hasRejectedRef = n > 0;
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
                if (p.chosenRefLogProbs() == null) {
                    hasChosenRef = false;
                }
                if (p.rejectedRefLogProbs() == null) {
                    hasRejectedRef = false;
                }
            }
            int[] pFlat = new int[pTotal];
            int[] cFlat = new int[cTotal];
            int[] rFlat = new int[rTotal];
            float[] cRefFlat = hasChosenRef ? new float[cTotal] : null;
            float[] rRefFlat = hasRejectedRef ? new float[rTotal] : null;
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
                    if (hasChosenRef) {
                        System.arraycopy(p.chosenRefLogProbs(), 0, cRefFlat, cOff, p.chosenIds().length);
                    }
                    cOff += p.chosenIds().length;
                }
                if (p.rejectedIds() != null && p.rejectedIds().length > 0) {
                    System.arraycopy(p.rejectedIds(), 0, rFlat, rOff, p.rejectedIds().length);
                    if (hasRejectedRef) {
                        System.arraycopy(p.rejectedRefLogProbs(), 0, rRefFlat, rOff, p.rejectedIds().length);
                    }
                    rOff += p.rejectedIds().length;
                }
            }
            MemorySegment cRefSeg = hasChosenRef ? Rl.allocFloats(arena, cRefFlat) : MemorySegment.NULL;
            MemorySegment rRefSeg = hasRejectedRef ? Rl.allocFloats(arena, rRefFlat) : MemorySegment.NULL;
            MemorySegment out = arena.allocate(NativeRl.RL_STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_DPO_TRAINER_STEP.invokeExact(
                    handle.get(),
                    Rl.allocLongs(arena, promptIds),
                    Rl.allocInts(arena, pFlat),
                    Rl.allocLongs(arena, promptLens),
                    Rl.allocInts(arena, cFlat),
                    cRefSeg,
                    Rl.allocLongs(arena, chosenLens),
                    Rl.allocInts(arena, rFlat),
                    rRefSeg,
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

    public SynopResult<RlStepSummary> ktoStep(List<KtoSample> samples) {
        try (Arena arena = Arena.ofConfined()) {
            int n = samples == null ? 0 : samples.size();
            long[] promptIds = new long[n];
            long[] promptLens = new long[n];
            long[] respLens = new long[n];
            byte[] desirable = new byte[n];
            int pTotal = 0;
            int rTotal = 0;
            boolean hasRef = n > 0;
            for (int i = 0; i < n; i++) {
                KtoSample s = samples.get(i);
                promptIds[i] = s.promptId();
                int pl = s.promptTokens() == null ? 0 : s.promptTokens().length;
                int rl = s.responseIds() == null ? 0 : s.responseIds().length;
                promptLens[i] = pl;
                respLens[i] = rl;
                desirable[i] = (byte) (s.desirable() ? 1 : 0);
                pTotal += pl;
                rTotal += rl;
                if (s.refLogProbs() == null) {
                    hasRef = false;
                }
            }
            int[] pFlat = new int[pTotal];
            int[] rFlat = new int[rTotal];
            float[] refFlat = hasRef ? new float[rTotal] : null;
            int pOff = 0;
            int rOff = 0;
            for (int i = 0; i < n; i++) {
                KtoSample s = samples.get(i);
                if (s.promptTokens() != null && s.promptTokens().length > 0) {
                    System.arraycopy(s.promptTokens(), 0, pFlat, pOff, s.promptTokens().length);
                    pOff += s.promptTokens().length;
                }
                if (s.responseIds() != null && s.responseIds().length > 0) {
                    System.arraycopy(s.responseIds(), 0, rFlat, rOff, s.responseIds().length);
                    if (hasRef) {
                        System.arraycopy(s.refLogProbs(), 0, refFlat, rOff, s.responseIds().length);
                    }
                    rOff += s.responseIds().length;
                }
            }
            MemorySegment refSeg = hasRef ? Rl.allocFloats(arena, refFlat) : MemorySegment.NULL;
            MemorySegment out = arena.allocate(NativeRl.RL_STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_DPO_TRAINER_KTO_STEP.invokeExact(
                    handle.get(),
                    Rl.allocLongs(arena, promptIds),
                    Rl.allocInts(arena, pFlat),
                    Rl.allocLongs(arena, promptLens),
                    Rl.allocInts(arena, rFlat),
                    refSeg,
                    Rl.allocLongs(arena, respLens),
                    Rl.allocBytes(arena, desirable),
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
