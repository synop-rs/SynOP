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
import rs.synop.rl.RlStructs.RlStepSummary;
import rs.synop.rl.RlStructs.SftConfig;
import rs.synop.rl.RlStructs.SftSample;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Live callback-bridged RAII wrapper over {@code SynopSftTrainerHandle}.
 */
public final class SftTrainer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;
    private final AtomicReference<Arena> callbackArena;

    private SftTrainer(MemorySegment rawHandle, Arena callbackArena) {
        this.handle = new AtomicReference<>(rawHandle);
        this.callbackArena = new AtomicReference<>(callbackArena);
    }

    public static SynopResult<SftTrainer> create(
            SftConfig config,
            SampleVecCallback policyLogProbsFn,
            ApplyStepCallback policyApplyStepFn,
            Runnable onDrop) {
        Arena cbArena = Arena.ofShared();
        boolean committed = false;
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(callArena);
            MemorySegment lpStub = RlCallbacks.sampleVecStub(cbArena, policyLogProbsFn);
            MemorySegment applyStub = RlCallbacks.applyStepStub(cbArena, policyApplyStepFn);
            MemorySegment dropStub = RlCallbacks.dropStub(cbArena, onDrop);
            MemorySegment out = callArena.allocate(ValueLayout.ADDRESS);

            int status = (int) NativeRl.SYNOP_RL_SFT_TRAINER_NEW.invokeExact(
                    cfgSeg,
                    lpStub,
                    applyStub,
                    MemorySegment.NULL,
                    dropStub,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            committed = true;
            return SynopResult.ok(new SftTrainer(out.get(ValueLayout.ADDRESS, 0L), cbArena));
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
                NativeRl.SYNOP_RL_SFT_TRAINER_FREE.invokeExact(h);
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

    public SynopResult<RlStepSummary> step(List<SftSample> samples) {
        try (Arena arena = Arena.ofConfined()) {
            int n = samples == null ? 0 : samples.size();
            long[] inLens = new long[n];
            long[] tgtLens = new long[n];
            int inTotal = 0;
            int tgtTotal = 0;
            for (int i = 0; i < n; i++) {
                SftSample s = samples.get(i);
                int il = s.inputIds() == null ? 0 : s.inputIds().length;
                int tl = s.targetIds() == null ? 0 : s.targetIds().length;
                inLens[i] = il;
                tgtLens[i] = tl;
                inTotal += il;
                tgtTotal += tl;
            }
            int[] inFlat = new int[inTotal];
            int[] tgtFlat = new int[tgtTotal];
            byte[] maskFlat = new byte[tgtTotal];
            int inOff = 0;
            int tgtOff = 0;
            for (int i = 0; i < n; i++) {
                SftSample s = samples.get(i);
                if (s.inputIds() != null && s.inputIds().length > 0) {
                    System.arraycopy(s.inputIds(), 0, inFlat, inOff, s.inputIds().length);
                    inOff += s.inputIds().length;
                }
                if (s.targetIds() != null && s.targetIds().length > 0) {
                    System.arraycopy(s.targetIds(), 0, tgtFlat, tgtOff, s.targetIds().length);
                    if (s.lossMask() != null && s.lossMask().length == s.targetIds().length) {
                        System.arraycopy(s.lossMask(), 0, maskFlat, tgtOff, s.targetIds().length);
                    }
                    tgtOff += s.targetIds().length;
                }
            }
            MemorySegment out = arena.allocate(NativeRl.RL_STEP_SUMMARY_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_SFT_TRAINER_STEP.invokeExact(
                    handle.get(),
                    Rl.allocInts(arena, inFlat),
                    Rl.allocLongs(arena, inLens),
                    Rl.allocInts(arena, tgtFlat),
                    Rl.allocBytes(arena, maskFlat),
                    Rl.allocLongs(arena, tgtLens),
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
