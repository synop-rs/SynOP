package rs.synop.rl;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeRl;
import rs.synop.rl.RlCallbacks.RewardSampleCallback;
import rs.synop.rl.RlStructs.TokenRolloutInput;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopCompositeRewardHandle} with live Panama {@code Linker.upcallStub}
 * reward callbacks. Owns a per-callback {@link Arena#ofShared()} list; on {@link #close()}, frees
 * the native Rust handle FIRST (allowing {@code drop_fn} to run while upcall stubs are alive),
 * then closes all callback arenas.
 */
public final class CompositeReward implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;
    private final List<Arena> callbackArenas = new ArrayList<>();

    private CompositeReward(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<CompositeReward> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeRl.SYNOP_RL_COMPOSITE_REWARD_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CompositeReward(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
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
                NativeRl.SYNOP_RL_COMPOSITE_REWARD_FREE.invokeExact(h);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            synchronized (callbackArenas) {
                for (Arena a : callbackArenas) {
                    if (a.scope().isAlive()) {
                        a.close();
                    }
                }
                callbackArenas.clear();
            }
        }
    }

    public SynopResult<Long> len() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeRl.SYNOP_RL_COMPOSITE_REWARD_LEN.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> addFn(String name, float weight, RewardSampleCallback cb) {
        return addFn(name, weight, cb, null);
    }

    public SynopResult<Void> addFn(
            String name, float weight, RewardSampleCallback cb, Runnable onDrop) {
        Arena cbArena = Arena.ofShared();
        boolean committed = false;
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment nameSeg = name == null
                    ? MemorySegment.NULL
                    : callArena.allocateFrom(name, StandardCharsets.UTF_8);
            MemorySegment cbStub = RlCallbacks.rewardStub(cbArena, cb);
            MemorySegment dropStub = RlCallbacks.dropStub(cbArena, onDrop);
            int status = (int) NativeRl.SYNOP_RL_COMPOSITE_REWARD_ADD_FN.invokeExact(
                    handle.get(), nameSeg, weight, cbStub, MemorySegment.NULL, dropStub);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            synchronized (callbackArenas) {
                callbackArenas.add(cbArena);
            }
            committed = true;
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        } finally {
            if (!committed && cbArena.scope().isAlive()) {
                cbArena.close();
            }
        }
    }

    public SynopResult<float[]> scoreTokens(List<TokenRolloutInput> samples) {
        try (Arena arena = Arena.ofConfined()) {
            int n = samples == null ? 0 : samples.size();
            long[] sampleIds = new long[n];
            long[] groupIds = new long[n];
            long[] promptLens = new long[n];
            long[] respLens = new long[n];
            long[] oldLpLens = new long[n];
            int pTotal = 0;
            int rTotal = 0;
            int oTotal = 0;
            boolean anyOldLp = false;
            for (int i = 0; i < n; i++) {
                TokenRolloutInput s = samples.get(i);
                sampleIds[i] = s.sampleId();
                groupIds[i] = s.groupId();
                int pl = s.promptIds() == null ? 0 : s.promptIds().length;
                int rl = s.responseIds() == null ? 0 : s.responseIds().length;
                int ol = s.oldLogProbs() == null ? 0 : s.oldLogProbs().length;
                promptLens[i] = pl;
                respLens[i] = rl;
                oldLpLens[i] = ol;
                pTotal += pl;
                rTotal += rl;
                oTotal += ol;
                if (s.oldLogProbs() != null) {
                    anyOldLp = true;
                }
            }
            int[] pFlat = new int[pTotal];
            int[] rFlat = new int[rTotal];
            float[] oFlat = anyOldLp ? new float[oTotal] : null;
            int pOff = 0;
            int rOff = 0;
            int oOff = 0;
            for (int i = 0; i < n; i++) {
                TokenRolloutInput s = samples.get(i);
                if (s.promptIds() != null && s.promptIds().length > 0) {
                    System.arraycopy(s.promptIds(), 0, pFlat, pOff, s.promptIds().length);
                    pOff += s.promptIds().length;
                }
                if (s.responseIds() != null && s.responseIds().length > 0) {
                    System.arraycopy(s.responseIds(), 0, rFlat, rOff, s.responseIds().length);
                    rOff += s.responseIds().length;
                }
                if (anyOldLp && s.oldLogProbs() != null && s.oldLogProbs().length > 0) {
                    System.arraycopy(s.oldLogProbs(), 0, oFlat, oOff, s.oldLogProbs().length);
                    oOff += s.oldLogProbs().length;
                }
            }
            MemorySegment oldLpSeg = anyOldLp ? Rl.allocFloats(arena, oFlat) : MemorySegment.NULL;
            MemorySegment oldLpLensSeg = anyOldLp ? Rl.allocLongs(arena, oldLpLens) : MemorySegment.NULL;
            MemorySegment outScores = n > 0
                    ? arena.allocate(ValueLayout.JAVA_FLOAT, n)
                    : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_COMPOSITE_REWARD_SCORE_TOKENS.invokeExact(
                    handle.get(),
                    Rl.allocLongs(arena, sampleIds),
                    Rl.allocLongs(arena, groupIds),
                    Rl.allocInts(arena, pFlat),
                    Rl.allocLongs(arena, promptLens),
                    Rl.allocInts(arena, rFlat),
                    Rl.allocLongs(arena, respLens),
                    oldLpSeg,
                    oldLpLensSeg,
                    (long) n,
                    outScores);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(n == 0 ? new float[0] : outScores.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
