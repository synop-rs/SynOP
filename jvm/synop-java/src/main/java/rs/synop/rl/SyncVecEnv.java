package rs.synop.rl;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeRl;
import rs.synop.rl.RlCallbacks.EnvResetCallback;
import rs.synop.rl.RlCallbacks.EnvStepCallback;
import rs.synop.rl.RlStructs.EnvStepInfo;
import rs.synop.rl.RlStructs.VecEnvStepResult;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopSyncVecEnvHandle} bridged via Panama {@code Linker.upcallStub}.
 * On {@link #close()}, frees the native Rust handle FIRST (invoking {@code drop_fn} while upcall
 * stubs are alive), then closes the owned callback {@link Arena}.
 */
public final class SyncVecEnv implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;
    private final AtomicReference<Arena> callbackArena;
    private final int numEnvsCached;
    private final int obsDimCached;

    private SyncVecEnv(MemorySegment rawHandle, Arena callbackArena, int numEnvs, int obsDim) {
        this.handle = new AtomicReference<>(rawHandle);
        this.callbackArena = new AtomicReference<>(callbackArena);
        this.numEnvsCached = numEnvs;
        this.obsDimCached = obsDim;
    }

    public static SynopResult<SyncVecEnv> create(
            int numEnvs,
            int obsDim,
            int actionDim,
            EnvResetCallback resetFn,
            EnvStepCallback stepFn) {
        return create(numEnvs, obsDim, actionDim, resetFn, stepFn, null);
    }

    public static SynopResult<SyncVecEnv> create(
            int numEnvs,
            int obsDim,
            int actionDim,
            EnvResetCallback resetFn,
            EnvStepCallback stepFn,
            Runnable onDrop) {
        Arena cbArena = Arena.ofShared();
        boolean committed = false;
        try (Arena callArena = Arena.ofConfined()) {
            MemorySegment resetStub = RlCallbacks.envResetStub(cbArena, resetFn);
            MemorySegment stepStub = RlCallbacks.envStepStub(cbArena, stepFn);
            MemorySegment dropStub = RlCallbacks.dropStub(cbArena, onDrop);
            MemorySegment out = callArena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeRl.SYNOP_RL_SYNC_VEC_ENV_NEW.invokeExact(
                    (long) numEnvs,
                    (long) obsDim,
                    (long) actionDim,
                    resetStub,
                    stepStub,
                    MemorySegment.NULL,
                    dropStub,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            committed = true;
            return SynopResult.ok(new SyncVecEnv(
                    out.get(ValueLayout.ADDRESS, 0L), cbArena, numEnvs, obsDim));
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
                NativeRl.SYNOP_RL_SYNC_VEC_ENV_FREE.invokeExact(h);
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

    public SynopResult<Long> numEnvs() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeRl.SYNOP_RL_SYNC_VEC_ENV_NUM_ENVS.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> obsDim() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeRl.SYNOP_RL_SYNC_VEC_ENV_OBS_DIM.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> actionDim() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeRl.SYNOP_RL_SYNC_VEC_ENV_ACTION_DIM.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<float[]> resetAll(Long seed) {
        try (Arena arena = Arena.ofConfined()) {
            long totalObs = (long) numEnvsCached * obsDimCached;
            MemorySegment outObs = arena.allocate(ValueLayout.JAVA_FLOAT, totalObs);
            boolean hasSeed = seed != null;
            long seedVal = hasSeed ? seed : 0L;
            int status = (int) NativeRl.SYNOP_RL_SYNC_VEC_ENV_RESET_ALL.invokeExact(
                    handle.get(),
                    hasSeed,
                    seedVal,
                    outObs,
                    totalObs);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outObs.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<VecEnvStepResult> stepAll(float[] actionsFlat) {
        try (Arena arena = Arena.ofConfined()) {
            long actLen = actionsFlat == null ? 0L : actionsFlat.length;
            long totalObs = (long) numEnvsCached * obsDimCached;
            MemorySegment actSeg = Rl.allocFloats(arena, actionsFlat);
            MemorySegment outObs = arena.allocate(ValueLayout.JAVA_FLOAT, totalObs);
            MemorySegment outSteps = arena.allocate(NativeRl.ENV_STEP_INFO_LAYOUT, numEnvsCached);
            int status = (int) NativeRl.SYNOP_RL_SYNC_VEC_ENV_STEP_ALL.invokeExact(
                    handle.get(),
                    actSeg,
                    actLen,
                    outObs,
                    totalObs,
                    outSteps,
                    (long) numEnvsCached);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long stride = NativeRl.ENV_STEP_INFO_LAYOUT.byteSize();
            EnvStepInfo[] steps = new EnvStepInfo[numEnvsCached];
            for (int i = 0; i < numEnvsCached; i++) {
                steps[i] = EnvStepInfo.fromNative(outSteps, i * stride);
            }
            return SynopResult.ok(new VecEnvStepResult(
                    outObs.toArray(ValueLayout.JAVA_FLOAT), steps));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
