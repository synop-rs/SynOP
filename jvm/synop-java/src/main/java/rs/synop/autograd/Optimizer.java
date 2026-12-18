package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.autograd.OptimizerConfigs.AdadeltaConfig;
import rs.synop.autograd.OptimizerConfigs.AdafactorConfig;
import rs.synop.autograd.OptimizerConfigs.AdagradConfig;
import rs.synop.autograd.OptimizerConfigs.AdamConfig;
import rs.synop.autograd.OptimizerConfigs.AdamWConfig;
import rs.synop.autograd.OptimizerConfigs.LionConfig;
import rs.synop.autograd.OptimizerConfigs.NAdamConfig;
import rs.synop.autograd.OptimizerConfigs.RAdamConfig;
import rs.synop.autograd.OptimizerConfigs.RmspropConfig;
import rs.synop.autograd.OptimizerConfigs.SgdConfig;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopOptimizerHandle} covering the 10 standard first-order optimizers
 * (AdamW, Adam, SGD, RMSprop, Adagrad, Adadelta, NAdam, RAdam, Lion, Adafactor).
 */
public final class Optimizer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private Optimizer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    private static SynopResult<Optimizer> createWithCfg(
            MethodHandle ctor, Tensor[] params, MemorySegment cfgSeg, Arena arena) {
        try {
            long count = params == null ? 0L : params.length;
            MemorySegment paramArr = TensorBridge.allocateHandleArray(arena, params);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) ctor.invokeExact(paramArr, count, cfgSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Optimizer(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Optimizer> adamW(Tensor[] params, AdamWConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            return createWithCfg(NativeAutograd.SYNOP_AUTOGRAD_ADAMW_NEW, params, cfgSeg, arena);
        }
    }

    public static SynopResult<Optimizer> adamWWithParamGroups(
            Tensor[] params, ParamGroup[] groups, AdamWConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            long paramCount = params == null ? 0L : params.length;
            MemorySegment paramArr = TensorBridge.allocateHandleArray(arena, params);
            long groupCount = groups == null ? 0L : groups.length;
            MemorySegment groupArr = groupCount == 0L
                    ? MemorySegment.NULL
                    : arena.allocate(ValueLayout.ADDRESS, groupCount);
            if (groups != null) {
                for (int i = 0; i < groups.length; i++) {
                    groupArr.setAtIndex(
                            ValueLayout.ADDRESS,
                            i,
                            groups[i] == null ? MemorySegment.NULL : groups[i].rawHandle());
                }
            }
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_ADAMW_WITH_PARAM_GROUPS.invokeExact(
                    paramArr, paramCount, groupArr, groupCount, cfgSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Optimizer(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Optimizer> adam(Tensor[] params, AdamConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            return createWithCfg(NativeAutograd.SYNOP_AUTOGRAD_ADAM_NEW, params, cfgSeg, arena);
        }
    }

    public static SynopResult<Optimizer> sgd(Tensor[] params, SgdConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            return createWithCfg(NativeAutograd.SYNOP_AUTOGRAD_SGD_NEW, params, cfgSeg, arena);
        }
    }

    public static SynopResult<Optimizer> rmsprop(Tensor[] params, RmspropConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            return createWithCfg(NativeAutograd.SYNOP_AUTOGRAD_RMSPROP_NEW, params, cfgSeg, arena);
        }
    }

    public static SynopResult<Optimizer> adagrad(Tensor[] params, AdagradConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            return createWithCfg(NativeAutograd.SYNOP_AUTOGRAD_ADAGRAD_NEW, params, cfgSeg, arena);
        }
    }

    public static SynopResult<Optimizer> adadelta(Tensor[] params, AdadeltaConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            return createWithCfg(NativeAutograd.SYNOP_AUTOGRAD_ADADELTA_NEW, params, cfgSeg, arena);
        }
    }

    public static SynopResult<Optimizer> nAdam(Tensor[] params, NAdamConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            return createWithCfg(NativeAutograd.SYNOP_AUTOGRAD_NADAM_NEW, params, cfgSeg, arena);
        }
    }

    public static SynopResult<Optimizer> rAdam(Tensor[] params, RAdamConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            return createWithCfg(NativeAutograd.SYNOP_AUTOGRAD_RADAM_NEW, params, cfgSeg, arena);
        }
    }

    public static SynopResult<Optimizer> lion(Tensor[] params, LionConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            return createWithCfg(NativeAutograd.SYNOP_AUTOGRAD_LION_NEW, params, cfgSeg, arena);
        }
    }

    public static SynopResult<Optimizer> adafactor(Tensor[] params, AdafactorConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            return createWithCfg(NativeAutograd.SYNOP_AUTOGRAD_ADAFACTOR_NEW, params, cfgSeg, arena);
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    public MemorySegment rawHandle() {
        return handle.get();
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeAutograd.SYNOP_AUTOGRAD_OPTIMIZER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Float> lr() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_OPTIMIZER_LR.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> setLr(float lr) {
        try {
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_OPTIMIZER_SET_LR.invokeExact(rawHandle(), lr);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> setGroupLr(long groupIdx, float lr) {
        try {
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_OPTIMIZER_SET_GROUP_LR.invokeExact(
                    rawHandle(), groupIdx, lr);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> stepCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_OPTIMIZER_STEP_COUNT.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> stateNumel() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_OPTIMIZER_STATE_NUMEL.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> step(Tensor[] params, Tensor[] grads) {
        if (params != null && grads != null && params.length != grads.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "params.length (" + params.length + ") != grads.length (" + grads.length + ")");
        }
        try (Arena arena = Arena.ofConfined()) {
            long count = params == null ? 0L : params.length;
            MemorySegment pArr = TensorBridge.allocateHandleArray(arena, params);
            MemorySegment gArr = TensorBridge.allocateHandleArray(arena, grads);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_OPTIMIZER_STEP.invokeExact(
                    rawHandle(), pArr, gArr, count);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Float> stepVerified(Tensor[] params, Tensor[] grads, float clipMaxNorm) {
        if (params != null && grads != null && params.length != grads.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "params.length (" + params.length + ") != grads.length (" + grads.length + ")");
        }
        try (Arena arena = Arena.ofConfined()) {
            long count = params == null ? 0L : params.length;
            MemorySegment pArr = TensorBridge.allocateHandleArray(arena, params);
            MemorySegment gArr = TensorBridge.allocateHandleArray(arena, grads);
            MemorySegment outNorm = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_OPTIMIZER_STEP_VERIFIED.invokeExact(
                    rawHandle(), pArr, gArr, count, clipMaxNorm, outNorm);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outNorm.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<OptimizerStateDict> stateDict() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_OPTIMIZER_STATE_DICT.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new OptimizerStateDict(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> loadStateDict(OptimizerStateDict state) {
        try {
            MemorySegment sPtr = state == null ? MemorySegment.NULL : state.rawHandle();
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_OPTIMIZER_LOAD_STATE_DICT.invokeExact(
                    rawHandle(), sPtr);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
