package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.autograd.OptimizerConfigs.MuonConfig;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopMuonHandle} (Muon orthogonalized-momentum optimizer).
 */
public final class MuonOptimizer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private MuonOptimizer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /** Computes 5th-order Newton-Schulz orthogonalization of a row-major {@code [rows, cols]} matrix. */
    public static SynopResult<float[]> newtonSchulz5(
            float[] g, long rows, long cols, long steps, float eps) {
        try (Arena arena = Arena.ofConfined()) {
            long total = Math.multiplyExact(rows, cols);
            MemorySegment gSeg = g == null || g.length == 0
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, g);
            MemorySegment outSeg = total == 0L
                    ? MemorySegment.NULL
                    : arena.allocate(ValueLayout.JAVA_FLOAT, total);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_MUON_NEWTON_SCHULZ_5.invokeExact(
                    gSeg, rows, cols, steps, eps, outSeg, total);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(total == 0L ? new float[0] : outSeg.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<MuonOptimizer> create(MuonConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_MUON_NEW.invokeExact(cfgSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MuonOptimizer(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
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
                NativeAutograd.SYNOP_AUTOGRAD_MUON_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> stepCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_MUON_STEP_COUNT.invokeExact(rawHandle(), out);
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
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_MUON_STEP.invokeExact(
                    rawHandle(), pArr, gArr, count);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
