package rs.synop.inspect;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.inspect.InspectTypes.GradSnrInfo;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeInspect;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopGradSnrAnalyzerHandle} (streaming gradient SNR analyzer).
 */
public final class GradSnrAnalyzer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GradSnrAnalyzer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GradSnrAnalyzer> create(double eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeInspect.SYNOP_INSPECT_GRAD_SNR_NEW.invokeExact(eps, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GradSnrAnalyzer(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeInspect.SYNOP_INSPECT_GRAD_SNR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> observe(int pathId, Tensor grad) {
        try {
            int status = (int) NativeInspect.SYNOP_INSPECT_GRAD_SNR_OBSERVE.invokeExact(
                    rawHandle(), pathId, TensorBridge.unwrap(grad));
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<GradSnrInfo> finalizePath(int pathId, double paramL2Norm, double lrHint) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeInspect.GRAD_SNR_INFO_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_GRAD_SNR_FINALIZE_PATH.invokeExact(
                    rawHandle(), pathId, paramL2Norm, lrHint, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GradSnrInfo(
                    (double) NativeInspect.VH_GSNR_MEAN_GRAD_L2.get(out, 0L),
                    (double) NativeInspect.VH_GSNR_NOISE_STD_L2.get(out, 0L),
                    (double) NativeInspect.VH_GSNR_SNR.get(out, 0L),
                    (double) NativeInspect.VH_GSNR_UPDATE_RATIO.get(out, 0L),
                    (int) NativeInspect.VH_GSNR_PATH_ID.get(out, 0L),
                    (int) NativeInspect.VH_GSNR_SAMPLE_COUNT.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
