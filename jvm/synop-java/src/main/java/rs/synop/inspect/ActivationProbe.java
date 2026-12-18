package rs.synop.inspect;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.inspect.InspectTypes.ActivationStatsInfo;
import rs.synop.inspect.InspectTypes.ChannelEqualizationInfo;
import rs.synop.inspect.InspectTypes.ChannelEqualizationResult;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeInspect;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopActivationProbeHandle} (activation distribution statistics and
 * SmoothQuant channel equalization).
 */
public final class ActivationProbe implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ActivationProbe(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ActivationProbe> create(
            double outlierSigma, float migrationAlpha, float epsGuard) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeInspect.SYNOP_INSPECT_ACTIVATION_PROBE_NEW.invokeExact(
                    outlierSigma, migrationAlpha, epsGuard, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ActivationProbe(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeInspect.SYNOP_INSPECT_ACTIVATION_PROBE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> observe(int pathId, Tensor activation) {
        try {
            int status = (int) NativeInspect.SYNOP_INSPECT_ACTIVATION_PROBE_OBSERVE.invokeExact(
                    rawHandle(), pathId, TensorBridge.unwrap(activation));
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<ActivationStatsInfo> finalizePath(int pathId) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeInspect.ACTIVATION_STATS_INFO_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_ACTIVATION_PROBE_FINALIZE_PATH.invokeExact(
                    rawHandle(), pathId, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ActivationStatsInfo(
                    (long) NativeInspect.VH_ACT_COUNT.get(out, 0L),
                    (long) NativeInspect.VH_ACT_NON_FINITE_COUNT.get(out, 0L),
                    (double) NativeInspect.VH_ACT_MEAN.get(out, 0L),
                    (double) NativeInspect.VH_ACT_STD_DEV.get(out, 0L),
                    (double) NativeInspect.VH_ACT_MIN_VAL.get(out, 0L),
                    (double) NativeInspect.VH_ACT_MAX_VAL.get(out, 0L),
                    (double) NativeInspect.VH_ACT_OUTLIER_RATIO.get(out, 0L),
                    (int) NativeInspect.VH_ACT_PATH_ID.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<ChannelEqualizationResult> channelEqualization(int pathId, Tensor weight) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment infoSeg = arena.allocate(NativeInspect.CHANNEL_EQUALIZATION_INFO_LAYOUT);
            MemorySegment wPtr = TensorBridge.unwrap(weight);
            int status = (int) NativeInspect.SYNOP_INSPECT_ACTIVATION_PROBE_CHANNEL_EQUALIZATION.invokeExact(
                    rawHandle(), pathId, wPtr, infoSeg, MemorySegment.NULL, 0L);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int count = (int) NativeInspect.VH_CEQ_SCALE_COUNT.get(infoSeg, 0L);
            float[] scales;
            if (count == 0) {
                scales = new float[0];
            } else {
                MemorySegment scalesSeg = arena.allocate(ValueLayout.JAVA_FLOAT, count);
                status = (int) NativeInspect.SYNOP_INSPECT_ACTIVATION_PROBE_CHANNEL_EQUALIZATION.invokeExact(
                        rawHandle(), pathId, wPtr, infoSeg, scalesSeg, (long) count);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                scales = scalesSeg.toArray(ValueLayout.JAVA_FLOAT);
            }
            ChannelEqualizationInfo info = new ChannelEqualizationInfo(
                    (int) NativeInspect.VH_CEQ_PATH_ID.get(infoSeg, 0L),
                    (int) NativeInspect.VH_CEQ_GUARDED_ZERO.get(infoSeg, 0L),
                    (int) NativeInspect.VH_CEQ_SCALE_COUNT.get(infoSeg, 0L),
                    (float) NativeInspect.VH_CEQ_MIGRATION_ALPHA.get(infoSeg, 0L),
                    (float) NativeInspect.VH_CEQ_EPS_GUARD.get(infoSeg, 0L));
            return SynopResult.ok(new ChannelEqualizationResult(info, scales));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
