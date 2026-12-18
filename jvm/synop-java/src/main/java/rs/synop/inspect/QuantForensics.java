package rs.synop.inspect;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.inspect.InspectTypes.LayerQuantMetricsInfo;
import rs.synop.inspect.InspectTypes.QuantPathRecInfo;
import rs.synop.inspect.InspectTypes.QuantRecommendationHeader;
import rs.synop.inspect.InspectTypes.QuantRecommendationReport;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeInspect;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopQuantForensicsHandle} (N-shadow quantization sensitivity forensics).
 */
public final class QuantForensics implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private QuantForensics(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<QuantForensics> create(
            String[] candidateSchemes, String fallbackDtype, float minSafeSqnrDb) {
        try (Arena arena = Arena.ofConfined()) {
            long count = candidateSchemes == null ? 0L : candidateSchemes.length;
            MemorySegment schemesArr = count == 0L
                    ? MemorySegment.NULL
                    : arena.allocate(ValueLayout.ADDRESS, count);
            if (candidateSchemes != null) {
                for (int i = 0; i < candidateSchemes.length; i++) {
                    MemorySegment s = candidateSchemes[i] == null
                            ? MemorySegment.NULL
                            : arena.allocateFrom(candidateSchemes[i], StandardCharsets.UTF_8);
                    schemesArr.setAtIndex(ValueLayout.ADDRESS, i, s);
                }
            }
            MemorySegment fbSeg = fallbackDtype == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(fallbackDtype, StandardCharsets.UTF_8);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeInspect.SYNOP_INSPECT_QUANT_FORENSICS_NEW.invokeExact(
                    schemesArr, count, fbSeg, minSafeSqnrDb, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new QuantForensics(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeInspect.SYNOP_INSPECT_QUANT_FORENSICS_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> observe(int pathId, Tensor cleanTensor) {
        try {
            int status = (int) NativeInspect.SYNOP_INSPECT_QUANT_FORENSICS_OBSERVE.invokeExact(
                    rawHandle(), pathId, TensorBridge.unwrap(cleanTensor));
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Optional<LayerQuantMetricsInfo>> metricsFor(int pathId, String scheme) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment schemeSeg = scheme == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(scheme, StandardCharsets.UTF_8);
            MemorySegment outMetrics = arena.allocate(NativeInspect.LAYER_QUANT_METRICS_INFO_LAYOUT);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeInspect.SYNOP_INSPECT_QUANT_FORENSICS_METRICS_FOR.invokeExact(
                    rawHandle(), pathId, schemeSeg, outMetrics, outFound);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            if (!outFound.get(ValueLayout.JAVA_BOOLEAN, 0L)) {
                return SynopResult.ok(Optional.empty());
            }
            return SynopResult.ok(Optional.of(new LayerQuantMetricsInfo(
                    (double) NativeInspect.VH_LQM_SQNR_DB.get(outMetrics, 0L),
                    (double) NativeInspect.VH_LQM_MAX_ABS_ERR.get(outMetrics, 0L),
                    (double) NativeInspect.VH_LQM_SIGNAL_ENERGY.get(outMetrics, 0L),
                    (double) NativeInspect.VH_LQM_NOISE_ENERGY.get(outMetrics, 0L),
                    (long) NativeInspect.VH_LQM_SAMPLE_COUNT.get(outMetrics, 0L),
                    (int) NativeInspect.VH_LQM_PATH_ID.get(outMetrics, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<QuantRecommendationReport> recommend(
            boolean hasMinSqnrOverride, float minSafeSqnrDb, long reportEpoch) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment hdrSeg = arena.allocate(NativeInspect.QUANT_RECOMMENDATION_HEADER_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_QUANT_FORENSICS_RECOMMEND.invokeExact(
                    rawHandle(),
                    hasMinSqnrOverride,
                    minSafeSqnrDb,
                    reportEpoch,
                    hdrSeg,
                    MemorySegment.NULL,
                    0L);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int count = (int) NativeInspect.VH_QHDR_REC_COUNT.get(hdrSeg, 0L);
            QuantPathRecInfo[] recs;
            if (count == 0) {
                recs = new QuantPathRecInfo[0];
            } else {
                MemorySegment recArr = arena.allocate(NativeInspect.QUANT_PATH_REC_INFO_LAYOUT, count);
                status = (int) NativeInspect.SYNOP_INSPECT_QUANT_FORENSICS_RECOMMEND.invokeExact(
                        rawHandle(),
                        hasMinSqnrOverride,
                        minSafeSqnrDb,
                        reportEpoch,
                        hdrSeg,
                        recArr,
                        (long) count);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                long stride = NativeInspect.QUANT_PATH_REC_INFO_LAYOUT.byteSize();
                recs = new QuantPathRecInfo[count];
                for (int i = 0; i < count; i++) {
                    MemorySegment elem = recArr.asSlice((long) i * stride, stride);
                    recs[i] = new QuantPathRecInfo(
                            (double) NativeInspect.VH_QREC_SQNR_DB.get(elem, 0L),
                            (int) NativeInspect.VH_QREC_PATH_ID.get(elem, 0L),
                            TensorBridge.readFixedCString(elem, NativeInspect.OFF_QREC_RECOMMENDED_FORMAT, 64L));
                }
            }
            QuantRecommendationHeader header = new QuantRecommendationHeader(
                    (long) NativeInspect.VH_QHDR_REPORT_EPOCH.get(hdrSeg, 0L),
                    (long) NativeInspect.VH_QHDR_FINGERPRINT.get(hdrSeg, 0L),
                    (double) NativeInspect.VH_QHDR_MIN_SAFE_SQNR_DB.get(hdrSeg, 0L),
                    (int) NativeInspect.VH_QHDR_REC_COUNT.get(hdrSeg, 0L));
            return SynopResult.ok(new QuantRecommendationReport(header, recs));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
