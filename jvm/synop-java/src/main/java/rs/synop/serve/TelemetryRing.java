package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.TelemetryRingStats;

/**
 * RAII wrapper over {@code SynopServeTelemetryRingHandle} (lock-free bounded telemetry ring).
 */
public final class TelemetryRing implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private TelemetryRing(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<TelemetryRing> create(int capacityPow2) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_TELEMETRY_RING_NEW.invokeExact(
                    capacityPow2, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TelemetryRing(out.get(ValueLayout.ADDRESS, 0L)));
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
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeServe.SYNOP_SERVE_TELEMETRY_RING_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Boolean> tryPush(KvLayerTelemetryRec rec, long currentIter) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment recSeg = rec == null ? MemorySegment.NULL : rec.toNative(arena);
            MemorySegment outPushed = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeServe.SYNOP_SERVE_TELEMETRY_RING_TRY_PUSH.invokeExact(
                    handle.get(), recSeg, currentIter, outPushed);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outPushed.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<List<KvLayerTelemetryRec>> drainBatch(int maxBatch) {
        try (Arena arena = Arena.ofConfined()) {
            int cap = Math.max(1, maxBatch);
            MemorySegment buf = arena.allocate(NativeServe.KV_LAYER_TELEMETRY_REC_LAYOUT, cap);
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_TELEMETRY_RING_DRAIN_BATCH.invokeExact(
                    handle.get(), maxBatch, buf, (long) cap, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long n = outCount.get(ValueLayout.JAVA_LONG, 0L);
            long stride = NativeServe.KV_LAYER_TELEMETRY_REC_LAYOUT.byteSize();
            List<KvLayerTelemetryRec> list = new ArrayList<>((int) n);
            for (long i = 0; i < n; i++) {
                list.add(KvLayerTelemetryRec.fromNative(buf, i * stride));
            }
            return SynopResult.ok(list);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<TelemetryRingStats> stats() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outEnq = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outDrop = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outLast = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_TELEMETRY_RING_STATS.invokeExact(
                    handle.get(), outEnq, outDrop, outLast);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TelemetryRingStats(
                    outEnq.get(ValueLayout.JAVA_LONG, 0L),
                    outDrop.get(ValueLayout.JAVA_LONG, 0L),
                    outLast.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
