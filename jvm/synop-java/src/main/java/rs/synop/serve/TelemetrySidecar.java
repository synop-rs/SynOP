package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopServeTelemetrySidecarHandle}.
 */
public final class TelemetrySidecar implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private TelemetrySidecar(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<TelemetrySidecar> create(long seed, int samplingRatePpm) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_TELEMETRY_SIDECAR_NEW.invokeExact(
                    seed, samplingRatePpm, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new TelemetrySidecar(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    MemorySegment rawHandle() {
        return handle.get();
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeServe.SYNOP_SERVE_TELEMETRY_SIDECAR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> recordLatencies(long ttftUs, long tpotUs, long queueWaitUs) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_TELEMETRY_SIDECAR_RECORD_LATENCIES
                    .invokeExact(handle.get(), ttftUs, tpotUs, queueWaitUs);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> recordCounters(
            int kvUsed,
            int kvTotal,
            long prefixHit,
            long prefixTotal,
            long specAccepted,
            long specProposed) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_TELEMETRY_SIDECAR_RECORD_COUNTERS
                    .invokeExact(
                            handle.get(),
                            kvUsed,
                            kvTotal,
                            prefixHit,
                            prefixTotal,
                            specAccepted,
                            specProposed);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<SloSnapshot> snapshot() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeServe.SLO_SNAPSHOT_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_TELEMETRY_SIDECAR_SNAPSHOT.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(SloSnapshot.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
