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
 * RAII wrapper over {@code SynopServeDisaggPortHandle}.
 */
public final class DisaggPort implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private DisaggPort(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<DisaggPort> create(
            DisaggConfig config,
            KvCacheManager kvManager,
            ContinuousBatchScheduler scheduler,
            InProcessTransferBackend backend,
            TelemetrySidecar telemetry) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(arena);
            MemorySegment kmPtr = kvManager == null ? MemorySegment.NULL : kvManager.rawHandle();
            MemorySegment schedPtr = scheduler == null ? MemorySegment.NULL : scheduler.rawHandle();
            MemorySegment bePtr = backend == null ? MemorySegment.NULL : backend.rawHandle();
            MemorySegment telePtr = telemetry == null ? MemorySegment.NULL : telemetry.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_DISAGG_PORT_NEW.invokeExact(
                    cfgSeg, kmPtr, schedPtr, bePtr, telePtr, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DisaggPort(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_DISAGG_PORT_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> role() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outRole = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_DISAGG_PORT_ROLE.invokeExact(
                    handle.get(), outRole);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outRole.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
