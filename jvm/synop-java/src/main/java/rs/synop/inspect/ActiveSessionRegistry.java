package rs.synop.inspect;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.inspect.InspectTypes.ProbeStreamRecordInfo;
import rs.synop.inspect.InspectTypes.ProbeWeaveDirectiveInfo;
import rs.synop.inspect.InspectTypes.StepBoundaryMarkerInfo;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeInspect;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopActiveSessionRegistryHandle} (zero-overhead probe dispatch registry).
 */
public final class ActiveSessionRegistry implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ActiveSessionRegistry(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ActiveSessionRegistry> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeInspect.SYNOP_INSPECT_REGISTRY_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ActiveSessionRegistry(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeInspect.SYNOP_INSPECT_REGISTRY_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Boolean> isDetached() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeInspect.SYNOP_INSPECT_REGISTRY_IS_DETACHED.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> activeSessionCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_REGISTRY_ACTIVE_SESSION_COUNT.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<ProbeSession> attachGlobal(
            long signatureBits,
            ProbeWeaveDirectiveInfo[] directives,
            long maxRecords,
            long maxBytes) {
        try (Arena arena = Arena.ofConfined()) {
            long count = directives == null ? 0L : directives.length;
            MemorySegment dirArr;
            if (count == 0L) {
                dirArr = MemorySegment.NULL;
            } else {
                dirArr = arena.allocate(NativeInspect.PROBE_WEAVE_DIRECTIVE_INFO_LAYOUT, count);
                long stride = NativeInspect.PROBE_WEAVE_DIRECTIVE_INFO_LAYOUT.byteSize();
                for (int i = 0; i < directives.length; i++) {
                    if (directives[i] != null) {
                        directives[i].writeTo(dirArr.asSlice((long) i * stride, stride));
                    }
                }
            }
            MemorySegment outSession = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeInspect.SYNOP_INSPECT_REGISTRY_ATTACH_GLOBAL.invokeExact(
                    rawHandle(), signatureBits, dirArr, count, maxRecords, maxBytes, outSession);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ProbeSession(outSession.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> emitTap(long requiredSigBits, ProbeStreamRecordInfo record) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment recSeg;
            if (record == null) {
                recSeg = MemorySegment.NULL;
            } else {
                recSeg = arena.allocate(NativeInspect.PROBE_STREAM_RECORD_INFO_LAYOUT);
                record.writeTo(recSeg);
            }
            MemorySegment outDelivered = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_REGISTRY_EMIT_TAP.invokeExact(
                    rawHandle(), requiredSigBits, recSeg, outDelivered);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outDelivered.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> pushStepBoundary(StepBoundaryMarkerInfo marker) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seg;
            if (marker == null) {
                seg = MemorySegment.NULL;
            } else {
                seg = arena.allocate(NativeInspect.STEP_BOUNDARY_MARKER_INFO_LAYOUT);
                marker.writeTo(seg);
            }
            int status = (int) NativeInspect.SYNOP_INSPECT_REGISTRY_PUSH_STEP_BOUNDARY.invokeExact(
                    rawHandle(), seg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<StepBoundaryMarkerInfo> latestStepBoundary() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeInspect.STEP_BOUNDARY_MARKER_INFO_LAYOUT);
            int status = (int) NativeInspect.SYNOP_INSPECT_REGISTRY_LATEST_STEP_BOUNDARY.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(StepBoundaryMarkerInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
