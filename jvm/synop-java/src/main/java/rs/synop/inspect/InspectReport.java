package rs.synop.inspect;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.inspect.InspectTypes.Severity;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeInspect;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopInspectReportHandle} (structured step diagnostic findings).
 */
public final class InspectReport implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private InspectReport(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<InspectReport> create(long stepIndex) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeInspect.SYNOP_INSPECT_REPORT_NEW.invokeExact(stepIndex, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new InspectReport(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeInspect.SYNOP_INSPECT_REPORT_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> pushFinding(Severity severity, int pathId, String message) {
        try (Arena arena = Arena.ofConfined()) {
            byte tag = severity == null ? Severity.INFO.tag() : severity.tag();
            MemorySegment msgSeg = message == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(message, StandardCharsets.UTF_8);
            int status = (int) NativeInspect.SYNOP_INSPECT_REPORT_PUSH_FINDING.invokeExact(
                    rawHandle(), tag, pathId, msgSeg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Boolean> hasCritical() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeInspect.SYNOP_INSPECT_REPORT_HAS_CRITICAL.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> countBySeverity(Severity severity) {
        try (Arena arena = Arena.ofConfined()) {
            byte tag = severity == null ? Severity.INFO.tag() : severity.tag();
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_REPORT_COUNT_BY_SEVERITY.invokeExact(
                    rawHandle(), tag, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> formatWarnings(Severity minSeverity) {
        try (Arena arena = Arena.ofConfined()) {
            byte tag = minSeverity == null ? Severity.WARN.tag() : minSeverity.tag();
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_REPORT_FORMAT_WARNINGS.invokeExact(
                    rawHandle(), tag, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (needed == 0L) {
                return SynopResult.ok("");
            }
            MemorySegment buf = arena.allocate(needed + 1L);
            status = (int) NativeInspect.SYNOP_INSPECT_REPORT_FORMAT_WARNINGS.invokeExact(
                    rawHandle(), tag, buf, needed + 1L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            byte[] bytes = new byte[(int) needed];
            MemorySegment.copy(buf, ValueLayout.JAVA_BYTE, 0L, bytes, 0, (int) needed);
            return SynopResult.ok(new String(bytes, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> emitWarningsStderr(Severity minSeverity) {
        try (Arena arena = Arena.ofConfined()) {
            byte tag = minSeverity == null ? Severity.WARN.tag() : minSeverity.tag();
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_REPORT_EMIT_WARNINGS_STDERR.invokeExact(
                    rawHandle(), tag, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outCount.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
