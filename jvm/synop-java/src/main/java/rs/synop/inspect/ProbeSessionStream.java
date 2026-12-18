package rs.synop.inspect;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.inspect.InspectTypes.ProbeStreamRecordInfo;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeInspect;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopProbeSessionStreamHandle} (bounded lock-free probe record stream).
 */
public final class ProbeSessionStream implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    ProbeSessionStream(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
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
                NativeInspect.SYNOP_INSPECT_STREAM_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    private SynopResult<Long> queryLong(MethodHandle mh) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) mh.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> sessionId() {
        return queryLong(NativeInspect.SYNOP_INSPECT_STREAM_SESSION_ID);
    }

    public SynopResult<Boolean> isClosed() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeInspect.SYNOP_INSPECT_STREAM_IS_CLOSED.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> activeSignatureBits() {
        return queryLong(NativeInspect.SYNOP_INSPECT_STREAM_ACTIVE_SIGNATURE_BITS);
    }

    public SynopResult<Long> publishedCount() {
        return queryLong(NativeInspect.SYNOP_INSPECT_STREAM_PUBLISHED_COUNT);
    }

    public SynopResult<Long> droppedCount() {
        return queryLong(NativeInspect.SYNOP_INSPECT_STREAM_DROPPED_COUNT);
    }

    public SynopResult<Boolean> publishRecord(ProbeStreamRecordInfo record) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment recSeg;
            if (record == null) {
                recSeg = MemorySegment.NULL;
            } else {
                recSeg = arena.allocate(NativeInspect.PROBE_STREAM_RECORD_INFO_LAYOUT);
                record.writeTo(recSeg);
            }
            MemorySegment outAccepted = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeInspect.SYNOP_INSPECT_STREAM_PUBLISH_RECORD.invokeExact(
                    rawHandle(), recSeg, outAccepted);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outAccepted.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> drainRecords() {
        return queryLong(NativeInspect.SYNOP_INSPECT_STREAM_DRAIN_RECORDS);
    }

    public SynopResult<ProbeStreamRecordInfo[]> copyDrainedRecords() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_STREAM_COPY_DRAINED_RECORDS.invokeExact(
                    rawHandle(), MemorySegment.NULL, 0L, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int count = Math.toIntExact(outCount.get(ValueLayout.JAVA_LONG, 0L));
            if (count == 0) {
                return SynopResult.ok(new ProbeStreamRecordInfo[0]);
            }
            MemorySegment arr = arena.allocate(NativeInspect.PROBE_STREAM_RECORD_INFO_LAYOUT, count);
            status = (int) NativeInspect.SYNOP_INSPECT_STREAM_COPY_DRAINED_RECORDS.invokeExact(
                    rawHandle(), arr, (long) count, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long stride = NativeInspect.PROBE_STREAM_RECORD_INFO_LAYOUT.byteSize();
            ProbeStreamRecordInfo[] records = new ProbeStreamRecordInfo[count];
            for (int i = 0; i < count; i++) {
                records[i] = ProbeStreamRecordInfo.readFrom(arr.asSlice((long) i * stride, stride));
            }
            return SynopResult.ok(records);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
