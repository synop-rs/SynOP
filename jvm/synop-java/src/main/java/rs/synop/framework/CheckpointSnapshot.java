package rs.synop.framework;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeFramework;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopCheckpointSnapshotHandle}.
 */
public final class CheckpointSnapshot implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    CheckpointSnapshot(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<CheckpointMetaInfo> meta() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFramework.CHECKPOINT_META_INFO_LAYOUT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_META
                    .invokeExact(handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(CheckpointMetaInfo.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> paramNameAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_PARAM_NAME_AT
                    .invokeExact(handle.get(), index, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            MemorySegment buf = arena.allocate(len + 1L);
            status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_PARAM_NAME_AT
                    .invokeExact(handle.get(), index, buf, len + 1L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeCore.readUtf8Bytes(buf, outLen.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<float[]> paramCopyAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_PARAM_COPY_AT
                    .invokeExact(handle.get(), index, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_PARAM_COPY_AT
                    .invokeExact(handle.get(), index, buf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<MetricEntry> metricAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFramework.METRIC_ENTRY_LAYOUT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_SNAPSHOT_METRIC_AT
                    .invokeExact(handle.get(), index, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(MetricEntry.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
