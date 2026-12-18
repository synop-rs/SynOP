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
import rs.synop.serve.ServeOutputs.DecodeBucketSelection;
import rs.synop.serve.ServeOutputs.DecodeBucketStats;

/**
 * RAII wrapper over {@code SynopServeDecodeBucketRunnerHandle}.
 */
public final class DecodeBucketRunner implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private DecodeBucketRunner(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<DecodeBucketRunner> create(int[] buckets) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bSeg = (buckets == null || buckets.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, buckets);
            long bLen = buckets == null ? 0L : buckets.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_DECODE_BUCKET_RUNNER_NEW.invokeExact(
                    bSeg, bLen, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DecodeBucketRunner(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_DECODE_BUCKET_RUNNER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<DecodeBucketSelection> select(int actualBatch) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outBucket = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeServe.SYNOP_SERVE_DECODE_BUCKET_SELECT.invokeExact(
                    handle.get(), actualBatch, outBucket, outFound);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DecodeBucketSelection(
                    outFound.get(ValueLayout.JAVA_BOOLEAN, 0L),
                    outBucket.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> markCaptured(int bucket) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_DECODE_BUCKET_MARK_CAPTURED.invokeExact(
                    handle.get(), bucket);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<List<DecodeBucketStats>> snapshotStats() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_DECODE_BUCKET_SNAPSHOT_STATS.invokeExact(
                    handle.get(), MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long n = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (n == 0L) {
                return SynopResult.ok(List.of());
            }
            MemorySegment buf = arena.allocate(NativeServe.DECODE_BUCKET_STATS_LAYOUT, n);
            status = (int) NativeServe.SYNOP_SERVE_DECODE_BUCKET_SNAPSHOT_STATS.invokeExact(
                    handle.get(), buf, n, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long stride = NativeServe.DECODE_BUCKET_STATS_LAYOUT.byteSize();
            List<DecodeBucketStats> list = new ArrayList<>((int) n);
            for (long i = 0; i < n; i++) {
                list.add(DecodeBucketStats.fromNative(buf, i * stride));
            }
            return SynopResult.ok(list);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
