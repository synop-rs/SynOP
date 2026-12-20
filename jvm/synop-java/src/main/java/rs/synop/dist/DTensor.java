package rs.synop.dist;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeDist;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopDTensorHandle} (N-D distributed tensor).
 */
public final class DTensor implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private DTensor(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /** Distributes {@code globalTensor} across {@code mesh} according to {@code placements}. */
    public static SynopResult<DTensor> distribute(
            DeviceMesh mesh,
            Tensor globalTensor,
            Placement... placements) {
        MemorySegment tensorHandle = globalTensor == null ? MemorySegment.NULL : globalTensor.rawHandle();
        return distributeRaw(mesh, tensorHandle, placements);
    }

    /** Distributes a {@link DistTensor} across {@code mesh} according to {@code placements}. */
    public static SynopResult<DTensor> distribute(
            DeviceMesh mesh,
            DistTensor globalTensor,
            Placement... placements) {
        MemorySegment tensorHandle = globalTensor == null ? MemorySegment.NULL : globalTensor.rawHandle();
        return distributeRaw(mesh, tensorHandle, placements);
    }

    private static SynopResult<DTensor> distributeRaw(
            DeviceMesh mesh,
            MemorySegment globalTensorHandle,
            Placement[] placements) {
        MemorySegment meshHandle = mesh == null ? MemorySegment.NULL : mesh.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pSeg;
            long count;
            if (placements == null) {
                pSeg = MemorySegment.NULL;
                count = 1L;
            } else {
                count = placements.length;
                pSeg = count == 0L ? MemorySegment.NULL : arena.allocate(ValueLayout.ADDRESS, count);
                for (int i = 0; i < placements.length; i++) {
                    MemorySegment ph = placements[i] == null ? MemorySegment.NULL : placements[i].rawHandle();
                    pSeg.setAtIndex(ValueLayout.ADDRESS, i, ph);
                }
            }
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_DISTRIBUTE_DTENSOR.invokeExact(
                    meshHandle, globalTensorHandle, pSeg, count, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DTensor(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeDist.SYNOP_DIST_DTENSOR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> localBytesPerRank() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outBytes = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeDist.SYNOP_DIST_DTENSOR_LOCAL_BYTES_PER_RANK.invokeExact(
                    rawHandle(), outBytes);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBytes.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> shardCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeDist.SYNOP_DIST_DTENSOR_SHARD_COUNT.invokeExact(
                    rawHandle(), outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outCount.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<DistTensor> localShardAt(long rankIdx) {
        if (rankIdx < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "rankIdx must be >= 0: " + rankIdx);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTensor = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_DTENSOR_LOCAL_SHARD_AT.invokeExact(
                    rawHandle(), rankIdx, outTensor);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DistTensor(outTensor.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
