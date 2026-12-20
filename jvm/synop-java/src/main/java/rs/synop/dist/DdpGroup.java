package rs.synop.dist;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeDist;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopDdpGroupHandle} (1D DDP group).
 */
public final class DdpGroup implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private DdpGroup(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<DdpGroup> create(int worldSize) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_DDP_GROUP_NEW.invokeExact(worldSize, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DdpGroup(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeDist.SYNOP_DIST_DDP_GROUP_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    /** Synchronizes (AllReduce-averages) one gradient tensor per rank across this DDP group. */
    public SynopResult<List<DistTensor>> syncGradients(Tensor[] perRankGrads) {
        if (perRankGrads == null) {
            return syncHandles(null);
        }
        MemorySegment[] raw = new MemorySegment[perRankGrads.length];
        for (int i = 0; i < perRankGrads.length; i++) {
            raw[i] = perRankGrads[i] == null ? MemorySegment.NULL : perRankGrads[i].rawHandle();
        }
        return syncHandles(raw);
    }

    public SynopResult<List<DistTensor>> syncGradients(List<Tensor> perRankGrads) {
        return syncGradients(perRankGrads == null ? null : perRankGrads.toArray(Tensor[]::new));
    }

    public SynopResult<List<DistTensor>> syncGradientsDist(List<DistTensor> perRankGrads) {
        if (perRankGrads == null) {
            return syncHandles(null);
        }
        MemorySegment[] raw = new MemorySegment[perRankGrads.size()];
        for (int i = 0; i < perRankGrads.size(); i++) {
            DistTensor t = perRankGrads.get(i);
            raw[i] = t == null ? MemorySegment.NULL : t.rawHandle();
        }
        return syncHandles(raw);
    }

    private SynopResult<List<DistTensor>> syncHandles(MemorySegment[] gradHandles) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment inSeg;
            MemorySegment outSeg;
            long count;
            if (gradHandles == null) {
                inSeg = MemorySegment.NULL;
                outSeg = MemorySegment.NULL;
                count = 1L;
            } else {
                count = gradHandles.length;
                inSeg = count == 0L ? MemorySegment.NULL : arena.allocate(ValueLayout.ADDRESS, count);
                outSeg = count == 0L ? MemorySegment.NULL : arena.allocate(ValueLayout.ADDRESS, count);
                for (int i = 0; i < gradHandles.length; i++) {
                    inSeg.setAtIndex(ValueLayout.ADDRESS, i, gradHandles[i]);
                }
            }
            int status = (int) NativeDist.SYNOP_DIST_DDP_GROUP_SYNC_GRADIENTS.invokeExact(
                    rawHandle(), inSeg, count, outSeg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int n = Math.toIntExact(count);
            List<DistTensor> synced = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                synced.add(new DistTensor(outSeg.getAtIndex(ValueLayout.ADDRESS, i)));
            }
            return SynopResult.ok(synced);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
