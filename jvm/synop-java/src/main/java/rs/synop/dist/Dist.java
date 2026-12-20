package rs.synop.dist;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeDist;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Idiomatic Java 23 entrypoints for SynOP Layer 1.5 Distributed Collectives
 * ({@code synop_c_dist.h}, 50 symbols, 1 POD).
 */
public final class Dist {
    private Dist() {}

    /** Shards an F32 parameter across {@code worldSize} ranks and executes FSDP {@code all_gather_full}. */
    public static SynopResult<List<DistTensor>> fsdpShardAllGather(
            int worldSize,
            long[] fullDims,
            float[] initData) {
        if (worldSize <= 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "worldSize must be >= 1: " + worldSize);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dimsSeg = fullDims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, fullDims);
            long rank = fullDims == null ? 0L : fullDims.length;
            MemorySegment dataSeg = initData == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, initData);
            long dataLen = initData == null ? 0L : initData.length;
            MemorySegment outGathered = arena.allocate(ValueLayout.ADDRESS, worldSize);
            int status = (int) NativeDist.SYNOP_DIST_FSDP_SHARD_ALL_GATHER.invokeExact(
                    worldSize, dimsSeg, rank, dataSeg, dataLen, outGathered, (long) worldSize);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            List<DistTensor> result = new ArrayList<>(worldSize);
            for (int i = 0; i < worldSize; i++) {
                result.add(new DistTensor(outGathered.getAtIndex(ValueLayout.ADDRESS, i)));
            }
            return SynopResult.ok(result);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Computes the 1F1B pipeline schedule length and peak in-flight microbatches for {@code stageIdx}. */
    public static SynopResult<Pipeline1f1bScheduleInfo> pipeline1f1bScheduleLen(
            int numStages,
            int numMicrobatches,
            int stageIdx) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outPeak = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeDist.SYNOP_DIST_PIPELINE_1F1B_SCHEDULE_LEN.invokeExact(
                    numStages, numMicrobatches, stageIdx, outLen, outPeak);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Pipeline1f1bScheduleInfo(
                    outLen.get(ValueLayout.JAVA_LONG, 0L),
                    outPeak.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns {@code true} iff {@code libnccl.so.2} was dynamically probed and loaded at runtime. */
    public static boolean ncclAvailable() {
        try {
            return (boolean) NativeDist.SYNOP_DIST_NCCL_AVAILABLE.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns the {@code NCCL_SPLIT_NOCOLOR} sentinel constant ({@code -1}). */
    public static int ncclSplitNocolor() {
        try {
            return (int) NativeDist.SYNOP_DIST_NCCL_SPLIT_NOCOLOR.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Populates the live Layer 1.5 distributed runtime capability catalog. */
    public static SynopResult<DistRuntimeCatalog> runtimeCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeDist.DIST_RUNTIME_CATALOG_LAYOUT);
            int status = (int) NativeDist.SYNOP_DIST_RUNTIME_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DistRuntimeCatalog(
                    (int) NativeDist.VH_CAT_PUB_USE_SYMBOL_COUNT.get(out, 0L),
                    (int) NativeDist.VH_CAT_NCCL_SPLIT_NOCOLOR.get(out, 0L),
                    (int) NativeDist.VH_CAT_NCCL_UNIQUE_ID_BYTES.get(out, 0L),
                    (int) NativeDist.VH_CAT_NCCL_VTABLE_BYTES.get(out, 0L),
                    (int) NativeDist.VH_CAT_REDUCE_OP_COUNT.get(out, 0L),
                    (int) NativeDist.VH_CAT_PARALLELISM_MODE_COUNT.get(out, 0L),
                    ((byte) NativeDist.VH_CAT_NCCL_AVAILABLE.get(out, 0L)) != 0));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
