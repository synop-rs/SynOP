package rs.synop.dist;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeDist;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopDeviceMeshHandle} (N-D device mesh).
 */
public final class DeviceMesh implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private DeviceMesh(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /** Creates an in-process N-D {@code DeviceMesh} with the given axis sizes and names. */
    public static SynopResult<DeviceMesh> create(int[] meshShape, String[] dimNames) {
        if (meshShape == null || dimNames == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "meshShape and dimNames must not be null");
        }
        if (meshShape.length != dimNames.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "meshShape.length (" + meshShape.length + ") != dimNames.length (" + dimNames.length + ")");
        }
        try (Arena arena = Arena.ofConfined()) {
            long ndim = meshShape.length;
            MemorySegment shapeSeg = ndim == 0L
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, meshShape);
            MemorySegment namesSeg = ndim == 0L
                    ? MemorySegment.NULL
                    : arena.allocate(ValueLayout.ADDRESS, ndim);
            for (int i = 0; i < dimNames.length; i++) {
                MemorySegment cstr = dimNames[i] == null
                        ? MemorySegment.NULL
                        : arena.allocateFrom(dimNames[i], StandardCharsets.UTF_8);
                namesSeg.setAtIndex(ValueLayout.ADDRESS, i, cstr);
            }
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_DEVICE_MESH_NEW.invokeExact(
                    shapeSeg, namesSeg, ndim, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DeviceMesh(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns {@code true} while this handle owns a live native device mesh. */
    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    /** Returns the underlying native handle pointer, or {@link MemorySegment#NULL} if closed. */
    public MemorySegment rawHandle() {
        return handle.get();
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeDist.SYNOP_DIST_DEVICE_MESH_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> ndim() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeDist.SYNOP_DIST_DEVICE_MESH_NDIM.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> worldSize() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeDist.SYNOP_DIST_DEVICE_MESH_WORLD_SIZE.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> dimSize(String dimName) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = dimName == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(dimName, StandardCharsets.UTF_8);
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeDist.SYNOP_DIST_DEVICE_MESH_DIM_SIZE.invokeExact(
                    rawHandle(), nameSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Queries the N-D coordinate tuple of {@code globalRank} using two-phase sizing. */
    public SynopResult<int[]> coordOf(int globalRank) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeDist.SYNOP_DIST_DEVICE_MESH_COORD_OF.invokeExact(
                    rawHandle(), globalRank, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long ndim = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (ndim == 0L) {
                return SynopResult.ok(new int[0]);
            }
            MemorySegment coordsSeg = arena.allocate(ValueLayout.JAVA_INT, ndim);
            status = (int) NativeDist.SYNOP_DIST_DEVICE_MESH_COORD_OF.invokeExact(
                    rawHandle(), globalRank, coordsSeg, ndim, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(coordsSeg.toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Converts an N-D coordinate tuple to its global rank. */
    public SynopResult<Integer> globalRankAt(int[] coords) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment coordsSeg = coords == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, coords);
            long ndim = coords == null ? 0L : coords.length;
            MemorySegment outRank = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeDist.SYNOP_DIST_DEVICE_MESH_GLOBAL_RANK_AT.invokeExact(
                    rawHandle(), coordsSeg, ndim, outRank);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outRank.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /**
     * Queries all rank subgroups along axis {@code dimName} as a 2D array
     * {@code [numGroups][groupSize]} using two-phase sizing.
     */
    public SynopResult<int[][]> axisGroupRanks(String dimName) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = dimName == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(dimName, StandardCharsets.UTF_8);
            MemorySegment outNumGroups = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outGroupSize = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeDist.SYNOP_DIST_DEVICE_MESH_AXIS_GROUP_RANKS.invokeExact(
                    rawHandle(), nameSeg, MemorySegment.NULL, 0L, outNumGroups, outGroupSize);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long numGroups = outNumGroups.get(ValueLayout.JAVA_LONG, 0L);
            long groupSize = outGroupSize.get(ValueLayout.JAVA_LONG, 0L);
            long total = Math.multiplyExact(numGroups, groupSize);
            if (total == 0L) {
                return SynopResult.ok(new int[0][0]);
            }
            MemorySegment flatSeg = arena.allocate(ValueLayout.JAVA_INT, total);
            status = (int) NativeDist.SYNOP_DIST_DEVICE_MESH_AXIS_GROUP_RANKS.invokeExact(
                    rawHandle(), nameSeg, flatSeg, total, outNumGroups, outGroupSize);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int ng = Math.toIntExact(numGroups);
            int gs = Math.toIntExact(groupSize);
            int[][] groups = new int[ng][gs];
            for (int g = 0; g < ng; g++) {
                for (int j = 0; j < gs; j++) {
                    groups[g][j] = flatSeg.getAtIndex(ValueLayout.JAVA_INT, (long) g * gs + j);
                }
            }
            return SynopResult.ok(groups);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
