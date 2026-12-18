package rs.synop.threed;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeThreeD;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Multi-resolution Instant-NGP HashGrid config matching C99 {@code SynopHashGridConfig} (20 bytes).
 */
public record HashGridConfig(
        int numLevels,
        int tableSize,
        int featDim,
        int baseResolution,
        float perLevelScale
) {
    public static SynopResult<HashGridConfig> defaultConfig() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeThreeD.HASH_GRID_CONFIG_LAYOUT);
            int status = (int) NativeThreeD.SYNOP_3D_HASH_GRID_CONFIG_DEFAULT.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new HashGridConfig(
                    (int) NativeThreeD.VH_HG_NUM_LEVELS.get(out, 0L),
                    (int) NativeThreeD.VH_HG_TABLE_SIZE.get(out, 0L),
                    (int) NativeThreeD.VH_HG_FEAT_DIM.get(out, 0L),
                    (int) NativeThreeD.VH_HG_BASE_RESOLUTION.get(out, 0L),
                    (float) NativeThreeD.VH_HG_PER_LEVEL_SCALE.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> outDim() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = toNative(arena);
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeThreeD.SYNOP_3D_HASH_GRID_CONFIG_OUT_DIM.invokeExact(cfgSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<int[]> levelResolutions() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = toNative(arena);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeThreeD.SYNOP_3D_HASH_GRID_CONFIG_LEVEL_RESOLUTIONS.invokeExact(
                    cfgSeg, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new int[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_INT, len);
            status = (int) NativeThreeD.SYNOP_3D_HASH_GRID_CONFIG_LEVEL_RESOLUTIONS.invokeExact(
                    cfgSeg, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    MemorySegment toNative(Arena arena) {
        MemorySegment seg = arena.allocate(NativeThreeD.HASH_GRID_CONFIG_LAYOUT);
        NativeThreeD.VH_HG_NUM_LEVELS.set(seg, 0L, numLevels);
        NativeThreeD.VH_HG_TABLE_SIZE.set(seg, 0L, tableSize);
        NativeThreeD.VH_HG_FEAT_DIM.set(seg, 0L, featDim);
        NativeThreeD.VH_HG_BASE_RESOLUTION.set(seg, 0L, baseResolution);
        NativeThreeD.VH_HG_PER_LEVEL_SCALE.set(seg, 0L, perLevelScale);
        return seg;
    }
}
