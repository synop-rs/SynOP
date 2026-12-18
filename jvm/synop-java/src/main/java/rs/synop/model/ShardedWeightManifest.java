package rs.synop.model;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeModel;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * ZIP-Slip guarded sharded checkpoint manifest handle ({@code SynopModelShardedManifestHandle}).
 */
public final class ShardedWeightManifest implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ShardedWeightManifest(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ShardedWeightManifest> create(
            String formatFamily,
            String[] shardPaths,
            long[] shardByteSizes,
            byte[] shardDigests32) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment fmtSeg = ModelTensorBridge.allocCString(arena, formatFamily);
            String[] safePaths = shardPaths == null ? new String[0] : shardPaths;
            long[] safeSizes = shardByteSizes == null ? new long[0] : shardByteSizes;
            byte[] safeDigests = shardDigests32 == null ? new byte[0] : shardDigests32;
            long shardCount = Math.min(safePaths.length, safeSizes.length);
            MemorySegment pathsArr = ModelTensorBridge.allocCStringArray(arena, safePaths);
            MemorySegment sizesArr = ModelTensorBridge.allocLongs(arena, safeSizes);
            MemorySegment digestsArr = ModelTensorBridge.allocBytes(arena, safeDigests);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_SHARDED_MANIFEST_NEW.invokeExact(
                    fmtSeg, pathsArr, sizesArr, digestsArr, shardCount, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ShardedWeightManifest(out.get(ValueLayout.ADDRESS, 0L)));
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

    public SynopResult<Integer> shardCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeModel.SYNOP_MODEL_SHARDED_MANIFEST_SHARD_COUNT
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> fingerprint() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeModel.SYNOP_MODEL_SHARDED_MANIFEST_FINGERPRINT
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_SHARDED_MANIFEST_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
