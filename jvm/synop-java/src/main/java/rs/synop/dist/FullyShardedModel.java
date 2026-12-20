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
 * RAII wrapper over an opaque 8-byte Rust {@code SynopFullyShardedModelHandle} (FSDP2 / 2D HSDP).
 */
public final class FullyShardedModel implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private FullyShardedModel(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<FullyShardedModel> create(DeviceMesh mesh, FullyShardConfig rootCfg) {
        MemorySegment meshHandle = mesh == null ? MemorySegment.NULL : mesh.rawHandle();
        MemorySegment cfgHandle = rootCfg == null ? MemorySegment.NULL : rootCfg.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_FULLY_SHARDED_MODEL_NEW.invokeExact(
                    meshHandle, cfgHandle, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FullyShardedModel(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeDist.SYNOP_DIST_FULLY_SHARDED_MODEL_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> shardMlpUnit(
            String name,
            int hiddenDim,
            int ffnDim,
            float[] w1Init,
            float[] w2Init,
            FullyShardConfig cfg) {
        MemorySegment cfgHandle = cfg == null ? MemorySegment.NULL : cfg.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = name == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(name, StandardCharsets.UTF_8);
            MemorySegment w1Seg = w1Init == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, w1Init);
            long w1Len = w1Init == null ? 0L : w1Init.length;
            MemorySegment w2Seg = w2Init == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, w2Init);
            long w2Len = w2Init == null ? 0L : w2Init.length;
            int status = (int) NativeDist.SYNOP_DIST_FULLY_SHARDED_MODEL_SHARD_MLP_UNIT.invokeExact(
                    rawHandle(), nameSeg, hiddenDim, ffnDim, w1Seg, w1Len, w2Seg, w2Len, cfgHandle);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> numUnits() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeDist.SYNOP_DIST_FULLY_SHARDED_MODEL_NUM_UNITS.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Boolean> isHsdp2d() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeDist.SYNOP_DIST_FULLY_SHARDED_MODEL_IS_HSDP_2D.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
