package rs.synop.dist;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeDist;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopFullyShardConfigHandle} (FSDP2 / HSDP config).
 */
public final class FullyShardConfig implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private FullyShardConfig(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<FullyShardConfig> create(
            boolean reshardAfterForward,
            boolean cpuOffload,
            boolean coalesceAllGather,
            boolean coalesceReduceScatter,
            int prefetchDepth) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeDist.SYNOP_DIST_FULLY_SHARD_CONFIG_NEW.invokeExact(
                    reshardAfterForward,
                    cpuOffload,
                    coalesceAllGather,
                    coalesceReduceScatter,
                    prefetchDepth,
                    outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FullyShardConfig(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeDist.SYNOP_DIST_FULLY_SHARD_CONFIG_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
