package rs.synop.rl;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeRl;
import rs.synop.rl.RlStructs.WeightSyncReceipt;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopNoOpWeightSyncHandle}.
 */
public final class NoOpWeightSync implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private NoOpWeightSync(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<NoOpWeightSync> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeRl.SYNOP_RL_NOOP_WEIGHT_SYNC_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NoOpWeightSync(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeRl.SYNOP_RL_NOOP_WEIGHT_SYNC_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<WeightSyncReceipt> sync(long generation, List<String> paramNames) {
        try (Arena arena = Arena.ofConfined()) {
            long count = paramNames == null ? 0L : paramNames.size();
            MemorySegment namesPtr = MemorySegment.NULL;
            if (count > 0L) {
                namesPtr = arena.allocate(ValueLayout.ADDRESS, count);
                for (int i = 0; i < paramNames.size(); i++) {
                    String name = paramNames.get(i);
                    namesPtr.setAtIndex(
                            ValueLayout.ADDRESS,
                            i,
                            name == null
                                    ? MemorySegment.NULL
                                    : arena.allocateFrom(name, StandardCharsets.UTF_8));
                }
            }
            MemorySegment out = arena.allocate(NativeRl.WEIGHT_SYNC_RECEIPT_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_NOOP_WEIGHT_SYNC_SYNC.invokeExact(
                    handle.get(), generation, namesPtr, count, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(WeightSyncReceipt.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
