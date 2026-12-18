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
 * 4-domain precision SSOT map manager handle ({@code SynopModelPrecisionManagerHandle}).
 */
public final class PrecisionMapManager implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    PrecisionMapManager(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    public MemorySegment rawHandle() {
        return handle.get();
    }

    public SynopResult<Long> guardEpoch() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeModel.SYNOP_MODEL_PRECISION_MANAGER_GUARD_EPOCH
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<PrecisionPathInfo> resolvePath(int pathIndex, String role) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment roleSeg = ModelTensorBridge.allocCString(arena, role);
            MemorySegment out = arena.allocate(NativeModel.PRECISION_PATH_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_PRECISION_MANAGER_RESOLVE_PATH
                    .invokeExact(rawHandle(), pathIndex, roleSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(PrecisionPathInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_PRECISION_MANAGER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
