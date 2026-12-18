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
 * Compiled parameter path glob matcher handle ({@code SynopModelPathGlobMatcherHandle}).
 */
public final class PathGlobMatcher implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private PathGlobMatcher(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<PathGlobMatcher> compile(String pattern) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment patSeg = ModelTensorBridge.allocCString(arena, pattern);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_PATH_GLOB_MATCHER_NEW
                    .invokeExact(patSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PathGlobMatcher(out.get(ValueLayout.ADDRESS, 0L)));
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

    public SynopResult<String> pattern() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    128L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_PATH_GLOB_MATCHER_PATTERN
                            .invokeExact(h, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Boolean> matches(String path) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pathSeg = ModelTensorBridge.allocCString(arena, path);
            MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeModel.SYNOP_MODEL_PATH_GLOB_MATCHER_MATCHES
                    .invokeExact(rawHandle(), pathSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_PATH_GLOB_MATCHER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
