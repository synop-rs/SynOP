package rs.synop.threed;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeThreeD;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopProjectedSplatSetHandle}.
 */
public final class ProjectedSplatSet implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    ProjectedSplatSet(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeThreeD.SYNOP_3D_PROJECTED_SPLATS_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> count() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeThreeD.SYNOP_3D_PROJECTED_SPLATS_COUNT.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<int[]> copyIndices() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeThreeD.SYNOP_3D_PROJECTED_SPLATS_COPY_INDICES.invokeExact(
                    handle.get(), MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new int[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_INT, len);
            status = (int) NativeThreeD.SYNOP_3D_PROJECTED_SPLATS_COPY_INDICES.invokeExact(
                    handle.get(), outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<float[]> copyMeans2d() {
        return copyFloatBuffer(NativeThreeD.SYNOP_3D_PROJECTED_SPLATS_COPY_MEANS2D);
    }

    public SynopResult<float[]> copyConics() {
        return copyFloatBuffer(NativeThreeD.SYNOP_3D_PROJECTED_SPLATS_COPY_CONICS);
    }

    public SynopResult<float[]> copyColors() {
        return copyFloatBuffer(NativeThreeD.SYNOP_3D_PROJECTED_SPLATS_COPY_COLORS);
    }

    public SynopResult<float[]> copyOpacities() {
        return copyFloatBuffer(NativeThreeD.SYNOP_3D_PROJECTED_SPLATS_COPY_OPACITIES);
    }

    public SynopResult<float[]> copyDepths() {
        return copyFloatBuffer(NativeThreeD.SYNOP_3D_PROJECTED_SPLATS_COPY_DEPTHS);
    }

    private SynopResult<float[]> copyFloatBuffer(MethodHandle fn) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) fn.invokeExact(handle.get(), MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) fn.invokeExact(handle.get(), outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
