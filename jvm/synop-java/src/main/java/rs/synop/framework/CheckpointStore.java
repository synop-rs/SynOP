package rs.synop.framework;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeFramework;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopCheckpointStoreHandle}.
 */
public final class CheckpointStore implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private CheckpointStore(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<CheckpointStore> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_STORE_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CheckpointStore(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_STORE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<String> save(
            String tag,
            long step,
            long weightGeneration,
            Map<String, float[]> params,
            Map<String, Double> metrics) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment tagSeg = tag == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(tag, StandardCharsets.UTF_8);

            MemorySegment paramNamesPtr = MemorySegment.NULL;
            MemorySegment paramPtrsPtr = MemorySegment.NULL;
            MemorySegment paramLensPtr = MemorySegment.NULL;
            long paramCount = 0L;
            if (params != null && !params.isEmpty()) {
                int n = params.size();
                paramCount = n;
                paramNamesPtr = arena.allocate(ValueLayout.ADDRESS, n);
                paramPtrsPtr = arena.allocate(ValueLayout.ADDRESS, n);
                paramLensPtr = arena.allocate(ValueLayout.JAVA_LONG, n);
                int i = 0;
                for (Map.Entry<String, float[]> entry : params.entrySet()) {
                    String name = entry.getKey();
                    float[] vals = entry.getValue();
                    paramNamesPtr.setAtIndex(
                            ValueLayout.ADDRESS,
                            i,
                            name == null
                                    ? MemorySegment.NULL
                                    : arena.allocateFrom(name, StandardCharsets.UTF_8));
                    if (vals == null || vals.length == 0) {
                        paramPtrsPtr.setAtIndex(ValueLayout.ADDRESS, i, MemorySegment.NULL);
                        paramLensPtr.setAtIndex(ValueLayout.JAVA_LONG, i, 0L);
                    } else {
                        paramPtrsPtr.setAtIndex(
                                ValueLayout.ADDRESS,
                                i,
                                arena.allocateFrom(ValueLayout.JAVA_FLOAT, vals));
                        paramLensPtr.setAtIndex(ValueLayout.JAVA_LONG, i, (long) vals.length);
                    }
                    i++;
                }
            }

            Framework.MetricArrays packed = Framework.packMetrics(arena, metrics);
            long cap = Math.max(256L, (tag == null ? 0L : tag.length() * 4L) + 64L);
            MemorySegment outBuf = arena.allocate(cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);

            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_STORE_SAVE.invokeExact(
                    handle.get(),
                    tagSeg,
                    step,
                    weightGeneration,
                    paramNamesPtr,
                    paramPtrsPtr,
                    paramLensPtr,
                    paramCount,
                    packed.keysPtr(),
                    packed.valsPtr(),
                    packed.count(),
                    outBuf,
                    cap,
                    outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            return SynopResult.ok(NativeCore.readUtf8Bytes(outBuf, len));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<CheckpointSnapshot> load(String tag) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment tagSeg = tag == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(tag, StandardCharsets.UTF_8);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_STORE_LOAD.invokeExact(
                    handle.get(), tagSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CheckpointSnapshot(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> listTagsCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_STORE_LIST_TAGS_COUNT
                    .invokeExact(handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> listTagAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_STORE_LIST_TAG_AT
                    .invokeExact(handle.get(), index, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            MemorySegment buf = arena.allocate(len + 1L);
            status = (int) NativeFramework.SYNOP_FRAMEWORK_CHECKPOINT_STORE_LIST_TAG_AT
                    .invokeExact(handle.get(), index, buf, len + 1L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeCore.readUtf8Bytes(buf, outLen.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
