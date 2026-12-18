package rs.synop.inspect;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.inspect.InspectTypes.PluginSummaryInfo;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeInspect;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopPluginRegistryHandle} (diagnostic plugin registry).
 */
public final class PluginRegistry implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private PluginRegistry(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<PluginRegistry> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeInspect.SYNOP_INSPECT_PLUGIN_REGISTRY_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PluginRegistry(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeInspect.SYNOP_INSPECT_PLUGIN_REGISTRY_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<PluginSummaryInfo[]> summaries() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_PLUGIN_REGISTRY_SUMMARIES.invokeExact(
                    rawHandle(), MemorySegment.NULL, 0L, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int count = Math.toIntExact(outCount.get(ValueLayout.JAVA_LONG, 0L));
            if (count == 0) {
                return SynopResult.ok(new PluginSummaryInfo[0]);
            }
            MemorySegment arr = arena.allocate(NativeInspect.PLUGIN_SUMMARY_INFO_LAYOUT, count);
            status = (int) NativeInspect.SYNOP_INSPECT_PLUGIN_REGISTRY_SUMMARIES.invokeExact(
                    rawHandle(), arr, (long) count, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long stride = NativeInspect.PLUGIN_SUMMARY_INFO_LAYOUT.byteSize();
            PluginSummaryInfo[] items = new PluginSummaryInfo[count];
            for (int i = 0; i < count; i++) {
                MemorySegment elem = arr.asSlice((long) i * stride, stride);
                items[i] = new PluginSummaryInfo(
                        TensorBridge.readFixedCString(elem, NativeInspect.OFF_PLUGIN_NAME, 64L),
                        TensorBridge.readFixedCString(elem, NativeInspect.OFF_PLUGIN_DESCRIPTION, 128L));
            }
            return SynopResult.ok(items);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
