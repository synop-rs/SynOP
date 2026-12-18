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
 * Parsed HuggingFace {@code config.json} handle ({@code SynopModelHfConfigHandle}).
 */
public final class HfConfig implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private HfConfig(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<HfConfig> fromJson(String json) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment jsonSeg = ModelTensorBridge.allocCString(arena, json);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_HF_CONFIG_FROM_JSON.invokeExact(jsonSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new HfConfig(out.get(ValueLayout.ADDRESS, 0L)));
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

    public SynopResult<HfConfigInfo> info() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeModel.HF_CONFIG_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_HF_CONFIG_INFO.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(HfConfigInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> architectureAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    64L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_HF_CONFIG_ARCHITECTURE_AT
                            .invokeExact(h, index, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_HF_CONFIG_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
