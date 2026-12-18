package rs.synop.model;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeModel;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Typed multimodal payload handle with GATE-07 FP32 coordinate validation
 * ({@code SynopModelModalityPayloadHandle}).
 */
public final class ModalityPayload implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ModalityPayload(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ModalityPayload> create(String kind, Tensor primary) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment kindSeg = ModelTensorBridge.allocCString(arena, kind);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_MODALITY_PAYLOAD_NEW
                    .invokeExact(kindSeg, ModelTensorBridge.unwrap(primary), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ModalityPayload(out.get(ValueLayout.ADDRESS, 0L)));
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

    public SynopResult<Boolean> validate() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeModel.SYNOP_MODEL_MODALITY_PAYLOAD_VALIDATE
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> kind() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    64L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_MODALITY_PAYLOAD_KIND
                            .invokeExact(h, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_MODALITY_PAYLOAD_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
