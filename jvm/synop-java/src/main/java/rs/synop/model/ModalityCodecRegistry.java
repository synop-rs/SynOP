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
 * Multimodal input/output codec registry handle ({@code SynopModelModalityCodecRegistryHandle}).
 */
public final class ModalityCodecRegistry implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ModalityCodecRegistry(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ModalityCodecRegistry> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_MODALITY_CODEC_REGISTRY_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ModalityCodecRegistry(out.get(ValueLayout.ADDRESS, 0L)));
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

    public SynopResult<Void> registerDenseF32Input(int id, String kind, int featureDim) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment kindSeg = ModelTensorBridge.allocCString(arena, kind);
            int status = (int) NativeModel.SYNOP_MODEL_MODALITY_CODEC_REGISTRY_REGISTER_DENSE_F32_INPUT
                    .invokeExact(rawHandle(), id, kindSeg, featureDim);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Boolean> hasInputCodec(String kind) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment kindSeg = ModelTensorBridge.allocCString(arena, kind);
            MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeModel.SYNOP_MODEL_MODALITY_CODEC_REGISTRY_HAS_INPUT_CODEC
                    .invokeExact(rawHandle(), kindSeg, out);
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
                NativeModel.SYNOP_MODEL_MODALITY_CODEC_REGISTRY_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
