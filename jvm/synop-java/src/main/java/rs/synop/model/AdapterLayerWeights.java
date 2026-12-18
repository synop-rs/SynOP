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
 * Per-layer LoRA or Steering adapter weights handle ({@code SynopModelAdapterLayerWeightsHandle}).
 */
public final class AdapterLayerWeights implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private AdapterLayerWeights(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<AdapterLayerWeights> lora(
            int pathIndex, Tensor loraA, Tensor loraB, short rank, float alpha) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_ADAPTER_LAYER_LORA.invokeExact(
                    pathIndex,
                    ModelTensorBridge.unwrap(loraA),
                    ModelTensorBridge.unwrap(loraB),
                    rank,
                    alpha,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new AdapterLayerWeights(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<AdapterLayerWeights> steering(
            int pathIndex, Tensor vector, float alpha) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_ADAPTER_LAYER_STEERING.invokeExact(
                    pathIndex,
                    ModelTensorBridge.unwrap(vector),
                    alpha,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new AdapterLayerWeights(out.get(ValueLayout.ADDRESS, 0L)));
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

    public SynopResult<Tensor> apply(Tensor baseWeight) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_ADAPTER_LAYER_APPLY.invokeExact(
                    rawHandle(), ModelTensorBridge.unwrap(baseWeight), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ModelTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_ADAPTER_LAYER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
