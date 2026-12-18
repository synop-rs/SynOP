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
 * Lock-free multi-adapter registry and hot-swap bank ({@code SynopModelAdapterBankHandle}).
 */
public final class AdapterBank implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    AdapterBank(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    public MemorySegment rawHandle() {
        return handle.get();
    }

    public SynopResult<Integer> adapterCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeModel.SYNOP_MODEL_ADAPTER_BANK_ADAPTER_COUNT
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> registerAdapter(
            int adapterId,
            String name,
            String role,
            String kind,
            AdapterLayerWeights[] layers) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = ModelTensorBridge.allocCString(arena, name);
            MemorySegment roleSeg = ModelTensorBridge.allocCString(arena, role);
            MemorySegment kindSeg = ModelTensorBridge.allocCString(arena, kind);
            long count = layers == null ? 0L : layers.length;
            MemorySegment layerArr = layers == null
                    ? MemorySegment.NULL
                    : arena.allocate(ValueLayout.ADDRESS, Math.max(1L, count));
            if (layers != null) {
                for (int i = 0; i < layers.length; i++) {
                    MemorySegment lh = layers[i] == null ? MemorySegment.NULL : layers[i].rawHandle();
                    layerArr.setAtIndex(ValueLayout.ADDRESS, i, lh);
                }
            }
            MemorySegment outEpoch = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeModel.SYNOP_MODEL_ADAPTER_BANK_REGISTER_ADAPTER.invokeExact(
                    rawHandle(), adapterId, nameSeg, roleSeg, kindSeg, layerArr, count, outEpoch);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outEpoch.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> swapActiveAdapter(boolean hasAdapterId, int adapterId) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outEpoch = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeModel.SYNOP_MODEL_ADAPTER_BANK_SWAP_ACTIVE_ADAPTER.invokeExact(
                    rawHandle(), hasAdapterId, adapterId, outEpoch);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outEpoch.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> unloadAdapter(int adapterId) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outEpoch = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeModel.SYNOP_MODEL_ADAPTER_BANK_UNLOAD_ADAPTER.invokeExact(
                    rawHandle(), adapterId, outEpoch);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outEpoch.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_ADAPTER_BANK_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
