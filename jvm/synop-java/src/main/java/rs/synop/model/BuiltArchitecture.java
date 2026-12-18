package rs.synop.model;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeModel;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Instantiated multi-subnet architecture handle ({@code SynopModelBuiltArchHandle}).
 */
public final class BuiltArchitecture implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    BuiltArchitecture(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    public MemorySegment rawHandle() {
        return handle.get();
    }

    public SynopResult<String> familyName() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    64L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_FAMILY_NAME
                            .invokeExact(h, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> modelType() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    64L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_MODEL_TYPE
                            .invokeExact(h, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<ModelCardInfo> card() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeModel.MODEL_CARD_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_CARD.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ModelCardInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<ModelTopologyInfo> topology() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeModel.MODEL_TOPOLOGY_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_TOPOLOGY.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ModelTopologyInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> paramPathAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    128L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_PARAM_PATH_AT
                            .invokeExact(h, index, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<String> canonicalParamPathAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    128L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_CANONICAL_PARAM_PATH_AT
                            .invokeExact(h, index, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Optional<String>> mapHfKey(String hfKey) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            MemorySegment keySeg = ModelTensorBridge.allocCString(arena, hfKey);
            return ModelTensorBridge.readOptionalDynamicCString(
                    arena,
                    128L,
                    (buf, cap, outLen, outFound) -> (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_MAP_HF_KEY
                            .invokeExact(h, keySeg, buf, cap, outLen, outFound));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> forward(Tensor input, String entryRole) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment roleSeg = ModelTensorBridge.allocCString(arena, entryRole);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_FORWARD
                    .invokeExact(rawHandle(), ModelTensorBridge.unwrap(input), roleSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ModelTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<PrecisionMapManager> precisionManager(String preset) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment presetSeg = ModelTensorBridge.allocCString(arena, preset);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_PRECISION_MANAGER
                    .invokeExact(rawHandle(), presetSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PrecisionMapManager(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<WeightBank> createWeightBank() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_CREATE_WEIGHT_BANK
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new WeightBank(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<AdapterBank> createAdapterBank(WeightBank weightBank, int maxResident) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment wbHandle = weightBank == null ? MemorySegment.NULL : weightBank.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_CREATE_ADAPTER_BANK
                    .invokeExact(rawHandle(), wbHandle, maxResident, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new AdapterBank(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<BoundModelRuntime> createBoundRuntime(AdapterBank adapterBank) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment abHandle = adapterBank == null ? MemorySegment.NULL : adapterBank.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_CREATE_BOUND_RUNTIME
                    .invokeExact(rawHandle(), abHandle, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new BoundModelRuntime(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<StateContainer> stateContainer() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_STATE_CONTAINER
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new StateContainer(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<WeightSourceInfo> inspectWeightSource(String format, byte[] rawBytes) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment fmtSeg = ModelTensorBridge.allocCString(arena, format);
            MemorySegment bytesSeg = ModelTensorBridge.allocBytes(arena, rawBytes);
            long len = rawBytes == null ? 0L : rawBytes.length;
            MemorySegment out = arena.allocate(NativeModel.WEIGHT_SOURCE_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_BUILT_ARCH_INSPECT_WEIGHT_SOURCE
                    .invokeExact(rawHandle(), fmtSeg, bytesSeg, len, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(WeightSourceInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_BUILT_ARCH_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
