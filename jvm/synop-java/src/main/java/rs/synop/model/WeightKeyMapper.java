package rs.synop.model;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeModel;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Bidirectional HuggingFace &lt;-&gt; SynOP checkpoint key mapper handle
 * ({@code SynopModelWeightKeyMapperHandle}).
 */
public final class WeightKeyMapper implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private WeightKeyMapper(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<WeightKeyMapper> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_WEIGHT_KEY_MAPPER_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new WeightKeyMapper(out.get(ValueLayout.ADDRESS, 0L)));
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

    public SynopResult<Void> addExact(String hfKey, String synopKey) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment hfSeg = ModelTensorBridge.allocCString(arena, hfKey);
            MemorySegment sySeg = ModelTensorBridge.allocCString(arena, synopKey);
            int status = (int) NativeModel.SYNOP_MODEL_WEIGHT_KEY_MAPPER_ADD_EXACT
                    .invokeExact(rawHandle(), hfSeg, sySeg);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> addPrefix(String hfPrefix, String synopPrefix) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment hfSeg = ModelTensorBridge.allocCString(arena, hfPrefix);
            MemorySegment sySeg = ModelTensorBridge.allocCString(arena, synopPrefix);
            int status = (int) NativeModel.SYNOP_MODEL_WEIGHT_KEY_MAPPER_ADD_PREFIX
                    .invokeExact(rawHandle(), hfSeg, sySeg);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> ruleCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeModel.SYNOP_MODEL_WEIGHT_KEY_MAPPER_RULE_COUNT
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Optional<String>> mapHfToSynop(String hfKey) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            MemorySegment keySeg = ModelTensorBridge.allocCString(arena, hfKey);
            return ModelTensorBridge.readOptionalDynamicCString(
                    arena,
                    128L,
                    (buf, cap, outLen, outFound) -> (int) NativeModel.SYNOP_MODEL_WEIGHT_KEY_MAPPER_MAP_HF_TO_SYNOP
                            .invokeExact(h, keySeg, buf, cap, outLen, outFound));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Optional<String>> mapSynopToHf(String synopKey) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            MemorySegment keySeg = ModelTensorBridge.allocCString(arena, synopKey);
            return ModelTensorBridge.readOptionalDynamicCString(
                    arena,
                    128L,
                    (buf, cap, outLen, outFound) -> (int) NativeModel.SYNOP_MODEL_WEIGHT_KEY_MAPPER_MAP_SYNOP_TO_HF
                            .invokeExact(h, keySeg, buf, cap, outLen, outFound));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_WEIGHT_KEY_MAPPER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
