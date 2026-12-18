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
 * RAII wrapper over {@code SynopCallbackChainHandle}.
 */
public final class CallbackChain implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private CallbackChain(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<CallbackChain> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CALLBACK_CHAIN_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CallbackChain(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeFramework.SYNOP_FRAMEWORK_CALLBACK_CHAIN_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> pushHistory(HistoryCallback history) {
        try {
            MemorySegment histHandle = history == null ? MemorySegment.NULL : history.rawHandle();
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CALLBACK_CHAIN_PUSH_HISTORY
                    .invokeExact(handle.get(), histHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Boolean> isEmpty() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CALLBACK_CHAIN_IS_EMPTY
                    .invokeExact(handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<CallbackAction> emitStepEnd(
            long step, double loss, Map<String, Double> metrics) {
        try (Arena arena = Arena.ofConfined()) {
            Framework.MetricArrays packed = Framework.packMetrics(arena, metrics);
            MemorySegment outAction = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CALLBACK_CHAIN_EMIT_STEP_END
                    .invokeExact(
                            handle.get(),
                            step,
                            loss,
                            packed.keysPtr(),
                            packed.valsPtr(),
                            packed.count(),
                            outAction);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(CallbackAction.fromCode(outAction.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<CallbackAction> emitWeightSync(long step, long generation) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outAction = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CALLBACK_CHAIN_EMIT_WEIGHT_SYNC
                    .invokeExact(handle.get(), step, generation, outAction);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(CallbackAction.fromCode(outAction.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<CallbackAction> emitCheckpointSaved(long step, String tag) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment tagSeg = tag == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(tag, StandardCharsets.UTF_8);
            MemorySegment outAction = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_CALLBACK_CHAIN_EMIT_CHECKPOINT_SAVED
                    .invokeExact(handle.get(), step, tagSeg, outAction);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(CallbackAction.fromCode(outAction.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
