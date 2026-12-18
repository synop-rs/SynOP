package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopServeEngineHandle} (top-level Layer 5 ServingEngine facade).
 */
public final class ServingEngine implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ServingEngine(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ServingEngine> create(
            String modelId,
            RuntimeBundle runtimeBundle,
            KvCacheManager kvManager,
            PrefixRadixCache prefixCache,
            TelemetrySidecar telemetry,
            ServingGovernance governance,
            int maxQueueDepth) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment modelSeg = modelId == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(modelId);
            MemorySegment rbPtr = runtimeBundle == null
                    ? MemorySegment.NULL
                    : runtimeBundle.rawHandle();
            MemorySegment kmPtr = kvManager == null
                    ? MemorySegment.NULL
                    : kvManager.rawHandle();
            MemorySegment pcPtr = prefixCache == null
                    ? MemorySegment.NULL
                    : prefixCache.rawHandle();
            MemorySegment telePtr = telemetry == null
                    ? MemorySegment.NULL
                    : telemetry.rawHandle();
            MemorySegment govPtr = governance == null
                    ? MemorySegment.NULL
                    : governance.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_ENGINE_NEW.invokeExact(
                    modelSeg, rbPtr, kmPtr, pcPtr, telePtr, govPtr, maxQueueDepth, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ServingEngine(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_ENGINE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<String> modelId() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_ENGINE_MODEL_ID.invokeExact(
                    handle.get(), MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok("");
            }
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_BYTE, len + 1L);
            status = (int) NativeServe.SYNOP_SERVE_ENGINE_MODEL_ID.invokeExact(
                    handle.get(), buf, len + 1L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            byte[] bytes = buf.asSlice(0L, len).toArray(ValueLayout.JAVA_BYTE);
            return SynopResult.ok(new String(bytes, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> activeWeightGen() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outGen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_ENGINE_ACTIVE_WEIGHT_GEN.invokeExact(
                    handle.get(), outGen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outGen.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<SloSnapshot> sloSnapshot() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeServe.SLO_SNAPSHOT_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_ENGINE_SLO_SNAPSHOT.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(SloSnapshot.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Boolean> gracefulDrain(long timeoutMs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDrained = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeServe.SYNOP_SERVE_ENGINE_GRACEFUL_DRAIN.invokeExact(
                    handle.get(), timeoutMs, outDrained);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outDrained.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
