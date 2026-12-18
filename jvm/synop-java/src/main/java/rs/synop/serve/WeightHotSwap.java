package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.WeightSwapReceipt;

/**
 * RAII wrapper over {@code SynopServeWeightHotSwapHandle}.
 */
public final class WeightHotSwap implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private WeightHotSwap(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<WeightHotSwap> create(
            RuntimeBundle runtimeBundle, TelemetrySidecar telemetry) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rbPtr = runtimeBundle == null
                    ? MemorySegment.NULL
                    : runtimeBundle.rawHandle();
            MemorySegment telePtr = telemetry == null
                    ? MemorySegment.NULL
                    : telemetry.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_WEIGHT_HOTSWAP_NEW.invokeExact(
                    rbPtr, telePtr, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new WeightHotSwap(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_WEIGHT_HOTSWAP_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> currentGen() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outGen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_WEIGHT_HOTSWAP_CURRENT_GEN.invokeExact(
                    handle.get(), outGen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outGen.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<WeightSwapReceipt> pushCutover(
            RuntimeBundle runtimeBundle, boolean hasExpectedPrevGen, long expectedPrevGen) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rbPtr = runtimeBundle == null
                    ? MemorySegment.NULL
                    : runtimeBundle.rawHandle();
            MemorySegment outReceipt = arena.allocate(NativeServe.WEIGHT_SWAP_RECEIPT_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_WEIGHT_HOTSWAP_PUSH_CUTOVER.invokeExact(
                    handle.get(), rbPtr, hasExpectedPrevGen, expectedPrevGen, outReceipt);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(WeightSwapReceipt.fromNative(outReceipt));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> commit(long expectedActiveGen) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_WEIGHT_HOTSWAP_COMMIT.invokeExact(
                    handle.get(), expectedActiveGen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<WeightSwapReceipt> rollback() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outReceipt = arena.allocate(NativeServe.WEIGHT_SWAP_RECEIPT_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_WEIGHT_HOTSWAP_ROLLBACK.invokeExact(
                    handle.get(), outReceipt);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(WeightSwapReceipt.fromNative(outReceipt));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
