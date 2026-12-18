package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.KvQuantDescInfo;

/**
 * RAII wrapper over {@code SynopServeKvQuantDescHandle}.
 */
public final class KvQuantDesc implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private KvQuantDesc(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<KvQuantDesc> denseF32(
            int pageSizeTokens, int numKvHeads, int headDim, int numLayers) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_KV_QUANT_DESC_DENSE_F32.invokeExact(
                    pageSizeTokens, numKvHeads, headDim, numLayers, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new KvQuantDesc(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    MemorySegment rawHandle() {
        return handle.get();
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeServe.SYNOP_SERVE_KV_QUANT_DESC_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<KvQuantDescInfo> info() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeServe.KV_QUANT_DESC_INFO_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_KV_QUANT_DESC_INFO.invokeExact(
                    handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(KvQuantDescInfo.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
