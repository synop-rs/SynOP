package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.TokenStreamFrame;

/**
 * RAII wrapper over {@code SynopServeFrameTransportHandle}.
 */
public final class FrameTransport implements AutoCloseable {
    private static final int DEFAULT_DRAIN_CAP = 256;

    private final AtomicReference<MemorySegment> handle;

    private FrameTransport(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<FrameTransport> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_FRAME_TRANSPORT_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FrameTransport(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_FRAME_TRANSPORT_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> injectToken(
            long reqId,
            int tokenId,
            int seqPos,
            boolean hasLogprob,
            float logprob,
            boolean isFinal) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_FRAME_TRANSPORT_INJECT_TOKEN.invokeExact(
                    handle.get(), reqId, tokenId, seqPos, hasLogprob, logprob, isFinal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> pushOutbound(
            long reqId,
            int tokenId,
            int seqPos,
            boolean hasLogprob,
            float logprob,
            boolean isFinal) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_FRAME_TRANSPORT_PUSH_OUTBOUND.invokeExact(
                    handle.get(), reqId, tokenId, seqPos, hasLogprob, logprob, isFinal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<List<TokenStreamFrame>> drainOutbound() {
        return drainOutbound(DEFAULT_DRAIN_CAP);
    }

    public SynopResult<List<TokenStreamFrame>> drainOutbound(int maxFrames) {
        try (Arena arena = Arena.ofConfined()) {
            int cap = Math.max(1, maxFrames);
            MemorySegment buf = arena.allocate(NativeServe.TOKEN_STREAM_FRAME_LAYOUT, cap);
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_FRAME_TRANSPORT_DRAIN_OUTBOUND.invokeExact(
                    handle.get(), buf, (long) cap, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long total = outCount.get(ValueLayout.JAVA_LONG, 0L);
            long copied = Math.min(total, cap);
            long stride = NativeServe.TOKEN_STREAM_FRAME_LAYOUT.byteSize();
            List<TokenStreamFrame> list = new ArrayList<>((int) copied);
            for (long i = 0; i < copied; i++) {
                list.add(TokenStreamFrame.fromNative(buf, i * stride));
            }
            return SynopResult.ok(list);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
