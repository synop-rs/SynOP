package rs.synop.graph;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeGraph;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopGraphTracerHandle} (dynamic graph tracer).
 */
public final class GraphTracer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GraphTracer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GraphTracer> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_GRAPH_TRACER_NEW.invokeExact(outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GraphTracer(outHandle.get(ValueLayout.ADDRESS, 0L)));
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

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeGraph.SYNOP_GRAPH_TRACER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> input(long[] dims, String dtype) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dimsSeg = dims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long rank = dims == null ? 0L : dims.length;
            MemorySegment dtypeSeg = dtype == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(dtype, StandardCharsets.UTF_8);
            MemorySegment outTid = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_TRACER_INPUT.invokeExact(
                    rawHandle(), dimsSeg, rank, dtypeSeg, outTid);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outTid.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> add(int a, int b) {
        return binaryOp(NativeGraph.SYNOP_GRAPH_TRACER_ADD, a, b);
    }

    public SynopResult<Integer> sub(int a, int b) {
        return binaryOp(NativeGraph.SYNOP_GRAPH_TRACER_SUB, a, b);
    }

    public SynopResult<Integer> mul(int a, int b) {
        return binaryOp(NativeGraph.SYNOP_GRAPH_TRACER_MUL, a, b);
    }

    public SynopResult<Integer> scale(int x, float factor) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTid = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_TRACER_SCALE.invokeExact(
                    rawHandle(), x, factor, outTid);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outTid.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> relu(int x) {
        return unaryOp(NativeGraph.SYNOP_GRAPH_TRACER_RELU, x);
    }

    public SynopResult<Integer> gelu(int x) {
        return unaryOp(NativeGraph.SYNOP_GRAPH_TRACER_GELU, x);
    }

    public SynopResult<Integer> silu(int x) {
        return unaryOp(NativeGraph.SYNOP_GRAPH_TRACER_SILU, x);
    }

    public SynopResult<Integer> matmul(int a, int b, boolean transposeB) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTid = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_TRACER_MATMUL.invokeExact(
                    rawHandle(), a, b, transposeB, outTid);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outTid.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> swiglu(int gate, int up) {
        return binaryOp(NativeGraph.SYNOP_GRAPH_TRACER_SWIGLU, gate, up);
    }

    /** Finalizes this tracer with the given output traced tensor IDs into a static {@link IrGraph}. */
    public SynopResult<IrGraph> finish(int... outputs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outsSeg = outputs == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, outputs);
            long count = outputs == null ? 0L : outputs.length;
            MemorySegment outGraph = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_GRAPH_TRACER_FINISH.invokeExact(
                    rawHandle(), outsSeg, count, outGraph);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new IrGraph(outGraph.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private SynopResult<Integer> unaryOp(MethodHandle mh, int x) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTid = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) mh.invokeExact(rawHandle(), x, outTid);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outTid.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private SynopResult<Integer> binaryOp(MethodHandle mh, int a, int b) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTid = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) mh.invokeExact(rawHandle(), a, b, outTid);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outTid.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
