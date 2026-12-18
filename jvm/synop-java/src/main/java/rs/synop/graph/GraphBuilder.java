package rs.synop.graph;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeGraph;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopGraphBuilderHandle} (SSA IR graph builder).
 */
public final class GraphBuilder implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GraphBuilder(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GraphBuilder> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_GRAPH_BUILDER_NEW.invokeExact(outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GraphBuilder(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeGraph.SYNOP_GRAPH_BUILDER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    /** Adds an input tensor value; {@code dtype} may be {@code null} (defaults to {@code f32}). */
    public SynopResult<Integer> input(long[] dims, String dtype) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dimsSeg = dims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long rank = dims == null ? 0L : dims.length;
            MemorySegment dtypeSeg = dtype == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(dtype, StandardCharsets.UTF_8);
            MemorySegment outVal = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_BUILDER_INPUT.invokeExact(
                    rawHandle(), dimsSeg, rank, dtypeSeg, outVal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outVal.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> param(String name, Tensor tensor) {
        return paramRaw(name, tensor == null ? MemorySegment.NULL : tensor.rawHandle());
    }

    public SynopResult<Integer> param(String name, GraphTensor tensor) {
        return paramRaw(name, tensor == null ? MemorySegment.NULL : tensor.rawHandle());
    }

    private SynopResult<Integer> paramRaw(String name, MemorySegment tensorHandle) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = name == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(name, StandardCharsets.UTF_8);
            MemorySegment outVal = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_BUILDER_PARAM.invokeExact(
                    rawHandle(), nameSeg, tensorHandle, outVal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outVal.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> add(int a, int b) {
        return binaryOp(NativeGraph.SYNOP_GRAPH_BUILDER_ADD, a, b);
    }

    public SynopResult<Integer> sub(int a, int b) {
        return binaryOp(NativeGraph.SYNOP_GRAPH_BUILDER_SUB, a, b);
    }

    public SynopResult<Integer> mul(int a, int b) {
        return binaryOp(NativeGraph.SYNOP_GRAPH_BUILDER_MUL, a, b);
    }

    public SynopResult<Integer> scale(int x, float factor) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outVal = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_BUILDER_SCALE.invokeExact(
                    rawHandle(), x, factor, outVal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outVal.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> matmul(int a, int b, boolean transposeB) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outVal = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_BUILDER_MATMUL.invokeExact(
                    rawHandle(), a, b, transposeB, outVal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outVal.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Applies an activation ({@code "relu"}, {@code "gelu"}, {@code "silu"}, {@code "sigmoid"}, {@code "tanh"}; {@code null} defaults to {@code "silu"}). */
    public SynopResult<Integer> activation(int x, String kind) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment kindSeg = kind == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(kind, StandardCharsets.UTF_8);
            MemorySegment outVal = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_BUILDER_ACTIVATION.invokeExact(
                    rawHandle(), x, kindSeg, outVal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outVal.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> rmsnorm(int x, int weight, float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outVal = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_BUILDER_RMSNORM.invokeExact(
                    rawHandle(), x, weight, eps, outVal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outVal.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> swiglu(int gate, int up) {
        return binaryOp(NativeGraph.SYNOP_GRAPH_BUILDER_SWIGLU, gate, up);
    }

    public SynopResult<Void> setOutputs(int... outputs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outSeg = outputs == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, outputs);
            long count = outputs == null ? 0L : outputs.length;
            int status = (int) NativeGraph.SYNOP_GRAPH_BUILDER_SET_OUTPUTS.invokeExact(
                    rawHandle(), outSeg, count);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Consumes the builder state and finalizes it into an owned {@link IrGraph}. */
    public SynopResult<IrGraph> build() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outGraph = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_GRAPH_BUILDER_BUILD.invokeExact(
                    rawHandle(), outGraph);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new IrGraph(outGraph.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private SynopResult<Integer> binaryOp(MethodHandle mh, int a, int b) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outVal = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) mh.invokeExact(rawHandle(), a, b, outVal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outVal.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
