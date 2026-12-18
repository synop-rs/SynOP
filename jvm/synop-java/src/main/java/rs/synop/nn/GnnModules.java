package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeNn;
import rs.synop.nn.NnEnums.ScatterReduceOp;
import rs.synop.nn.NnOutputs.GraphBatchCounts;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Section 8 of {@code synop_c_nn.h}: Graph Neural Networks (GraphBatch, GcnConv,
 * GATv2, GraphSAGE, GIN, MPNNEdge, RGCN, GlobalPool, and GPSBlock).
 */
public final class GnnModules {
    private GnnModules() {}

    // =========================================================================
    // GraphBatch
    // =========================================================================

    public static final class GraphBatch implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private GraphBatch(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<GraphBatch> create(
                long numNodes, int[] edgeSrc, int[] edgeDst,
                int[] nodeGraphId, long numGraphs) {
            long numEdges = edgeSrc == null ? 0L : edgeSrc.length;
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment srcSeg = NnTensorBridge.allocInts(arena, edgeSrc);
                MemorySegment dstSeg = NnTensorBridge.allocInts(arena, edgeDst);
                MemorySegment gidSeg = NnTensorBridge.allocInts(arena, nodeGraphId);
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GRAPH_BATCH_NEW.invokeExact(
                        numNodes, srcSeg, dstSeg, numEdges, gidSeg, numGraphs, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new GraphBatch(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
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
                    NativeNn.SYNOP_NN_GRAPH_BATCH_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<GraphBatchCounts> counts() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outNodes = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment outEdges = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_GRAPH_BATCH_COUNTS.invokeExact(
                        rawHandle(), outNodes, outEdges);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new GraphBatchCounts(
                        outNodes.get(ValueLayout.JAVA_LONG, 0L),
                        outEdges.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Void> setEdgeAttr(Tensor edgeAttr) {
            try {
                int s = (int) NativeNn.SYNOP_NN_GRAPH_BATCH_SET_EDGE_ATTR.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(edgeAttr));
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(null)
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Void> setEdgeType(int[] edgeType) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment etSeg = NnTensorBridge.allocInts(arena, edgeType);
                long numEdges = edgeType == null ? 0L : edgeType.length;
                int s = (int) NativeNn.SYNOP_NN_GRAPH_BATCH_SET_EDGE_TYPE.invokeExact(
                        rawHandle(), etSeg, numEdges);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(null)
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // GcnConv
    // =========================================================================

    public static final class GcnConv implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private GcnConv(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<GcnConv> create(long inFeatures, long outFeatures, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GCN_CONV_NEW.invokeExact(
                        inFeatures, outFeatures, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new GcnConv(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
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
                    NativeNn.SYNOP_NN_GCN_CONV_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(
                Tensor x, Tensor edgeSrc, Tensor edgeDst, Tensor edgeWeight) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GCN_CONV_FORWARD.invokeExact(
                        rawHandle(),
                        NnTensorBridge.unwrap(x),
                        NnTensorBridge.unwrap(edgeSrc),
                        NnTensorBridge.unwrap(edgeDst),
                        NnTensorBridge.unwrap(edgeWeight),
                        out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // GraphLayer (GATv2, SAGE, GIN, MPNNEdge, RGCN, GlobalPool, GPSBlock)
    // =========================================================================

    public static final class GraphLayer implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private GraphLayer(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<GraphLayer> gatv2(
                long inDim, long outHeadDim, long numHeads, float negSlope, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GRAPH_GATV2_NEW.invokeExact(
                        inDim, outHeadDim, numHeads, negSlope, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new GraphLayer(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<GraphLayer> sage(
                long inDim, long outDim, ScatterReduceOp agg, boolean l2Normalize, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GRAPH_SAGE_NEW.invokeExact(
                        inDim, outDim, agg.tag(), l2Normalize, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new GraphLayer(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<GraphLayer> gin(
                long inDim, long hiddenDim, long outDim, float initEps, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GRAPH_GIN_NEW.invokeExact(
                        inDim, hiddenDim, outDim, initEps, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new GraphLayer(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<GraphLayer> mpnnEdge(
                long nodeDim, long edgeDim, long outDim, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GRAPH_MPNN_EDGE_NEW.invokeExact(
                        nodeDim, edgeDim, outDim, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new GraphLayer(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<GraphLayer> rgcn(
                long inDim, long outDim, long numRelations, long numBases, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GRAPH_RGCN_NEW.invokeExact(
                        inDim, outDim, numRelations, numBases, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new GraphLayer(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<GraphLayer> globalPool(ScatterReduceOp op) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GRAPH_GLOBAL_POOL_NEW.invokeExact(op.tag(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new GraphLayer(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<GraphLayer> gpsBlock(
                long hiddenSize, long numHeads, long ffnHidden, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GRAPH_GPS_BLOCK_NEW.invokeExact(
                        hiddenSize, numHeads, ffnHidden, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new GraphLayer(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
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
                    NativeNn.SYNOP_NN_GRAPH_LAYER_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x, GraphBatch graph) {
            MemorySegment gH = graph == null ? MemorySegment.NULL : graph.rawHandle();
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GRAPH_LAYER_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), gH, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
