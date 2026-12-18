package rs.synop.graph;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeGraph;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopIrGraphHandle} (static SSA IR graph).
 */
public final class IrGraph implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    IrGraph(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /** Deserializes a zero-pickle {@code SynopModelContainer} AOT binary blob into a new {@link IrGraph}. */
    public static SynopResult<IrGraph> loadAotBytes(byte[] raw) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seg = raw == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_BYTE, raw);
            long len = raw == null ? 0L : raw.length;
            MemorySegment outGraph = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_IR_GRAPH_LOAD_AOT_BYTES.invokeExact(
                    seg, len, outGraph);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new IrGraph(outGraph.get(ValueLayout.ADDRESS, 0L)));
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
                NativeGraph.SYNOP_IR_GRAPH_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> numNodes() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_IR_GRAPH_NUM_NODES.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> numValues() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_IR_GRAPH_NUM_VALUES.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> liveComputeOps() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_IR_GRAPH_LIVE_COMPUTE_OPS.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Boolean> verifyAliasHazardFree() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outOk = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeGraph.SYNOP_IR_GRAPH_VERIFY_ALIAS_HAZARD_FREE.invokeExact(
                    rawHandle(), outOk);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outOk.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Runs the full {@code DCE -> CSE -> Fusion} optimization pipeline in place. */
    public SynopResult<PassReport> optimize() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeGraph.PASS_REPORT_LAYOUT);
            int status = (int) NativeGraph.SYNOP_IR_GRAPH_OPTIMIZE.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PassReport(
                    (int) NativeGraph.VH_PASS_ORIG_LIVE_OPS.get(out, 0L),
                    (int) NativeGraph.VH_PASS_DCE_REMOVED.get(out, 0L),
                    (int) NativeGraph.VH_PASS_CSE_DEDUPED.get(out, 0L),
                    (int) NativeGraph.VH_PASS_FUSED_ADD_RMSNORM.get(out, 0L),
                    (int) NativeGraph.VH_PASS_FUSED_BIAS_ACT.get(out, 0L),
                    (int) NativeGraph.VH_PASS_OPT_LIVE_OPS.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Runs epoch-scoped Common Subexpression Elimination in place and returns deduplicated op count. */
    public SynopResult<Integer> csePass() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_IR_GRAPH_CSE_PASS.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Runs Dead Code Elimination in place and returns removed op count. */
    public SynopResult<Integer> dcePass() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_IR_GRAPH_DCE_PASS.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Runs pattern fusion ({@code FusedAddRmsNorm}, {@code FusedBiasAct}) in place. */
    public SynopResult<FusionPassResult> fusionPass() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outAddRms = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outBiasAct = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_IR_GRAPH_FUSION_PASS.invokeExact(
                    rawHandle(), outAddRms, outBiasAct);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FusionPassResult(
                    outAddRms.get(ValueLayout.JAVA_INT, 0L),
                    outBiasAct.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Runs generalized DAG subgraph fusion in place. */
    public SynopResult<GeneralFusionReport> generalFusionPass() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeGraph.GENERAL_FUSION_REPORT_LAYOUT);
            int status = (int) NativeGraph.SYNOP_IR_GRAPH_GENERAL_FUSION_PASS.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GeneralFusionReport(
                    (int) NativeGraph.VH_GFUSION_REGIONS_CREATED.get(out, 0L),
                    (int) NativeGraph.VH_GFUSION_NODES_ABSORBED.get(out, 0L),
                    (int) NativeGraph.VH_GFUSION_ELEMENTWISE_REGIONS.get(out, 0L),
                    (int) NativeGraph.VH_GFUSION_RMSNORM_FUSED_REGIONS.get(out, 0L),
                    (int) NativeGraph.VH_GFUSION_FMA_REWRITES.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Serializes this graph into a zero-pickle AOT container byte array using two-phase sizing. */
    public SynopResult<byte[]> saveAotBytes() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeGraph.SYNOP_IR_GRAPH_SAVE_AOT_BYTES.invokeExact(
                    rawHandle(), MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new byte[0]);
            }
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_BYTE, len);
            status = (int) NativeGraph.SYNOP_IR_GRAPH_SAVE_AOT_BYTES.invokeExact(
                    rawHandle(), buf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.toArray(ValueLayout.JAVA_BYTE));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Builds a static reverse-mode MSE backward graph. */
    public SynopResult<IrGraph> buildMseBackward(
            int predVal,
            int targetVal,
            boolean enableCheckpointing) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outGrad = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_GRAPH_BUILD_MSE_BACKWARD.invokeExact(
                    rawHandle(), predVal, targetVal, enableCheckpointing, outGrad);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new IrGraph(outGrad.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Builds a static reverse-mode Cross-Entropy backward graph. */
    public SynopResult<IrGraph> buildCeBackward(
            int logitsVal,
            int targetsVal,
            boolean enableCheckpointing) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outGrad = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_GRAPH_BUILD_CE_BACKWARD.invokeExact(
                    rawHandle(), logitsVal, targetsVal, enableCheckpointing, outGrad);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new IrGraph(outGrad.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
