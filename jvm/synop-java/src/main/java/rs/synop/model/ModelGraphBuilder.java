package rs.synop.model;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeModel;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Composable multi-subnet model DAG builder handle ({@code SynopModelGraphBuilderHandle}).
 */
public final class ModelGraphBuilder implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ModelGraphBuilder(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ModelGraphBuilder> create(String modelId, int hiddenSize) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment idSeg = ModelTensorBridge.allocCString(arena, modelId);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_GRAPH_BUILDER_NEW
                    .invokeExact(idSeg, hiddenSize, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ModelGraphBuilder(out.get(ValueLayout.ADDRESS, 0L)));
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

    public SynopResult<Void> addLinearSubnet(
            String role, int inFeatures, int outFeatures, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment roleSeg = ModelTensorBridge.allocCString(arena, role);
            int status = (int) NativeModel.SYNOP_MODEL_GRAPH_BUILDER_ADD_LINEAR_SUBNET
                    .invokeExact(rawHandle(), roleSeg, inFeatures, outFeatures, seed);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> connectPorts(
            String srcRole, String srcPort, String dstRole, String dstPort) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srSeg = ModelTensorBridge.allocCString(arena, srcRole);
            MemorySegment spSeg = ModelTensorBridge.allocCString(arena, srcPort);
            MemorySegment drSeg = ModelTensorBridge.allocCString(arena, dstRole);
            MemorySegment dpSeg = ModelTensorBridge.allocCString(arena, dstPort);
            int status = (int) NativeModel.SYNOP_MODEL_GRAPH_BUILDER_CONNECT_PORTS
                    .invokeExact(rawHandle(), srSeg, spSeg, drSeg, dpSeg);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> pinFp32CoordPath(String canonicalPath) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pathSeg = ModelTensorBridge.allocCString(arena, canonicalPath);
            int status = (int) NativeModel.SYNOP_MODEL_GRAPH_BUILDER_PIN_FP32_COORD_PATH
                    .invokeExact(rawHandle(), pathSeg);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<ModelTopologyInfo> buildSummary() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeModel.MODEL_TOPOLOGY_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_GRAPH_BUILDER_BUILD_SUMMARY
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ModelTopologyInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_GRAPH_BUILDER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
