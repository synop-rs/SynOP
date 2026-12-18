package rs.synop.model;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeModel;

/**
 * Immutable mirror of C99 POD {@code SynopModelTopologyInfo} (120 bytes, align 8).
 */
public record ModelTopologyInfo(
        long roleCapabilitiesBits,
        int subnetCount,
        int paramCount,
        int edgeCount,
        int portBindingCount,
        String modelId
) {
    static ModelTopologyInfo readFrom(MemorySegment seg) {
        return new ModelTopologyInfo(
                (long) NativeModel.VH_TOPO_ROLE_CAPABILITIES_BITS.get(seg, 0L),
                (int) NativeModel.VH_TOPO_SUBNET_COUNT.get(seg, 0L),
                (int) NativeModel.VH_TOPO_PARAM_COUNT.get(seg, 0L),
                (int) NativeModel.VH_TOPO_EDGE_COUNT.get(seg, 0L),
                (int) NativeModel.VH_TOPO_PORT_BINDING_COUNT.get(seg, 0L),
                ModelTensorBridge.readFixedCString(seg, NativeModel.OFF_TOPO_MODEL_ID, 96));
    }
}
