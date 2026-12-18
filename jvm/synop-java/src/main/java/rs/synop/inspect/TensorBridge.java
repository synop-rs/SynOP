package rs.synop.inspect;

import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import rs.synop.core.Tensor;

/**
 * Package-private bridge for converting {@link Tensor} handles and reading fixed-size C strings
 * inside {@code rs.synop.inspect}.
 */
final class TensorBridge {
    private TensorBridge() {}

    static MemorySegment unwrap(Tensor tensor) {
        return tensor == null ? MemorySegment.NULL : tensor.rawHandle();
    }

    static String readFixedCString(MemorySegment structSeg, long offset, long maxBytes) {
        MemorySegment slice = structSeg.asSlice(offset, maxBytes);
        int len = 0;
        while (len < maxBytes && slice.get(java.lang.foreign.ValueLayout.JAVA_BYTE, len) != 0) {
            len++;
        }
        if (len == 0) {
            return "";
        }
        byte[] bytes = new byte[len];
        MemorySegment.copy(slice, java.lang.foreign.ValueLayout.JAVA_BYTE, 0L, bytes, 0, len);
        return new String(bytes, StandardCharsets.UTF_8);
    }
}
