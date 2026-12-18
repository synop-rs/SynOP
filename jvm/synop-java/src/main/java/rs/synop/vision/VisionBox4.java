package rs.synop.vision;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeVision;

/**
 * Axis-aligned 2D bounding box {@code [x1, y1, x2, y2]} matching C99 {@code SynopVisionBox4} (16 bytes).
 */
public record VisionBox4(float x1, float y1, float x2, float y2) {

    static MemorySegment toNativeArray(Arena arena, VisionBox4[] boxes) {
        if (boxes == null) {
            return MemorySegment.NULL;
        }
        long stride = NativeVision.VISION_BOX4_LAYOUT.byteSize();
        MemorySegment seg = arena.allocate(stride * boxes.length, NativeVision.VISION_BOX4_LAYOUT.byteAlignment());
        for (int i = 0; i < boxes.length; i++) {
            VisionBox4 b = boxes[i];
            long off = i * stride;
            NativeVision.VH_BOX4_X1.set(seg, off, b.x1);
            NativeVision.VH_BOX4_Y1.set(seg, off, b.y1);
            NativeVision.VH_BOX4_X2.set(seg, off, b.x2);
            NativeVision.VH_BOX4_Y2.set(seg, off, b.y2);
        }
        return seg;
    }
}
