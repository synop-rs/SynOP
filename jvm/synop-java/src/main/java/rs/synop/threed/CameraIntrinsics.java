package rs.synop.threed;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeThreeD;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Pinhole camera intrinsics & extrinsics matching C99 {@code SynopCameraIntrinsics} (72 bytes).
 */
public record CameraIntrinsics(
        int width,
        int height,
        float fx,
        float fy,
        float cx,
        float cy,
        float[] viewR,
        float[] viewT
) {
    public CameraIntrinsics {
        if (viewR == null || viewR.length != 9) {
            throw new IllegalArgumentException("viewR must have length 9");
        }
        if (viewT == null || viewT.length != 3) {
            throw new IllegalArgumentException("viewT must have length 3");
        }
        viewR = viewR.clone();
        viewT = viewT.clone();
    }

    public static SynopResult<CameraIntrinsics> identity(int width, int height, float focal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeThreeD.CAMERA_INTRINSICS_LAYOUT);
            int status = (int) NativeThreeD.SYNOP_3D_CAMERA_INTRINSICS_IDENTITY.invokeExact(
                    width, height, focal, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    static CameraIntrinsics fromNative(MemorySegment seg) {
        float[] r = new float[9];
        for (int i = 0; i < 9; i++) {
            r[i] = seg.get(ValueLayout.JAVA_FLOAT, NativeThreeD.OFF_CAM_VIEW_R + (long) i * Float.BYTES);
        }
        float[] t = new float[3];
        for (int i = 0; i < 3; i++) {
            t[i] = seg.get(ValueLayout.JAVA_FLOAT, NativeThreeD.OFF_CAM_VIEW_T + (long) i * Float.BYTES);
        }
        return new CameraIntrinsics(
                (int) NativeThreeD.VH_CAM_WIDTH.get(seg, 0L),
                (int) NativeThreeD.VH_CAM_HEIGHT.get(seg, 0L),
                (float) NativeThreeD.VH_CAM_FX.get(seg, 0L),
                (float) NativeThreeD.VH_CAM_FY.get(seg, 0L),
                (float) NativeThreeD.VH_CAM_CX.get(seg, 0L),
                (float) NativeThreeD.VH_CAM_CY.get(seg, 0L),
                r,
                t);
    }

    MemorySegment toNative(Arena arena) {
        MemorySegment seg = arena.allocate(NativeThreeD.CAMERA_INTRINSICS_LAYOUT);
        NativeThreeD.VH_CAM_WIDTH.set(seg, 0L, width);
        NativeThreeD.VH_CAM_HEIGHT.set(seg, 0L, height);
        NativeThreeD.VH_CAM_FX.set(seg, 0L, fx);
        NativeThreeD.VH_CAM_FY.set(seg, 0L, fy);
        NativeThreeD.VH_CAM_CX.set(seg, 0L, cx);
        NativeThreeD.VH_CAM_CY.set(seg, 0L, cy);
        for (int i = 0; i < 9; i++) {
            seg.set(ValueLayout.JAVA_FLOAT, NativeThreeD.OFF_CAM_VIEW_R + (long) i * Float.BYTES, viewR[i]);
        }
        for (int i = 0; i < 3; i++) {
            seg.set(ValueLayout.JAVA_FLOAT, NativeThreeD.OFF_CAM_VIEW_T + (long) i * Float.BYTES, viewT[i]);
        }
        return seg;
    }
}
