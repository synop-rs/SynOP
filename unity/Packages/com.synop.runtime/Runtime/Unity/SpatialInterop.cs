#if UNITY_5_3_OR_NEWER
using System;
using UnityEngine;
using SynOP.Safety;
using SynOP.ThreeD;

namespace SynOP.Unity
{
    /// <summary>
    /// Converts Unity Engine spatial primitives (`Camera`, `Transform`, `Vector3`, `Quaternion`)
    /// into SynOP 3DGS / Instant-NGP NeRF / VLA action structures with zero GC allocation.
    /// </summary>
    public static class SpatialInterop
    {
        /// <summary>
        /// Builds a blittable 72-byte `SynOP.ThreeD.CameraIntrinsics` from a Unity `Camera`
        /// (converting Unity's OpenGL right-handed +Y-up / -Z-forward view matrix into
        /// OpenCV/COLMAP pinhole +X-right / +Y-down / +Z-forward extrinsics).
        /// </summary>
        public static SynopResult<CameraIntrinsics> FromUnityCamera(Camera camera, uint width, uint height)
        {
            if (camera == null)
            {
                return SynopResult<CameraIntrinsics>.Err(SynopStatus.ErrNullPointer, "camera is null");
            }
            if (width == 0u || height == 0u)
            {
                return SynopResult<CameraIntrinsics>.Err(SynopStatus.ErrInvalidArg, "width and height must be > 0");
            }

            float vFovDeg = camera.fieldOfView;
            if (float.IsNaN(vFovDeg) || float.IsInfinity(vFovDeg) || vFovDeg <= 0.0f || vFovDeg >= 180.0f)
            {
                return SynopResult<CameraIntrinsics>.Err(SynopStatus.ErrInvalidArg, "camera.fieldOfView must be in (0, 180)");
            }

            float vFovRad = vFovDeg * Mathf.Deg2Rad;
            float fy = 0.5f * height / Mathf.Tan(0.5f * vFovRad);
            float fx = fy;
            float cx = 0.5f * width;
            float cy = 0.5f * height;

            SynopResult<CameraIntrinsics> baseCam = SynopThreeD.CameraIntrinsicsIdentity(width, height, fy);
            if (baseCam.IsErr)
            {
                return baseCam;
            }

            CameraIntrinsics cam = baseCam.Value;
            Matrix4x4 w2c = camera.worldToCameraMatrix;

            // Unity's worldToCameraMatrix targets OpenGL right-handed (+X right, +Y up, -Z forward).
            // Multiplying on the left by diag(1, -1, -1) rotates 180 deg about X (det = +1)
            // into SynOP's OpenCV/COLMAP pinhole convention (+X right, +Y down, +Z forward).
            cam.Fx = fx;
            cam.Fy = fy;
            cam.Cx = cx;
            cam.Cy = cy;

            cam.R00 =  w2c.m00; cam.R01 =  w2c.m01; cam.R02 =  w2c.m02;
            cam.R10 = -w2c.m10; cam.R11 = -w2c.m11; cam.R12 = -w2c.m12;
            cam.R20 = -w2c.m20; cam.R21 = -w2c.m21; cam.R22 = -w2c.m22;

            cam.Tx =  w2c.m03;
            cam.Ty = -w2c.m13;
            cam.Tz = -w2c.m23;
            return SynopResult<CameraIntrinsics>.Ok(cam);
        }

        /// <summary>Writes a Unity `Transform`'s world pose (`pos.xyz`, `rot.xyzw`) into a 7-float observation span.</summary>
        public static void WritePose7(Transform transform, Span<float> dst)
        {
            if (transform == null)
            {
                throw new ArgumentNullException(nameof(transform));
            }
            if (dst.Length < 7)
            {
                throw new ArgumentException("dst must have length >= 7", nameof(dst));
            }

            Vector3 pos = transform.position;
            Quaternion rot = transform.rotation;
            dst[0] = pos.x;
            dst[1] = pos.y;
            dst[2] = pos.z;
            dst[3] = rot.x;
            dst[4] = rot.y;
            dst[5] = rot.z;
            dst[6] = rot.w;
        }
    }
}
#endif
