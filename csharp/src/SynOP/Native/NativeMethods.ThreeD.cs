using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 3 `synop-3d` POD Structs (exact C99 ABI parity with synop_c_three_d.h)
    // ============================================================================

    /// <summary>Exact 72-byte C99 POD matching SynopCameraIntrinsics (SYNOP_STATIC_ASSERT == 72).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopCameraIntrinsicsNative
    {
        public uint Width;
        public uint Height;
        public float Fx;
        public float Fy;
        public float Cx;
        public float Cy;
        public fixed float ViewR[9];
        public fixed float ViewT[3];
    }

    /// <summary>Exact 20-byte C99 POD matching SynopHashGridConfig (SYNOP_STATIC_ASSERT == 20).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopHashGridConfigNative
    {
        public uint NumLevels;
        public uint TableSize;
        public uint FeatDim;
        public uint BaseResolution;
        public float PerLevelScale;
    }

    /// <summary>Exact 44-byte C99 POD matching SynopThreeDCatalog (SYNOP_STATIC_ASSERT == 44).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopThreeDCatalogNative
    {
        public uint PubUseSymbolCount;
        public uint OpFnCount;
        public uint StructCount;
        public uint CameraIntrinsicsBytes;
        public uint HashGridConfigBytes;
        public uint ProjectedSplatSetBytes;
        public uint Gs3dSceneBytes;
        public uint NerfModelBytes;
        public uint Pointnet2Bytes;
        public uint DefaultHashGridLevels;
        public uint DefaultHashGridOutDim;
    }

    /// <summary>
    /// Layer 3 `synop-3d` P/Invoke declarations over Pure C99 `synop_c_three_d.h` (`libsynop_ffi`).
    /// Covers 100.0% of all 36 symbols (CameraIntrinsics/HashGridConfig helpers, 3D Gaussian Splatting,
    /// Instant-NGP HashGrid &amp; NeRF Volume Rendering, PointNet++ Set Abstraction, and 3D Catalog)
    /// with strictly blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsThreeD
    {
        static NativeMethodsThreeD()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. CameraIntrinsics & HashGridConfig POD Helpers (4 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_camera_intrinsics_identity(
            uint width,
            uint height,
            float focal,
            SynopCameraIntrinsicsNative* outCam
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_hash_grid_config_default(
            SynopHashGridConfigNative* outCfg
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_hash_grid_config_out_dim(
            SynopHashGridConfigNative* cfg,
            uint* outDim
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_hash_grid_config_level_resolutions(
            SynopHashGridConfigNative* cfg,
            uint* outRes,
            nuint cap,
            nuint* outLen
        );

        // ============================================================================
        // 2. 3D Gaussian Splatting (17 symbols across 2 handles)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_gaussian_project_splats(
            float* means3d,
            float* logScales,
            float* quatsWxyz,
            float* shDc,
            float* opacityLogits,
            nuint numGaussians,
            SynopCameraIntrinsicsNative* cam,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_3d_projected_splats_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_projected_splats_count(
            IntPtr handle,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_projected_splats_copy_indices(
            IntPtr handle,
            uint* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_projected_splats_copy_means2d(
            IntPtr handle,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_projected_splats_copy_conics(
            IntPtr handle,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_projected_splats_copy_colors(
            IntPtr handle,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_projected_splats_copy_opacities(
            IntPtr handle,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_projected_splats_copy_depths(
            IntPtr handle,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_gaussian_splat_rasterize_fwd(
            IntPtr means2d,
            IntPtr conics,
            IntPtr colors,
            IntPtr opacities,
            uint height,
            uint width,
            float* bgRgb,
            IntPtr* outImage,
            IntPtr* outTransmittance
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_gaussian_splat_rasterize_bwd_tensor(
            IntPtr dImg,
            IntPtr means2d,
            IntPtr conics,
            IntPtr colors,
            IntPtr opacities,
            uint height,
            uint width,
            float* bgRgb,
            IntPtr* outDMeans2d,
            IntPtr* outDConics,
            IntPtr* outDColors,
            IntPtr* outDOpacities
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_gaussian_splat_rasterize_bwd_flat(
            float* dImg,
            float* means2d,
            float* conics,
            float* colors,
            float* opacities,
            nuint numSplats,
            uint height,
            uint width,
            float* bgRgb,
            float* outDMeans2d,
            float* outDConics,
            float* outDColors,
            float* outDOpacities
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_gs3d_scene_new(
            uint numGaussians,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_3d_gs3d_scene_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_gs3d_scene_num_gaussians(
            IntPtr handle,
            nuint* outNum
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_gs3d_scene_render_camera(
            IntPtr handle,
            SynopCameraIntrinsicsNative* cam,
            float* bgRgb,
            IntPtr* outImage,
            IntPtr* outTransmittance,
            IntPtr* outProjected
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_gs3d_scene_densify_and_prune(
            IntPtr handle,
            float* gradNorms,
            nuint len,
            float gradThreshold,
            float minOpacity,
            nuint* outAdded,
            nuint* outPruned
        );

        // ============================================================================
        // 3. Instant-NGP HashGrid & NeRF Volume Rendering (10 symbols, 1 handle)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_hash_grid_encode_fwd(
            IntPtr coords,
            IntPtr table,
            SynopHashGridConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_hash_grid_encode_bwd(
            IntPtr coords,
            IntPtr dOut,
            SynopHashGridConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_nerf_volume_render_fwd_tensor(
            IntPtr sigmas,
            IntPtr rgbs,
            IntPtr deltas,
            IntPtr zVals,
            uint nRays,
            uint nSamples,
            float* bgRgb,
            IntPtr* outRgb,
            IntPtr* outDepth,
            IntPtr* outAcc,
            IntPtr* outWeights
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_nerf_volume_render_fwd_flat(
            float* sigmas,
            float* rgbs,
            float* deltas,
            float* zVals,
            uint nRays,
            uint nSamples,
            float* bgRgb,
            float* outRgb,
            float* outDepth,
            float* outAcc,
            float* outWeights
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_nerf_volume_render_bwd_flat(
            float* dRgb,
            float* sigmas,
            float* rgbs,
            float* deltas,
            uint nRays,
            uint nSamples,
            float* bgRgb,
            float* outDSigmas,
            float* outDRgbs
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_nerf_volume_render_bwd_tensor(
            IntPtr dRgb,
            IntPtr sigmas,
            IntPtr rgbs,
            IntPtr deltas,
            uint nRays,
            uint nSamples,
            float* bgRgb,
            IntPtr* outDSigmas,
            IntPtr* outDRgbs
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_nerf_model_new(
            SynopHashGridConfigNative* cfg,
            uint hiddenDim,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_3d_nerf_model_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_nerf_model_query_points(
            IntPtr handle,
            IntPtr coords,
            float* outSigmas,
            nuint sigmasCap,
            float* outRgbs,
            nuint rgbsCap,
            nuint* outNumPoints
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_nerf_model_render_rays(
            IntPtr handle,
            IntPtr coords,
            float* deltas,
            float* zVals,
            uint nRays,
            uint nSamples,
            float* bgRgb,
            IntPtr* outRgb,
            IntPtr* outDepth,
            IntPtr* outAcc
        );

        // ============================================================================
        // 4. PointNet++ 3D Point-Cloud Set Abstraction (4 symbols, 1 handle)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_pointnet2_new(
            uint numCentroids,
            float radius,
            uint maxSamples,
            uint coordDim,
            uint inFeatDim,
            uint hiddenDim,
            uint outDim,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_3d_pointnet2_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_pointnet2_num_centroids(
            IntPtr handle,
            nuint* outNumCentroids
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_pointnet2_forward(
            IntPtr handle,
            IntPtr coords,
            IntPtr featuresOpt,
            IntPtr* outCentroidCoords,
            IntPtr* outPooledFeatures,
            uint* outCentroidIndices,
            nuint indicesCap,
            nuint* outNumCentroids
        );

        // ============================================================================
        // 5. Full 13-Symbol 3D Catalog (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_3d_catalog(SynopThreeDCatalogNative* outCatalog);
    }
}
