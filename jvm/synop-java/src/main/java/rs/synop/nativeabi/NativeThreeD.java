package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;

/**
 * Exact Panama FFM struct layouts and downcall {@link MethodHandle} bindings for
 * {@code cpp/include/synop/synop_c_three_d.h} (3 C99 POD structs, 36 functions).
 */
public final class NativeThreeD {
    private NativeThreeD() {}

    // =========================================================================
    // C99 POD Struct Layouts (3/3 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** {@code SynopCameraIntrinsics}: 72 bytes, align 4. */
    public static final StructLayout CAMERA_INTRINSICS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("width"),
            ValueLayout.JAVA_INT.withName("height"),
            ValueLayout.JAVA_FLOAT.withName("fx"),
            ValueLayout.JAVA_FLOAT.withName("fy"),
            ValueLayout.JAVA_FLOAT.withName("cx"),
            ValueLayout.JAVA_FLOAT.withName("cy"),
            MemoryLayout.sequenceLayout(9L, ValueLayout.JAVA_FLOAT).withName("view_r"),
            MemoryLayout.sequenceLayout(3L, ValueLayout.JAVA_FLOAT).withName("view_t")
    );

    public static final VarHandle VH_CAM_WIDTH =
            CAMERA_INTRINSICS_LAYOUT.varHandle(PathElement.groupElement("width"));
    public static final VarHandle VH_CAM_HEIGHT =
            CAMERA_INTRINSICS_LAYOUT.varHandle(PathElement.groupElement("height"));
    public static final VarHandle VH_CAM_FX =
            CAMERA_INTRINSICS_LAYOUT.varHandle(PathElement.groupElement("fx"));
    public static final VarHandle VH_CAM_FY =
            CAMERA_INTRINSICS_LAYOUT.varHandle(PathElement.groupElement("fy"));
    public static final VarHandle VH_CAM_CX =
            CAMERA_INTRINSICS_LAYOUT.varHandle(PathElement.groupElement("cx"));
    public static final VarHandle VH_CAM_CY =
            CAMERA_INTRINSICS_LAYOUT.varHandle(PathElement.groupElement("cy"));
    public static final long OFF_CAM_VIEW_R =
            CAMERA_INTRINSICS_LAYOUT.byteOffset(PathElement.groupElement("view_r"));
    public static final long OFF_CAM_VIEW_T =
            CAMERA_INTRINSICS_LAYOUT.byteOffset(PathElement.groupElement("view_t"));

    /** {@code SynopHashGridConfig}: 20 bytes, align 4. */
    public static final StructLayout HASH_GRID_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("num_levels"),
            ValueLayout.JAVA_INT.withName("table_size"),
            ValueLayout.JAVA_INT.withName("feat_dim"),
            ValueLayout.JAVA_INT.withName("base_resolution"),
            ValueLayout.JAVA_FLOAT.withName("per_level_scale")
    );

    public static final VarHandle VH_HG_NUM_LEVELS =
            HASH_GRID_CONFIG_LAYOUT.varHandle(PathElement.groupElement("num_levels"));
    public static final VarHandle VH_HG_TABLE_SIZE =
            HASH_GRID_CONFIG_LAYOUT.varHandle(PathElement.groupElement("table_size"));
    public static final VarHandle VH_HG_FEAT_DIM =
            HASH_GRID_CONFIG_LAYOUT.varHandle(PathElement.groupElement("feat_dim"));
    public static final VarHandle VH_HG_BASE_RESOLUTION =
            HASH_GRID_CONFIG_LAYOUT.varHandle(PathElement.groupElement("base_resolution"));
    public static final VarHandle VH_HG_PER_LEVEL_SCALE =
            HASH_GRID_CONFIG_LAYOUT.varHandle(PathElement.groupElement("per_level_scale"));

    /** {@code SynopThreeDCatalog}: 44 bytes, align 4. */
    public static final StructLayout THREE_D_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count"),
            ValueLayout.JAVA_INT.withName("op_fn_count"),
            ValueLayout.JAVA_INT.withName("struct_count"),
            ValueLayout.JAVA_INT.withName("camera_intrinsics_bytes"),
            ValueLayout.JAVA_INT.withName("hash_grid_config_bytes"),
            ValueLayout.JAVA_INT.withName("projected_splat_set_bytes"),
            ValueLayout.JAVA_INT.withName("gs3d_scene_bytes"),
            ValueLayout.JAVA_INT.withName("nerf_model_bytes"),
            ValueLayout.JAVA_INT.withName("pointnet2_bytes"),
            ValueLayout.JAVA_INT.withName("default_hash_grid_levels"),
            ValueLayout.JAVA_INT.withName("default_hash_grid_out_dim")
    );

    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            THREE_D_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));
    public static final VarHandle VH_CAT_OP_FN_COUNT =
            THREE_D_CATALOG_LAYOUT.varHandle(PathElement.groupElement("op_fn_count"));
    public static final VarHandle VH_CAT_STRUCT_COUNT =
            THREE_D_CATALOG_LAYOUT.varHandle(PathElement.groupElement("struct_count"));
    public static final VarHandle VH_CAT_CAMERA_INTRINSICS_BYTES =
            THREE_D_CATALOG_LAYOUT.varHandle(PathElement.groupElement("camera_intrinsics_bytes"));
    public static final VarHandle VH_CAT_HASH_GRID_CONFIG_BYTES =
            THREE_D_CATALOG_LAYOUT.varHandle(PathElement.groupElement("hash_grid_config_bytes"));
    public static final VarHandle VH_CAT_PROJECTED_SPLAT_SET_BYTES =
            THREE_D_CATALOG_LAYOUT.varHandle(PathElement.groupElement("projected_splat_set_bytes"));
    public static final VarHandle VH_CAT_GS3D_SCENE_BYTES =
            THREE_D_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gs3d_scene_bytes"));
    public static final VarHandle VH_CAT_NERF_MODEL_BYTES =
            THREE_D_CATALOG_LAYOUT.varHandle(PathElement.groupElement("nerf_model_bytes"));
    public static final VarHandle VH_CAT_POINTNET2_BYTES =
            THREE_D_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pointnet2_bytes"));
    public static final VarHandle VH_CAT_DEFAULT_HASH_GRID_LEVELS =
            THREE_D_CATALOG_LAYOUT.varHandle(PathElement.groupElement("default_hash_grid_levels"));
    public static final VarHandle VH_CAT_DEFAULT_HASH_GRID_OUT_DIM =
            THREE_D_CATALOG_LAYOUT.varHandle(PathElement.groupElement("default_hash_grid_out_dim"));

    // =========================================================================
    // 1. CameraIntrinsics & HashGridConfig POD Helpers (4 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_3D_CAMERA_INTRINSICS_IDENTITY = SynopNativeLib.downcall(
            "synop_3d_camera_intrinsics_identity",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_HASH_GRID_CONFIG_DEFAULT = SynopNativeLib.downcall(
            "synop_3d_hash_grid_config_default",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_HASH_GRID_CONFIG_OUT_DIM = SynopNativeLib.downcall(
            "synop_3d_hash_grid_config_out_dim",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_HASH_GRID_CONFIG_LEVEL_RESOLUTIONS = SynopNativeLib.downcall(
            "synop_3d_hash_grid_config_level_resolutions",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 2. 3D Gaussian Splatting (3DGS) (17 functions)
    // =========================================================================

    private static final FunctionDescriptor PROJECTED_COPY_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS);

    public static final MethodHandle SYNOP_3D_GAUSSIAN_PROJECT_SPLATS = SynopNativeLib.downcall(
            "synop_3d_gaussian_project_splats",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_PROJECTED_SPLATS_FREE = SynopNativeLib.downcall(
            "synop_3d_projected_splats_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_PROJECTED_SPLATS_COUNT = SynopNativeLib.downcall(
            "synop_3d_projected_splats_count",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_PROJECTED_SPLATS_COPY_INDICES = SynopNativeLib.downcall(
            "synop_3d_projected_splats_copy_indices",
            PROJECTED_COPY_DESC);

    public static final MethodHandle SYNOP_3D_PROJECTED_SPLATS_COPY_MEANS2D = SynopNativeLib.downcall(
            "synop_3d_projected_splats_copy_means2d",
            PROJECTED_COPY_DESC);

    public static final MethodHandle SYNOP_3D_PROJECTED_SPLATS_COPY_CONICS = SynopNativeLib.downcall(
            "synop_3d_projected_splats_copy_conics",
            PROJECTED_COPY_DESC);

    public static final MethodHandle SYNOP_3D_PROJECTED_SPLATS_COPY_COLORS = SynopNativeLib.downcall(
            "synop_3d_projected_splats_copy_colors",
            PROJECTED_COPY_DESC);

    public static final MethodHandle SYNOP_3D_PROJECTED_SPLATS_COPY_OPACITIES = SynopNativeLib.downcall(
            "synop_3d_projected_splats_copy_opacities",
            PROJECTED_COPY_DESC);

    public static final MethodHandle SYNOP_3D_PROJECTED_SPLATS_COPY_DEPTHS = SynopNativeLib.downcall(
            "synop_3d_projected_splats_copy_depths",
            PROJECTED_COPY_DESC);

    public static final MethodHandle SYNOP_3D_GAUSSIAN_SPLAT_RASTERIZE_FWD = SynopNativeLib.downcall(
            "synop_3d_gaussian_splat_rasterize_fwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_GAUSSIAN_SPLAT_RASTERIZE_BWD_TENSOR = SynopNativeLib.downcall(
            "synop_3d_gaussian_splat_rasterize_bwd_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_GAUSSIAN_SPLAT_RASTERIZE_BWD_FLAT = SynopNativeLib.downcall(
            "synop_3d_gaussian_splat_rasterize_bwd_flat",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_GS3D_SCENE_NEW = SynopNativeLib.downcall(
            "synop_3d_gs3d_scene_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_GS3D_SCENE_FREE = SynopNativeLib.downcall(
            "synop_3d_gs3d_scene_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_GS3D_SCENE_NUM_GAUSSIANS = SynopNativeLib.downcall(
            "synop_3d_gs3d_scene_num_gaussians",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_GS3D_SCENE_RENDER_CAMERA = SynopNativeLib.downcall(
            "synop_3d_gs3d_scene_render_camera",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_GS3D_SCENE_DENSIFY_AND_PRUNE = SynopNativeLib.downcall(
            "synop_3d_gs3d_scene_densify_and_prune",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 3. Instant-NGP HashGrid & NeRF Volume Rendering (10 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_3D_HASH_GRID_ENCODE_FWD = SynopNativeLib.downcall(
            "synop_3d_hash_grid_encode_fwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_HASH_GRID_ENCODE_BWD = SynopNativeLib.downcall(
            "synop_3d_hash_grid_encode_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_NERF_VOLUME_RENDER_FWD_TENSOR = SynopNativeLib.downcall(
            "synop_3d_nerf_volume_render_fwd_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_NERF_VOLUME_RENDER_FWD_FLAT = SynopNativeLib.downcall(
            "synop_3d_nerf_volume_render_fwd_flat",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_NERF_VOLUME_RENDER_BWD_FLAT = SynopNativeLib.downcall(
            "synop_3d_nerf_volume_render_bwd_flat",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_NERF_VOLUME_RENDER_BWD_TENSOR = SynopNativeLib.downcall(
            "synop_3d_nerf_volume_render_bwd_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_NERF_MODEL_NEW = SynopNativeLib.downcall(
            "synop_3d_nerf_model_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_NERF_MODEL_FREE = SynopNativeLib.downcall(
            "synop_3d_nerf_model_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_NERF_MODEL_QUERY_POINTS = SynopNativeLib.downcall(
            "synop_3d_nerf_model_query_points",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_NERF_MODEL_RENDER_RAYS = SynopNativeLib.downcall(
            "synop_3d_nerf_model_render_rays",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 4. PointNet++ 3D Point-Cloud Set Abstraction (4 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_3D_POINTNET2_NEW = SynopNativeLib.downcall(
            "synop_3d_pointnet2_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_POINTNET2_FREE = SynopNativeLib.downcall(
            "synop_3d_pointnet2_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_POINTNET2_NUM_CENTROIDS = SynopNativeLib.downcall(
            "synop_3d_pointnet2_num_centroids",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_3D_POINTNET2_FORWARD = SynopNativeLib.downcall(
            "synop_3d_pointnet2_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 5. Full 13-Symbol 3D Catalog (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_3D_CATALOG = SynopNativeLib.downcall(
            "synop_3d_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
}
