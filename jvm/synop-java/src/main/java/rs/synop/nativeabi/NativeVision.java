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
 * {@code cpp/include/synop/synop_c_vision.h} (2 C99 POD structs, 67 functions).
 */
public final class NativeVision {
    private NativeVision() {}

    // =========================================================================
    // Constants (matching synop_c_vision.h)
    // =========================================================================

    public static final int SYNOP_VISION_GRID_PAD_ZEROS = 0;
    public static final int SYNOP_VISION_GRID_PAD_BORDER = 1;
    public static final int SYNOP_VISION_GRID_PAD_REFLECTION = 2;

    public static final int SYNOP_VISION_PAD_CONSTANT = 0;
    public static final int SYNOP_VISION_PAD_REFLECT = 1;
    public static final int SYNOP_VISION_PAD_EDGE = 2;

    // =========================================================================
    // C99 POD Struct Layouts (2/2 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** {@code SynopVisionBox4}: 16 bytes, align 4. */
    public static final StructLayout VISION_BOX4_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("x1"),
            ValueLayout.JAVA_FLOAT.withName("y1"),
            ValueLayout.JAVA_FLOAT.withName("x2"),
            ValueLayout.JAVA_FLOAT.withName("y2")
    );

    public static final VarHandle VH_BOX4_X1 =
            VISION_BOX4_LAYOUT.varHandle(PathElement.groupElement("x1"));
    public static final VarHandle VH_BOX4_Y1 =
            VISION_BOX4_LAYOUT.varHandle(PathElement.groupElement("y1"));
    public static final VarHandle VH_BOX4_X2 =
            VISION_BOX4_LAYOUT.varHandle(PathElement.groupElement("x2"));
    public static final VarHandle VH_BOX4_Y2 =
            VISION_BOX4_LAYOUT.varHandle(PathElement.groupElement("y2"));

    /** {@code SynopVisionLayerCatalog}: 128 bytes, align 4. */
    public static final StructLayout VISION_LAYER_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count"),
            ValueLayout.JAVA_INT.withName("block_count"),
            ValueLayout.JAVA_INT.withName("reexported_nn_layer_count"),
            ValueLayout.JAVA_INT.withName("op_fn_count"),
            ValueLayout.JAVA_INT.withName("adaptive_avg_pool2d_bytes"),
            ValueLayout.JAVA_INT.withName("avg_pool2d_bytes"),
            ValueLayout.JAVA_INT.withName("batch_norm1d_bytes"),
            ValueLayout.JAVA_INT.withName("batch_norm2d_bytes"),
            ValueLayout.JAVA_INT.withName("conv1d_bytes"),
            ValueLayout.JAVA_INT.withName("conv2d_bytes"),
            ValueLayout.JAVA_INT.withName("drop_path_bytes"),
            ValueLayout.JAVA_INT.withName("dropout2d_bytes"),
            ValueLayout.JAVA_INT.withName("group_norm_bytes"),
            ValueLayout.JAVA_INT.withName("instance_norm2d_bytes"),
            ValueLayout.JAVA_INT.withName("layer_norm_bytes"),
            ValueLayout.JAVA_INT.withName("max_pool2d_bytes"),
            ValueLayout.JAVA_INT.withName("pad2d_bytes"),
            ValueLayout.JAVA_INT.withName("pixel_shuffle_bytes"),
            ValueLayout.JAVA_INT.withName("pixel_unshuffle_bytes"),
            ValueLayout.JAVA_INT.withName("upsample2d_bytes"),
            ValueLayout.JAVA_INT.withName("convnext_block_bytes"),
            ValueLayout.JAVA_INT.withName("fpn_bytes"),
            ValueLayout.JAVA_INT.withName("layer_scale2d_bytes"),
            ValueLayout.JAVA_INT.withName("mbconv_block_bytes"),
            ValueLayout.JAVA_INT.withName("patch_embed2d_bytes"),
            ValueLayout.JAVA_INT.withName("squeeze_excite2d_bytes"),
            ValueLayout.JAVA_INT.withName("swin_block_bytes"),
            ValueLayout.JAVA_INT.withName("vit_block_bytes"),
            ValueLayout.JAVA_INT.withName("grid_padding_mode_bytes"),
            ValueLayout.JAVA_INT.withName("pad_mode_bytes"),
            ValueLayout.JAVA_INT.withName("vision_pipeline_bytes"),
            ValueLayout.JAVA_INT.withName("vision_transform_op_bytes")
    );

    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));
    public static final VarHandle VH_CAT_BLOCK_COUNT =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("block_count"));
    public static final VarHandle VH_CAT_REEXPORTED_NN_LAYER_COUNT =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("reexported_nn_layer_count"));
    public static final VarHandle VH_CAT_OP_FN_COUNT =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("op_fn_count"));
    public static final VarHandle VH_CAT_ADAPTIVE_AVG_POOL2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("adaptive_avg_pool2d_bytes"));
    public static final VarHandle VH_CAT_AVG_POOL2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("avg_pool2d_bytes"));
    public static final VarHandle VH_CAT_BATCH_NORM1D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("batch_norm1d_bytes"));
    public static final VarHandle VH_CAT_BATCH_NORM2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("batch_norm2d_bytes"));
    public static final VarHandle VH_CAT_CONV1D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("conv1d_bytes"));
    public static final VarHandle VH_CAT_CONV2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("conv2d_bytes"));
    public static final VarHandle VH_CAT_DROP_PATH_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("drop_path_bytes"));
    public static final VarHandle VH_CAT_DROPOUT2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("dropout2d_bytes"));
    public static final VarHandle VH_CAT_GROUP_NORM_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("group_norm_bytes"));
    public static final VarHandle VH_CAT_INSTANCE_NORM2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("instance_norm2d_bytes"));
    public static final VarHandle VH_CAT_LAYER_NORM_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("layer_norm_bytes"));
    public static final VarHandle VH_CAT_MAX_POOL2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("max_pool2d_bytes"));
    public static final VarHandle VH_CAT_PAD2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pad2d_bytes"));
    public static final VarHandle VH_CAT_PIXEL_SHUFFLE_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pixel_shuffle_bytes"));
    public static final VarHandle VH_CAT_PIXEL_UNSHUFFLE_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pixel_unshuffle_bytes"));
    public static final VarHandle VH_CAT_UPSAMPLE2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("upsample2d_bytes"));
    public static final VarHandle VH_CAT_CONVNEXT_BLOCK_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("convnext_block_bytes"));
    public static final VarHandle VH_CAT_FPN_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("fpn_bytes"));
    public static final VarHandle VH_CAT_LAYER_SCALE2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("layer_scale2d_bytes"));
    public static final VarHandle VH_CAT_MBCONV_BLOCK_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("mbconv_block_bytes"));
    public static final VarHandle VH_CAT_PATCH_EMBED2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("patch_embed2d_bytes"));
    public static final VarHandle VH_CAT_SQUEEZE_EXCITE2D_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("squeeze_excite2d_bytes"));
    public static final VarHandle VH_CAT_SWIN_BLOCK_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("swin_block_bytes"));
    public static final VarHandle VH_CAT_VIT_BLOCK_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("vit_block_bytes"));
    public static final VarHandle VH_CAT_GRID_PADDING_MODE_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("grid_padding_mode_bytes"));
    public static final VarHandle VH_CAT_PAD_MODE_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pad_mode_bytes"));
    public static final VarHandle VH_CAT_VISION_PIPELINE_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("vision_pipeline_bytes"));
    public static final VarHandle VH_CAT_VISION_TRANSFORM_OP_BYTES =
            VISION_LAYER_CATALOG_LAYOUT.varHandle(PathElement.groupElement("vision_transform_op_bytes"));

    // =========================================================================
    // 1. Spatial, Detection & Window Ops (14 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_VISION_ROI_ALIGN_2D = SynopNativeLib.downcall(
            "synop_vision_roi_align_2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_GRID_SAMPLE_2D = SynopNativeLib.downcall(
            "synop_vision_grid_sample_2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_BOX_IOU_MATRIX = SynopNativeLib.downcall(
            "synop_vision_box_iou_matrix",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_BOX_IOU_MATRIX_TENSOR = SynopNativeLib.downcall(
            "synop_vision_box_iou_matrix_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_NMS_2D = SynopNativeLib.downcall(
            "synop_vision_nms_2d",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_GIOU_LOSS_BOXES = SynopNativeLib.downcall(
            "synop_vision_giou_loss_boxes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_WINDOW_PARTITION_2D_TENSOR = SynopNativeLib.downcall(
            "synop_vision_window_partition_2d_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_WINDOW_PARTITION_2D_FLAT = SynopNativeLib.downcall(
            "synop_vision_window_partition_2d_flat",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_WINDOW_REVERSE_2D_TENSOR = SynopNativeLib.downcall(
            "synop_vision_window_reverse_2d_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_WINDOW_REVERSE_2D_FLAT = SynopNativeLib.downcall(
            "synop_vision_window_reverse_2d_flat",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_CYCLIC_SHIFT_2D_TENSOR = SynopNativeLib.downcall(
            "synop_vision_cyclic_shift_2d_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_CYCLIC_SHIFT_2D_FLAT = SynopNativeLib.downcall(
            "synop_vision_cyclic_shift_2d_flat",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_FLIP_NCHW_TENSOR = SynopNativeLib.downcall(
            "synop_vision_flip_nchw_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_NORMALIZE_NCHW_TENSOR = SynopNativeLib.downcall(
            "synop_vision_normalize_nchw_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 2. VisionTransforms Static Ops (12 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_VISION_HORIZONTAL_FLIP_NCHW = SynopNativeLib.downcall(
            "synop_vision_horizontal_flip_nchw",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_VERTICAL_FLIP_NCHW = SynopNativeLib.downcall(
            "synop_vision_vertical_flip_nchw",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_RANDOM_HORIZONTAL_FLIP_NCHW = SynopNativeLib.downcall(
            "synop_vision_random_horizontal_flip_nchw",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_RANDOM_VERTICAL_FLIP_NCHW = SynopNativeLib.downcall(
            "synop_vision_random_vertical_flip_nchw",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_PAD_NCHW = SynopNativeLib.downcall(
            "synop_vision_pad_nchw",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_CENTER_CROP_NCHW = SynopNativeLib.downcall(
            "synop_vision_center_crop_nchw",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_RANDOM_CROP_NCHW = SynopNativeLib.downcall(
            "synop_vision_random_crop_nchw",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_RANDOM_RESIZED_CROP_NCHW = SynopNativeLib.downcall(
            "synop_vision_random_resized_crop_nchw",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_COLOR_JITTER_NCHW = SynopNativeLib.downcall(
            "synop_vision_color_jitter_nchw",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_RANDOM_ERASING_NCHW = SynopNativeLib.downcall(
            "synop_vision_random_erasing_nchw",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_NORMALIZE_IMAGE_NCHW = SynopNativeLib.downcall(
            "synop_vision_normalize_image_nchw",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_MIXUP_CUTMIX_BATCH = SynopNativeLib.downcall(
            "synop_vision_mixup_cutmix_batch",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 3. VisionPipeline Handle (15 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_VISION_PIPELINE_NEW = SynopNativeLib.downcall(
            "synop_vision_pipeline_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_PIPELINE_FREE = SynopNativeLib.downcall(
            "synop_vision_pipeline_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_PIPELINE_NUM_OPS = SynopNativeLib.downcall(
            "synop_vision_pipeline_num_ops",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_PIPELINE_ADD_HORIZONTAL_FLIP = SynopNativeLib.downcall(
            "synop_vision_pipeline_add_horizontal_flip",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_PIPELINE_ADD_VERTICAL_FLIP = SynopNativeLib.downcall(
            "synop_vision_pipeline_add_vertical_flip",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_PIPELINE_ADD_RANDOM_HORIZONTAL_FLIP = SynopNativeLib.downcall(
            "synop_vision_pipeline_add_random_horizontal_flip",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT));

    public static final MethodHandle SYNOP_VISION_PIPELINE_ADD_RANDOM_VERTICAL_FLIP = SynopNativeLib.downcall(
            "synop_vision_pipeline_add_random_vertical_flip",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT));

    public static final MethodHandle SYNOP_VISION_PIPELINE_ADD_CENTER_CROP = SynopNativeLib.downcall(
            "synop_vision_pipeline_add_center_crop",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_VISION_PIPELINE_ADD_RANDOM_CROP = SynopNativeLib.downcall(
            "synop_vision_pipeline_add_random_crop",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_VISION_PIPELINE_ADD_RANDOM_RESIZED_CROP = SynopNativeLib.downcall(
            "synop_vision_pipeline_add_random_resized_crop",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT));

    public static final MethodHandle SYNOP_VISION_PIPELINE_ADD_COLOR_JITTER = SynopNativeLib.downcall(
            "synop_vision_pipeline_add_color_jitter",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT));

    public static final MethodHandle SYNOP_VISION_PIPELINE_ADD_RANDOM_ERASING = SynopNativeLib.downcall(
            "synop_vision_pipeline_add_random_erasing",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT));

    public static final MethodHandle SYNOP_VISION_PIPELINE_ADD_PAD = SynopNativeLib.downcall(
            "synop_vision_pipeline_add_pad",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT));

    public static final MethodHandle SYNOP_VISION_PIPELINE_ADD_NORMALIZE = SynopNativeLib.downcall(
            "synop_vision_pipeline_add_normalize",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_VISION_PIPELINE_APPLY = SynopNativeLib.downcall(
            "synop_vision_pipeline_apply",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 4. Vision Backbone Blocks (25 functions)
    // =========================================================================

    private static final FunctionDescriptor UNARY_FORWARD_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    public static final MethodHandle SYNOP_VISION_LAYER_SCALE2D_NEW = SynopNativeLib.downcall(
            "synop_vision_layer_scale2d_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_LAYER_SCALE2D_FREE = SynopNativeLib.downcall(
            "synop_vision_layer_scale2d_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_LAYER_SCALE2D_FORWARD_NCHW = SynopNativeLib.downcall(
            "synop_vision_layer_scale2d_forward_nchw",
            UNARY_FORWARD_DESC);

    public static final MethodHandle SYNOP_VISION_LAYER_SCALE2D_FORWARD_LAST_DIM = SynopNativeLib.downcall(
            "synop_vision_layer_scale2d_forward_last_dim",
            UNARY_FORWARD_DESC);

    public static final MethodHandle SYNOP_VISION_SQUEEZE_EXCITE2D_NEW = SynopNativeLib.downcall(
            "synop_vision_squeeze_excite2d_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_SQUEEZE_EXCITE2D_FREE = SynopNativeLib.downcall(
            "synop_vision_squeeze_excite2d_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_SQUEEZE_EXCITE2D_FORWARD = SynopNativeLib.downcall(
            "synop_vision_squeeze_excite2d_forward",
            UNARY_FORWARD_DESC);

    public static final MethodHandle SYNOP_VISION_MBCONV_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_vision_mbconv_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_MBCONV_BLOCK_FREE = SynopNativeLib.downcall(
            "synop_vision_mbconv_block_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_MBCONV_BLOCK_FORWARD = SynopNativeLib.downcall(
            "synop_vision_mbconv_block_forward",
            UNARY_FORWARD_DESC);

    public static final MethodHandle SYNOP_VISION_CONVNEXT_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_vision_convnext_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_CONVNEXT_BLOCK_FREE = SynopNativeLib.downcall(
            "synop_vision_convnext_block_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_CONVNEXT_BLOCK_FORWARD = SynopNativeLib.downcall(
            "synop_vision_convnext_block_forward",
            UNARY_FORWARD_DESC);

    public static final MethodHandle SYNOP_VISION_SWIN_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_vision_swin_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_SWIN_BLOCK_FREE = SynopNativeLib.downcall(
            "synop_vision_swin_block_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_SWIN_BLOCK_FORWARD_NHWC = SynopNativeLib.downcall(
            "synop_vision_swin_block_forward_nhwc",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_PATCH_EMBED2D_NEW = SynopNativeLib.downcall(
            "synop_vision_patch_embed2d_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_PATCH_EMBED2D_FREE = SynopNativeLib.downcall(
            "synop_vision_patch_embed2d_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_PATCH_EMBED2D_FORWARD = SynopNativeLib.downcall(
            "synop_vision_patch_embed2d_forward",
            UNARY_FORWARD_DESC);

    public static final MethodHandle SYNOP_VISION_VIT_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_vision_vit_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_VIT_BLOCK_FREE = SynopNativeLib.downcall(
            "synop_vision_vit_block_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_VIT_BLOCK_FORWARD = SynopNativeLib.downcall(
            "synop_vision_vit_block_forward",
            UNARY_FORWARD_DESC);

    public static final MethodHandle SYNOP_VISION_FPN_NEW = SynopNativeLib.downcall(
            "synop_vision_fpn_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_FPN_FREE = SynopNativeLib.downcall(
            "synop_vision_fpn_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_VISION_FPN_FORWARD_PYRAMID = SynopNativeLib.downcall(
            "synop_vision_fpn_forward_pyramid",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 5. Full 43-Symbol Layer Catalog (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_VISION_LAYER_CATALOG = SynopNativeLib.downcall(
            "synop_vision_layer_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
}
