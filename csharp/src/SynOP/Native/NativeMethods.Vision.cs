using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 3 `synop-vision` POD Structs (exact C99 ABI parity with synop_c_vision.h)
    // ============================================================================

    /// <summary>Exact 16-byte C99 POD matching SynopVisionBox4 (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopVisionBox4Native
    {
        public float X1;
        public float Y1;
        public float X2;
        public float Y2;
    }

    /// <summary>Exact 128-byte C99 POD matching SynopVisionLayerCatalog (SYNOP_STATIC_ASSERT == 128).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopVisionLayerCatalogNative
    {
        public uint PubUseSymbolCount;
        public uint BlockCount;
        public uint ReexportedNnLayerCount;
        public uint OpFnCount;
        public uint AdaptiveAvgPool2dBytes;
        public uint AvgPool2dBytes;
        public uint BatchNorm1dBytes;
        public uint BatchNorm2dBytes;
        public uint Conv1dBytes;
        public uint Conv2dBytes;
        public uint DropPathBytes;
        public uint Dropout2dBytes;
        public uint GroupNormBytes;
        public uint InstanceNorm2dBytes;
        public uint LayerNormBytes;
        public uint MaxPool2dBytes;
        public uint Pad2dBytes;
        public uint PixelShuffleBytes;
        public uint PixelUnshuffleBytes;
        public uint Upsample2dBytes;
        public uint ConvnextBlockBytes;
        public uint FpnBytes;
        public uint LayerScale2dBytes;
        public uint MbconvBlockBytes;
        public uint PatchEmbed2dBytes;
        public uint SqueezeExcite2dBytes;
        public uint SwinBlockBytes;
        public uint VitBlockBytes;
        public uint GridPaddingModeBytes;
        public uint PadModeBytes;
        public uint VisionPipelineBytes;
        public uint VisionTransformOpBytes;
    }

    /// <summary>
    /// Layer 3 `synop-vision` P/Invoke declarations over Pure C99 `synop_c_vision.h` (`libsynop_ffi`).
    /// Covers 100.0% of all 67 symbols (Spatial/Detection/Window ops, VisionTransforms,
    /// VisionPipeline, 8 Backbone Blocks, and Layer Catalog) with strictly blittable signatures
    /// for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsVision
    {
        static NativeMethodsVision()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. Spatial, Detection & Window Ops (14 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_roi_align_2d(
            IntPtr feat,
            IntPtr rois,
            uint pooledH,
            uint pooledW,
            float spatialScale,
            int samplingRatio,
            [MarshalAs(UnmanagedType.I1)] bool aligned,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_grid_sample_2d(
            IntPtr input,
            IntPtr grid,
            [MarshalAs(UnmanagedType.I1)] bool nearest,
            uint paddingMode,
            [MarshalAs(UnmanagedType.I1)] bool alignCorners,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_box_iou_matrix(
            SynopVisionBox4Native* boxes1,
            nuint n1,
            SynopVisionBox4Native* boxes2,
            nuint n2,
            float* outIou,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_box_iou_matrix_tensor(
            IntPtr boxes1,
            IntPtr boxes2,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_nms_2d(
            SynopVisionBox4Native* boxes,
            float* scores,
            nuint count,
            float iouThreshold,
            uint* outKeep,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_giou_loss_boxes(
            SynopVisionBox4Native* pred,
            SynopVisionBox4Native* target,
            nuint count,
            float* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_window_partition_2d_tensor(
            IntPtr x,
            uint windowSize,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_window_partition_2d_flat(
            float* x,
            nuint xLen,
            uint batch,
            uint height,
            uint width,
            uint channels,
            uint windowSize,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_window_reverse_2d_tensor(
            IntPtr windows,
            uint batch,
            uint height,
            uint width,
            uint channels,
            uint windowSize,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_window_reverse_2d_flat(
            float* windows,
            nuint windowsLen,
            uint batch,
            uint height,
            uint width,
            uint channels,
            uint windowSize,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_cyclic_shift_2d_tensor(
            IntPtr x,
            int shiftH,
            int shiftW,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_cyclic_shift_2d_flat(
            float* x,
            nuint xLen,
            uint batch,
            uint height,
            uint width,
            uint channels,
            int shiftH,
            int shiftW,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_flip_nchw_tensor(
            IntPtr x,
            [MarshalAs(UnmanagedType.I1)] bool vertical,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_normalize_nchw_tensor(
            IntPtr x,
            float* mean,
            float* stdVals,
            nuint channels,
            IntPtr* outHandle
        );

        // ============================================================================
        // 2. VisionTransforms Static Ops (12 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_horizontal_flip_nchw(
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_vertical_flip_nchw(
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_random_horizontal_flip_nchw(
            IntPtr x,
            float p,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_random_vertical_flip_nchw(
            IntPtr x,
            float p,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pad_nchw(
            IntPtr x,
            uint padTop,
            uint padBottom,
            uint padLeft,
            uint padRight,
            uint padMode,
            float fill,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_center_crop_nchw(
            IntPtr x,
            uint outH,
            uint outW,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_random_crop_nchw(
            IntPtr x,
            uint outH,
            uint outW,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_random_resized_crop_nchw(
            IntPtr x,
            uint outH,
            uint outW,
            float scaleMin,
            float scaleMax,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_color_jitter_nchw(
            IntPtr x,
            float brightness,
            float contrast,
            float saturation,
            float hue,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_random_erasing_nchw(
            IntPtr x,
            float p,
            float scaleMin,
            float scaleMax,
            float value,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_normalize_image_nchw(
            IntPtr x,
            float* mean,
            float* stdVals,
            nuint channels,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_mixup_cutmix_batch(
            IntPtr images,
            uint* labels,
            nuint numLabels,
            uint numClasses,
            [MarshalAs(UnmanagedType.I1)] bool useCutmix,
            ulong seed,
            IntPtr* outImages,
            IntPtr* outLabels,
            float* outLam
        );

        // ============================================================================
        // 3. VisionPipeline Handle (15 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_vision_pipeline_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_num_ops(IntPtr handle, nuint* outNumOps);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_add_horizontal_flip(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_add_vertical_flip(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_add_random_horizontal_flip(IntPtr handle, float p);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_add_random_vertical_flip(IntPtr handle, float p);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_add_center_crop(IntPtr handle, uint outH, uint outW);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_add_random_crop(IntPtr handle, uint outH, uint outW);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_add_random_resized_crop(
            IntPtr handle,
            uint outH,
            uint outW,
            float scaleMin,
            float scaleMax
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_add_color_jitter(
            IntPtr handle,
            float brightness,
            float contrast,
            float saturation,
            float hue
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_add_random_erasing(
            IntPtr handle,
            float p,
            float scaleMin,
            float scaleMax,
            float value
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_add_pad(
            IntPtr handle,
            uint padTop,
            uint padBottom,
            uint padLeft,
            uint padRight,
            uint padMode,
            float fill
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_add_normalize(
            IntPtr handle,
            float* mean,
            float* stdVals,
            nuint channels
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_pipeline_apply(
            IntPtr handle,
            IntPtr x,
            ulong seed,
            IntPtr* outHandle
        );

        // ============================================================================
        // 4. Vision Backbone Blocks (25 symbols across 8 handles)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_layer_scale2d_new(
            uint channels,
            float initValue,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_vision_layer_scale2d_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_layer_scale2d_forward_nchw(
            IntPtr handle,
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_layer_scale2d_forward_last_dim(
            IntPtr handle,
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_squeeze_excite2d_new(
            uint channels,
            float rdRatio,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_vision_squeeze_excite2d_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_squeeze_excite2d_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_mbconv_block_new(
            uint inChannels,
            uint outChannels,
            uint expandRatio,
            uint kernelSize,
            uint stride,
            float seRatio,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_vision_mbconv_block_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_mbconv_block_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_convnext_block_new(
            uint channels,
            uint gridH,
            uint gridW,
            uint kernelSize,
            uint mlpRatio,
            float layerScaleInit,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_vision_convnext_block_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_convnext_block_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_swin_block_new(
            uint dim,
            uint numHeads,
            uint windowSize,
            uint shiftSize,
            uint mlpRatio,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_vision_swin_block_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_swin_block_forward_nhwc(
            IntPtr handle,
            IntPtr x,
            uint batch,
            uint height,
            uint width,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_patch_embed2d_new(
            uint inChans,
            uint embedDim,
            uint patchSize,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_vision_patch_embed2d_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_patch_embed2d_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_vit_block_new(
            uint dim,
            uint numHeads,
            uint mlpRatio,
            float layerScaleInit,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_vision_vit_block_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_vit_block_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_fpn_new(
            uint* inChannelsList,
            nuint numLevels,
            uint outChannels,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_vision_fpn_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_fpn_forward_pyramid(
            IntPtr handle,
            IntPtr* features,
            nuint numLevels,
            IntPtr* outFeatures,
            nuint outCap,
            nuint* outCount
        );

        // ============================================================================
        // 5. Full 43-Symbol Layer Catalog (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_vision_layer_catalog(SynopVisionLayerCatalogNative* outCatalog);
    }
}
