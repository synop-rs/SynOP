using System;
using System.Runtime.InteropServices;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Vision
{
    // ============================================================================
    // Strongly-Typed Dispatch Enums (exact C99 tag parity with `synop_c_vision.h`)
    // ============================================================================

    public enum GridPaddingMode : uint
    {
        Zeros = 0u,
        Border = 1u,
        Reflection = 2u,
    }

    public enum PadMode : uint
    {
        Constant = 0u,
        Reflect = 1u,
        Edge = 2u,
    }

    // ============================================================================
    // Blittable POD Mirrors & Structured Results
    // ============================================================================

    /// <summary>Exact 16-byte blittable 2D bounding box `[x1, y1, x2, y2]` matching `SynopVisionBox4`.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct VisionBox4
    {
        public float X1;
        public float Y1;
        public float X2;
        public float Y2;

        public VisionBox4(float x1, float y1, float x2, float y2)
        {
            X1 = x1;
            Y1 = y1;
            X2 = x2;
            Y2 = y2;
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopVisionLayerCatalog` (128B C99 POD).</summary>
    public readonly struct VisionLayerCatalog
    {
        public readonly uint PubUseSymbolCount;
        public readonly uint BlockCount;
        public readonly uint ReexportedNnLayerCount;
        public readonly uint OpFnCount;
        public readonly uint AdaptiveAvgPool2dBytes;
        public readonly uint AvgPool2dBytes;
        public readonly uint BatchNorm1dBytes;
        public readonly uint BatchNorm2dBytes;
        public readonly uint Conv1dBytes;
        public readonly uint Conv2dBytes;
        public readonly uint DropPathBytes;
        public readonly uint Dropout2dBytes;
        public readonly uint GroupNormBytes;
        public readonly uint InstanceNorm2dBytes;
        public readonly uint LayerNormBytes;
        public readonly uint MaxPool2dBytes;
        public readonly uint Pad2dBytes;
        public readonly uint PixelShuffleBytes;
        public readonly uint PixelUnshuffleBytes;
        public readonly uint Upsample2dBytes;
        public readonly uint ConvnextBlockBytes;
        public readonly uint FpnBytes;
        public readonly uint LayerScale2dBytes;
        public readonly uint MbconvBlockBytes;
        public readonly uint PatchEmbed2dBytes;
        public readonly uint SqueezeExcite2dBytes;
        public readonly uint SwinBlockBytes;
        public readonly uint VitBlockBytes;
        public readonly uint GridPaddingModeBytes;
        public readonly uint PadModeBytes;
        public readonly uint VisionPipelineBytes;
        public readonly uint VisionTransformOpBytes;

        internal VisionLayerCatalog(SynopVisionLayerCatalogNative raw)
        {
            PubUseSymbolCount = raw.PubUseSymbolCount;
            BlockCount = raw.BlockCount;
            ReexportedNnLayerCount = raw.ReexportedNnLayerCount;
            OpFnCount = raw.OpFnCount;
            AdaptiveAvgPool2dBytes = raw.AdaptiveAvgPool2dBytes;
            AvgPool2dBytes = raw.AvgPool2dBytes;
            BatchNorm1dBytes = raw.BatchNorm1dBytes;
            BatchNorm2dBytes = raw.BatchNorm2dBytes;
            Conv1dBytes = raw.Conv1dBytes;
            Conv2dBytes = raw.Conv2dBytes;
            DropPathBytes = raw.DropPathBytes;
            Dropout2dBytes = raw.Dropout2dBytes;
            GroupNormBytes = raw.GroupNormBytes;
            InstanceNorm2dBytes = raw.InstanceNorm2dBytes;
            LayerNormBytes = raw.LayerNormBytes;
            MaxPool2dBytes = raw.MaxPool2dBytes;
            Pad2dBytes = raw.Pad2dBytes;
            PixelShuffleBytes = raw.PixelShuffleBytes;
            PixelUnshuffleBytes = raw.PixelUnshuffleBytes;
            Upsample2dBytes = raw.Upsample2dBytes;
            ConvnextBlockBytes = raw.ConvnextBlockBytes;
            FpnBytes = raw.FpnBytes;
            LayerScale2dBytes = raw.LayerScale2dBytes;
            MbconvBlockBytes = raw.MbconvBlockBytes;
            PatchEmbed2dBytes = raw.PatchEmbed2dBytes;
            SqueezeExcite2dBytes = raw.SqueezeExcite2dBytes;
            SwinBlockBytes = raw.SwinBlockBytes;
            VitBlockBytes = raw.VitBlockBytes;
            GridPaddingModeBytes = raw.GridPaddingModeBytes;
            PadModeBytes = raw.PadModeBytes;
            VisionPipelineBytes = raw.VisionPipelineBytes;
            VisionTransformOpBytes = raw.VisionTransformOpBytes;
        }
    }

    /// <summary>Owned result of Mixup / CutMix batch augmentation.</summary>
    public readonly struct MixupCutmixResult : IDisposable
    {
        public readonly Tensor Images;
        public readonly Tensor Labels;
        public readonly float Lam;

        public MixupCutmixResult(Tensor images, Tensor labels, float lam)
        {
            Images = images;
            Labels = labels;
            Lam = lam;
        }

        public void Dispose()
        {
            Images?.Dispose();
            Labels?.Dispose();
        }
    }

    // ============================================================================
    // 1. VisionPipeline (IDisposable Opaque Handle #1)
    // ============================================================================

    public sealed class VisionPipeline : IDisposable
    {
        private IntPtr _handle;

        internal VisionPipeline(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~VisionPipeline()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsVision.synop_vision_pipeline_free(h);
            }
        }

        public static unsafe SynopResult<VisionPipeline> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_pipeline_new(&raw);
            return st == 0u
                ? SynopResult<VisionPipeline>.Ok(new VisionPipeline(raw))
                : SynopResult<VisionPipeline>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> NumOps()
        {
            nuint n = 0;
            uint st = NativeMethodsVision.synop_vision_pipeline_num_ops(_handle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public SynopUnitResult AddHorizontalFlip()
        {
            uint st = NativeMethodsVision.synop_vision_pipeline_add_horizontal_flip(_handle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddVerticalFlip()
        {
            uint st = NativeMethodsVision.synop_vision_pipeline_add_vertical_flip(_handle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddRandomHorizontalFlip(float p = 0.5f)
        {
            uint st = NativeMethodsVision.synop_vision_pipeline_add_random_horizontal_flip(_handle, p);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddRandomVerticalFlip(float p = 0.5f)
        {
            uint st = NativeMethodsVision.synop_vision_pipeline_add_random_vertical_flip(_handle, p);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddCenterCrop(uint outH, uint outW)
        {
            uint st = NativeMethodsVision.synop_vision_pipeline_add_center_crop(_handle, outH, outW);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddRandomCrop(uint outH, uint outW)
        {
            uint st = NativeMethodsVision.synop_vision_pipeline_add_random_crop(_handle, outH, outW);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddRandomResizedCrop(
            uint outH,
            uint outW,
            float scaleMin = 0.08f,
            float scaleMax = 1.0f)
        {
            uint st = NativeMethodsVision.synop_vision_pipeline_add_random_resized_crop(
                _handle, outH, outW, scaleMin, scaleMax);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddColorJitter(
            float brightness = 0.2f,
            float contrast = 0.2f,
            float saturation = 0.2f,
            float hue = 0.1f)
        {
            uint st = NativeMethodsVision.synop_vision_pipeline_add_color_jitter(
                _handle, brightness, contrast, saturation, hue);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddRandomErasing(
            float p = 0.5f,
            float scaleMin = 0.02f,
            float scaleMax = 0.33f,
            float value = 0.0f)
        {
            uint st = NativeMethodsVision.synop_vision_pipeline_add_random_erasing(
                _handle, p, scaleMin, scaleMax, value);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddPad(
            uint padTop,
            uint padBottom,
            uint padLeft,
            uint padRight,
            PadMode mode = PadMode.Constant,
            float fill = 0.0f)
        {
            uint st = NativeMethodsVision.synop_vision_pipeline_add_pad(
                _handle, padTop, padBottom, padLeft, padRight, (uint)mode, fill);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopUnitResult AddNormalize(ReadOnlySpan<float> mean, ReadOnlySpan<float> stdVals)
        {
            if (mean.Length != stdVals.Length)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "mean and stdVals length mismatch"));
            }

            fixed (float* pMean = mean)
            fixed (float* pStd = stdVals)
            {
                uint st = NativeMethodsVision.synop_vision_pipeline_add_normalize(
                    _handle, pMean, pStd, (nuint)mean.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor> Apply(Tensor x, ulong seed = 42UL)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_pipeline_apply(_handle, x.RawHandle, seed, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    // ============================================================================
    // 2. Vision Backbone Blocks (8 × IDisposable Opaque Handles #2..#9)
    // ============================================================================

    public sealed class LayerScale2d : IDisposable
    {
        private IntPtr _handle;

        internal LayerScale2d(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~LayerScale2d()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsVision.synop_vision_layer_scale2d_free(h);
            }
        }

        public static unsafe SynopResult<LayerScale2d> Create(uint channels, float initValue = 1e-6f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_layer_scale2d_new(channels, initValue, &raw);
            return st == 0u
                ? SynopResult<LayerScale2d>.Ok(new LayerScale2d(raw))
                : SynopResult<LayerScale2d>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> ForwardNchw(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_layer_scale2d_forward_nchw(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> ForwardLastDim(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_layer_scale2d_forward_last_dim(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class SqueezeExcite2d : IDisposable
    {
        private IntPtr _handle;

        internal SqueezeExcite2d(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~SqueezeExcite2d()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsVision.synop_vision_squeeze_excite2d_free(h);
            }
        }

        public static unsafe SynopResult<SqueezeExcite2d> Create(
            uint channels,
            float rdRatio = 0.25f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_squeeze_excite2d_new(channels, rdRatio, seed, &raw);
            return st == 0u
                ? SynopResult<SqueezeExcite2d>.Ok(new SqueezeExcite2d(raw))
                : SynopResult<SqueezeExcite2d>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_squeeze_excite2d_forward(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class MbConvBlock : IDisposable
    {
        private IntPtr _handle;

        internal MbConvBlock(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~MbConvBlock()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsVision.synop_vision_mbconv_block_free(h);
            }
        }

        public static unsafe SynopResult<MbConvBlock> Create(
            uint inChannels,
            uint outChannels,
            uint expandRatio = 4u,
            uint kernelSize = 3u,
            uint stride = 1u,
            float seRatio = 0.25f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_mbconv_block_new(
                inChannels, outChannels, expandRatio, kernelSize, stride, seRatio, seed, &raw);
            return st == 0u
                ? SynopResult<MbConvBlock>.Ok(new MbConvBlock(raw))
                : SynopResult<MbConvBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_mbconv_block_forward(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class ConvNeXtBlock : IDisposable
    {
        private IntPtr _handle;

        internal ConvNeXtBlock(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ConvNeXtBlock()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsVision.synop_vision_convnext_block_free(h);
            }
        }

        public static unsafe SynopResult<ConvNeXtBlock> Create(
            uint channels,
            uint gridH,
            uint gridW,
            uint kernelSize = 7u,
            uint mlpRatio = 4u,
            float layerScaleInit = 1e-6f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_convnext_block_new(
                channels, gridH, gridW, kernelSize, mlpRatio, layerScaleInit, seed, &raw);
            return st == 0u
                ? SynopResult<ConvNeXtBlock>.Ok(new ConvNeXtBlock(raw))
                : SynopResult<ConvNeXtBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_convnext_block_forward(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class SwinTransformerBlock : IDisposable
    {
        private IntPtr _handle;

        internal SwinTransformerBlock(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~SwinTransformerBlock()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsVision.synop_vision_swin_block_free(h);
            }
        }

        public static unsafe SynopResult<SwinTransformerBlock> Create(
            uint dim,
            uint numHeads,
            uint windowSize,
            uint shiftSize = 0u,
            uint mlpRatio = 4u,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_swin_block_new(
                dim, numHeads, windowSize, shiftSize, mlpRatio, seed, &raw);
            return st == 0u
                ? SynopResult<SwinTransformerBlock>.Ok(new SwinTransformerBlock(raw))
                : SynopResult<SwinTransformerBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> ForwardNhwc(Tensor x, uint batch, uint height, uint width)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_swin_block_forward_nhwc(
                _handle, x.RawHandle, batch, height, width, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class PatchEmbed2d : IDisposable
    {
        private IntPtr _handle;

        internal PatchEmbed2d(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~PatchEmbed2d()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsVision.synop_vision_patch_embed2d_free(h);
            }
        }

        public static unsafe SynopResult<PatchEmbed2d> Create(
            uint inChans,
            uint embedDim,
            uint patchSize,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_patch_embed2d_new(
                inChans, embedDim, patchSize, seed, &raw);
            return st == 0u
                ? SynopResult<PatchEmbed2d>.Ok(new PatchEmbed2d(raw))
                : SynopResult<PatchEmbed2d>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_patch_embed2d_forward(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class VitVisionBlock : IDisposable
    {
        private IntPtr _handle;

        internal VitVisionBlock(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~VitVisionBlock()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsVision.synop_vision_vit_block_free(h);
            }
        }

        public static unsafe SynopResult<VitVisionBlock> Create(
            uint dim,
            uint numHeads,
            uint mlpRatio = 4u,
            float layerScaleInit = 1e-5f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_vit_block_new(
                dim, numHeads, mlpRatio, layerScaleInit, seed, &raw);
            return st == 0u
                ? SynopResult<VitVisionBlock>.Ok(new VitVisionBlock(raw))
                : SynopResult<VitVisionBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_vit_block_forward(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class FeaturePyramidNetwork : IDisposable
    {
        private IntPtr _handle;

        internal FeaturePyramidNetwork(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~FeaturePyramidNetwork()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsVision.synop_vision_fpn_free(h);
            }
        }

        public static unsafe SynopResult<FeaturePyramidNetwork> Create(
            ReadOnlySpan<uint> inChannelsList,
            uint outChannels,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* pChans = inChannelsList)
            {
                uint st = NativeMethodsVision.synop_vision_fpn_new(
                    pChans, (nuint)inChannelsList.Length, outChannels, seed, &raw);
                return st == 0u
                    ? SynopResult<FeaturePyramidNetwork>.Ok(new FeaturePyramidNetwork(raw))
                    : SynopResult<FeaturePyramidNetwork>.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor[]> ForwardPyramid(ReadOnlySpan<Tensor> features)
        {
            int count = features.Length;
            Span<IntPtr> rawIn = count <= 32 ? stackalloc IntPtr[count] : new IntPtr[count];
            Span<IntPtr> rawOut = count <= 32 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawIn[i] = features[i] != null ? features[i].RawHandle : IntPtr.Zero;
                rawOut[i] = IntPtr.Zero;
            }

            nuint outCount = 0;
            fixed (IntPtr* pIn = rawIn)
            fixed (IntPtr* pOut = rawOut)
            {
                uint st = NativeMethodsVision.synop_vision_fpn_forward_pyramid(
                    _handle, pIn, (nuint)count, pOut, (nuint)count, &outCount);
                if (st != 0u)
                {
                    return SynopResult<Tensor[]>.FromLastError(st);
                }
            }

            int n = checked((int)outCount);
            Tensor[] result = new Tensor[n];
            for (int i = 0; i < n; i++)
            {
                result[i] = new Tensor(rawOut[i]);
            }
            return SynopResult<Tensor[]>.Ok(result);
        }
    }

    // ============================================================================
    // 3. Static Vision Ops, VisionTransforms & Catalog (`SynopVision`)
    // ============================================================================

    public static class SynopVision
    {
        // ---- Spatial, Detection & Window Ops ----

        public static unsafe SynopResult<Tensor> RoiAlign2d(
            Tensor feat,
            Tensor rois,
            uint pooledH,
            uint pooledW,
            float spatialScale = 1.0f,
            int samplingRatio = -1,
            bool aligned = true)
        {
            if (feat == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "feat is null");
            if (rois == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "rois is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_roi_align_2d(
                feat.RawHandle, rois.RawHandle, pooledH, pooledW, spatialScale, samplingRatio, aligned, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> GridSample2d(
            Tensor input,
            Tensor grid,
            bool nearest = false,
            GridPaddingMode paddingMode = GridPaddingMode.Zeros,
            bool alignCorners = false)
        {
            if (input == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "input is null");
            if (grid == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "grid is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_grid_sample_2d(
                input.RawHandle, grid.RawHandle, nearest, (uint)paddingMode, alignCorners, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        /// <summary>Zero-GC pairwise box IoU matrix written directly into caller-supplied span.</summary>
        public static unsafe SynopResult<int> BoxIouMatrixInto(
            ReadOnlySpan<VisionBox4> boxes1,
            ReadOnlySpan<VisionBox4> boxes2,
            Span<float> outIou)
        {
            nuint written = 0;
            fixed (VisionBox4* p1 = boxes1)
            fixed (VisionBox4* p2 = boxes2)
            fixed (float* pOut = outIou)
            {
                uint st = NativeMethodsVision.synop_vision_box_iou_matrix(
                    (SynopVisionBox4Native*)p1,
                    (nuint)boxes1.Length,
                    (SynopVisionBox4Native*)p2,
                    (nuint)boxes2.Length,
                    pOut,
                    (nuint)outIou.Length,
                    &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public static SynopResult<float[]> BoxIouMatrix(
            ReadOnlySpan<VisionBox4> boxes1,
            ReadOnlySpan<VisionBox4> boxes2)
        {
            int total = checked(boxes1.Length * boxes2.Length);
            float[] buf = total > 0 ? new float[total] : Array.Empty<float>();
            SynopResult<int> res = BoxIouMatrixInto(boxes1, boxes2, buf);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<Tensor> BoxIouMatrixTensor(Tensor boxes1, Tensor boxes2)
        {
            if (boxes1 == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "boxes1 is null");
            if (boxes2 == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "boxes2 is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_box_iou_matrix_tensor(
                boxes1.RawHandle, boxes2.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        /// <summary>Zero-GC 2D NMS writing kept box indices directly into caller-supplied span.</summary>
        public static unsafe SynopResult<int> Nms2dInto(
            ReadOnlySpan<VisionBox4> boxes,
            ReadOnlySpan<float> scores,
            float iouThreshold,
            Span<uint> outKeep)
        {
            if (boxes.Length != scores.Length)
            {
                return SynopResult<int>.Err(SynopStatus.ErrInvalidArg, "boxes and scores length mismatch");
            }

            nuint kept = 0;
            fixed (VisionBox4* pBoxes = boxes)
            fixed (float* pScores = scores)
            fixed (uint* pKeep = outKeep)
            {
                uint st = NativeMethodsVision.synop_vision_nms_2d(
                    (SynopVisionBox4Native*)pBoxes,
                    pScores,
                    (nuint)boxes.Length,
                    iouThreshold,
                    pKeep,
                    (nuint)outKeep.Length,
                    &kept);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)kept))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public static SynopResult<uint[]> Nms2d(
            ReadOnlySpan<VisionBox4> boxes,
            ReadOnlySpan<float> scores,
            float iouThreshold)
        {
            if (boxes.Length != scores.Length)
            {
                return SynopResult<uint[]>.Err(SynopStatus.ErrInvalidArg, "boxes and scores length mismatch");
            }

            uint[] buf = boxes.Length > 0 ? new uint[boxes.Length] : Array.Empty<uint>();
            SynopResult<int> res = Nms2dInto(boxes, scores, iouThreshold, buf);
            if (res.IsErr) return SynopResult<uint[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<uint[]>.Ok(buf);
        }

        public static unsafe SynopResult<float> GiouLossBoxes(
            ReadOnlySpan<VisionBox4> pred,
            ReadOnlySpan<VisionBox4> target)
        {
            if (pred.Length != target.Length)
            {
                return SynopResult<float>.Err(SynopStatus.ErrInvalidArg, "pred and target length mismatch");
            }

            float loss = 0.0f;
            fixed (VisionBox4* pPred = pred)
            fixed (VisionBox4* pTarget = target)
            {
                uint st = NativeMethodsVision.synop_vision_giou_loss_boxes(
                    (SynopVisionBox4Native*)pPred,
                    (SynopVisionBox4Native*)pTarget,
                    (nuint)pred.Length,
                    &loss);
                return st == 0u ? SynopResult<float>.Ok(loss) : SynopResult<float>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> WindowPartition2d(Tensor x, uint windowSize)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_window_partition_2d_tensor(x.RawHandle, windowSize, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<int> WindowPartition2dFlatInto(
            ReadOnlySpan<float> x,
            uint batch,
            uint height,
            uint width,
            uint channels,
            uint windowSize,
            Span<float> outBuf)
        {
            nuint written = 0;
            fixed (float* pX = x)
            fixed (float* pOut = outBuf)
            {
                uint st = NativeMethodsVision.synop_vision_window_partition_2d_flat(
                    pX, (nuint)x.Length, batch, height, width, channels, windowSize, pOut, (nuint)outBuf.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public static SynopResult<float[]> WindowPartition2dFlat(
            ReadOnlySpan<float> x,
            uint batch,
            uint height,
            uint width,
            uint channels,
            uint windowSize)
        {
            float[] buf = x.Length > 0 ? new float[x.Length] : Array.Empty<float>();
            SynopResult<int> res = WindowPartition2dFlatInto(x, batch, height, width, channels, windowSize, buf);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<Tensor> WindowReverse2d(
            Tensor windows,
            uint batch,
            uint height,
            uint width,
            uint channels,
            uint windowSize)
        {
            if (windows == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "windows is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_window_reverse_2d_tensor(
                windows.RawHandle, batch, height, width, channels, windowSize, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<int> WindowReverse2dFlatInto(
            ReadOnlySpan<float> windows,
            uint batch,
            uint height,
            uint width,
            uint channels,
            uint windowSize,
            Span<float> outBuf)
        {
            nuint written = 0;
            fixed (float* pWin = windows)
            fixed (float* pOut = outBuf)
            {
                uint st = NativeMethodsVision.synop_vision_window_reverse_2d_flat(
                    pWin, (nuint)windows.Length, batch, height, width, channels, windowSize, pOut, (nuint)outBuf.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public static SynopResult<float[]> WindowReverse2dFlat(
            ReadOnlySpan<float> windows,
            uint batch,
            uint height,
            uint width,
            uint channels,
            uint windowSize)
        {
            float[] buf = windows.Length > 0 ? new float[windows.Length] : Array.Empty<float>();
            SynopResult<int> res = WindowReverse2dFlatInto(windows, batch, height, width, channels, windowSize, buf);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<Tensor> CyclicShift2d(Tensor x, int shiftH, int shiftW)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_cyclic_shift_2d_tensor(x.RawHandle, shiftH, shiftW, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<int> CyclicShift2dFlatInto(
            ReadOnlySpan<float> x,
            uint batch,
            uint height,
            uint width,
            uint channels,
            int shiftH,
            int shiftW,
            Span<float> outBuf)
        {
            nuint written = 0;
            fixed (float* pX = x)
            fixed (float* pOut = outBuf)
            {
                uint st = NativeMethodsVision.synop_vision_cyclic_shift_2d_flat(
                    pX, (nuint)x.Length, batch, height, width, channels, shiftH, shiftW, pOut, (nuint)outBuf.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public static SynopResult<float[]> CyclicShift2dFlat(
            ReadOnlySpan<float> x,
            uint batch,
            uint height,
            uint width,
            uint channels,
            int shiftH,
            int shiftW)
        {
            float[] buf = x.Length > 0 ? new float[x.Length] : Array.Empty<float>();
            SynopResult<int> res = CyclicShift2dFlatInto(x, batch, height, width, channels, shiftH, shiftW, buf);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<Tensor> FlipNchw(Tensor x, bool vertical = false)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_flip_nchw_tensor(x.RawHandle, vertical, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> NormalizeNchw(
            Tensor x,
            ReadOnlySpan<float> mean,
            ReadOnlySpan<float> stdVals)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (mean.Length != stdVals.Length)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "mean and stdVals length mismatch");
            }

            IntPtr raw = IntPtr.Zero;
            fixed (float* pMean = mean)
            fixed (float* pStd = stdVals)
            {
                uint st = NativeMethodsVision.synop_vision_normalize_nchw_tensor(
                    x.RawHandle, pMean, pStd, (nuint)mean.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        // ---- VisionTransforms Static Ops ----

        public static unsafe SynopResult<Tensor> HorizontalFlipNchw(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_horizontal_flip_nchw(x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> VerticalFlipNchw(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_vertical_flip_nchw(x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> RandomHorizontalFlipNchw(
            Tensor x,
            float p = 0.5f,
            ulong seed = 42UL)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_random_horizontal_flip_nchw(x.RawHandle, p, seed, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> RandomVerticalFlipNchw(
            Tensor x,
            float p = 0.5f,
            ulong seed = 42UL)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_random_vertical_flip_nchw(x.RawHandle, p, seed, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> PadNchw(
            Tensor x,
            uint padTop,
            uint padBottom,
            uint padLeft,
            uint padRight,
            PadMode mode = PadMode.Constant,
            float fill = 0.0f)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_pad_nchw(
                x.RawHandle, padTop, padBottom, padLeft, padRight, (uint)mode, fill, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> CenterCropNchw(Tensor x, uint outH, uint outW)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_center_crop_nchw(x.RawHandle, outH, outW, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> RandomCropNchw(
            Tensor x,
            uint outH,
            uint outW,
            ulong seed = 42UL)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_random_crop_nchw(x.RawHandle, outH, outW, seed, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> RandomResizedCropNchw(
            Tensor x,
            uint outH,
            uint outW,
            float scaleMin = 0.08f,
            float scaleMax = 1.0f,
            ulong seed = 42UL)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_random_resized_crop_nchw(
                x.RawHandle, outH, outW, scaleMin, scaleMax, seed, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> ColorJitterNchw(
            Tensor x,
            float brightness = 0.2f,
            float contrast = 0.2f,
            float saturation = 0.2f,
            float hue = 0.1f,
            ulong seed = 42UL)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_color_jitter_nchw(
                x.RawHandle, brightness, contrast, saturation, hue, seed, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> RandomErasingNchw(
            Tensor x,
            float p = 0.5f,
            float scaleMin = 0.02f,
            float scaleMax = 0.33f,
            float value = 0.0f,
            ulong seed = 42UL)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsVision.synop_vision_random_erasing_nchw(
                x.RawHandle, p, scaleMin, scaleMax, value, seed, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> NormalizeImageNchw(
            Tensor x,
            ReadOnlySpan<float> mean,
            ReadOnlySpan<float> stdVals)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (mean.Length != stdVals.Length)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "mean and stdVals length mismatch");
            }

            IntPtr raw = IntPtr.Zero;
            fixed (float* pMean = mean)
            fixed (float* pStd = stdVals)
            {
                uint st = NativeMethodsVision.synop_vision_normalize_image_nchw(
                    x.RawHandle, pMean, pStd, (nuint)mean.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<MixupCutmixResult> MixupCutmixBatch(
            Tensor images,
            ReadOnlySpan<uint> labels,
            uint numClasses,
            bool useCutmix = false,
            ulong seed = 42UL)
        {
            if (images == null) return SynopResult<MixupCutmixResult>.Err(SynopStatus.ErrNullPointer, "images is null");
            IntPtr outImg = IntPtr.Zero;
            IntPtr outLbl = IntPtr.Zero;
            float lam = 1.0f;
            fixed (uint* pLabels = labels)
            {
                uint st = NativeMethodsVision.synop_vision_mixup_cutmix_batch(
                    images.RawHandle,
                    pLabels,
                    (nuint)labels.Length,
                    numClasses,
                    useCutmix,
                    seed,
                    &outImg,
                    &outLbl,
                    &lam);
                return st == 0u
                    ? SynopResult<MixupCutmixResult>.Ok(new MixupCutmixResult(new Tensor(outImg), new Tensor(outLbl), lam))
                    : SynopResult<MixupCutmixResult>.FromLastError(st);
            }
        }

        // ---- Full 43-Symbol Layer Catalog ----

        public static unsafe SynopResult<VisionLayerCatalog> LayerCatalog()
        {
            SynopVisionLayerCatalogNative raw = default;
            uint st = NativeMethodsVision.synop_vision_layer_catalog(&raw);
            return st == 0u
                ? SynopResult<VisionLayerCatalog>.Ok(new VisionLayerCatalog(raw))
                : SynopResult<VisionLayerCatalog>.FromLastError(st);
        }
    }
}
