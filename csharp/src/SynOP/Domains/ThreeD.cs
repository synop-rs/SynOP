using System;
using System.Runtime.InteropServices;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.ThreeD
{
    // ============================================================================
    // Blittable Value Structs & POD Mirrors (Zero-GC for Unity 3DGS / NeRF Frames)
    // ============================================================================

    /// <summary>Exact 12-byte blittable RGB color triple for rasterizer &amp; NeRF backgrounds.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct Rgb3
    {
        public readonly float R;
        public readonly float G;
        public readonly float B;

        public static readonly Rgb3 Black = new Rgb3(0.0f, 0.0f, 0.0f);
        public static readonly Rgb3 White = new Rgb3(1.0f, 1.0f, 1.0f);

        public Rgb3(float r, float g, float b)
        {
            R = r;
            G = g;
            B = b;
        }
    }

    /// <summary>Exact 72-byte zero-GC blittable camera intrinsics &amp; extrinsics mirroring `SynopCameraIntrinsics`.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct CameraIntrinsics
    {
        public uint Width;
        public uint Height;
        public float Fx;
        public float Fy;
        public float Cx;
        public float Cy;
        public float R00;
        public float R01;
        public float R02;
        public float R10;
        public float R11;
        public float R12;
        public float R20;
        public float R21;
        public float R22;
        public float Tx;
        public float Ty;
        public float Tz;

        public void CopyViewRTo(Span<float> destination)
        {
            if (destination.Length < 9) throw new ArgumentException("destination must have length >= 9", nameof(destination));
            destination[0] = R00;
            destination[1] = R01;
            destination[2] = R02;
            destination[3] = R10;
            destination[4] = R11;
            destination[5] = R12;
            destination[6] = R20;
            destination[7] = R21;
            destination[8] = R22;
        }

        public void SetViewR(ReadOnlySpan<float> r)
        {
            if (r.Length != 9) throw new ArgumentException("r must have length 9", nameof(r));
            R00 = r[0]; R01 = r[1]; R02 = r[2];
            R10 = r[3]; R11 = r[4]; R12 = r[5];
            R20 = r[6]; R21 = r[7]; R22 = r[8];
        }

        public void CopyViewTTo(Span<float> destination)
        {
            if (destination.Length < 3) throw new ArgumentException("destination must have length >= 3", nameof(destination));
            destination[0] = Tx;
            destination[1] = Ty;
            destination[2] = Tz;
        }

        public void SetViewT(ReadOnlySpan<float> t)
        {
            if (t.Length != 3) throw new ArgumentException("t must have length 3", nameof(t));
            Tx = t[0];
            Ty = t[1];
            Tz = t[2];
        }

        internal unsafe SynopCameraIntrinsicsNative ToNative()
        {
            SynopCameraIntrinsicsNative raw = default;
            raw.Width = Width;
            raw.Height = Height;
            raw.Fx = Fx;
            raw.Fy = Fy;
            raw.Cx = Cx;
            raw.Cy = Cy;
            raw.ViewR[0] = R00; raw.ViewR[1] = R01; raw.ViewR[2] = R02;
            raw.ViewR[3] = R10; raw.ViewR[4] = R11; raw.ViewR[5] = R12;
            raw.ViewR[6] = R20; raw.ViewR[7] = R21; raw.ViewR[8] = R22;
            raw.ViewT[0] = Tx;
            raw.ViewT[1] = Ty;
            raw.ViewT[2] = Tz;
            return raw;
        }

        internal static unsafe CameraIntrinsics FromNative(SynopCameraIntrinsicsNative* raw)
        {
            CameraIntrinsics cam = default;
            cam.Width = raw->Width;
            cam.Height = raw->Height;
            cam.Fx = raw->Fx;
            cam.Fy = raw->Fy;
            cam.Cx = raw->Cx;
            cam.Cy = raw->Cy;
            cam.R00 = raw->ViewR[0]; cam.R01 = raw->ViewR[1]; cam.R02 = raw->ViewR[2];
            cam.R10 = raw->ViewR[3]; cam.R11 = raw->ViewR[4]; cam.R12 = raw->ViewR[5];
            cam.R20 = raw->ViewR[6]; cam.R21 = raw->ViewR[7]; cam.R22 = raw->ViewR[8];
            cam.Tx = raw->ViewT[0];
            cam.Ty = raw->ViewT[1];
            cam.Tz = raw->ViewT[2];
            return cam;
        }
    }

    /// <summary>Exact 20-byte blittable Instant-NGP HashGrid config mirroring `SynopHashGridConfig`.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct HashGridConfig
    {
        public uint NumLevels;
        public uint TableSize;
        public uint FeatDim;
        public uint BaseResolution;
        public float PerLevelScale;

        public static HashGridConfig Default => Create();

        public static HashGridConfig Create(
            uint numLevels = 8u,
            uint tableSize = 4096u,
            uint featDim = 2u,
            uint baseResolution = 8u,
            float perLevelScale = 1.5f)
        {
            HashGridConfig cfg = default;
            cfg.NumLevels = numLevels;
            cfg.TableSize = tableSize;
            cfg.FeatDim = featDim;
            cfg.BaseResolution = baseResolution;
            cfg.PerLevelScale = perLevelScale;
            return cfg;
        }

        internal SynopHashGridConfigNative ToNative()
        {
            SynopHashGridConfigNative raw = default;
            raw.NumLevels = NumLevels;
            raw.TableSize = TableSize;
            raw.FeatDim = FeatDim;
            raw.BaseResolution = BaseResolution;
            raw.PerLevelScale = PerLevelScale;
            return raw;
        }

        internal static HashGridConfig FromNative(SynopHashGridConfigNative raw)
        {
            HashGridConfig cfg = default;
            cfg.NumLevels = raw.NumLevels;
            cfg.TableSize = raw.TableSize;
            cfg.FeatDim = raw.FeatDim;
            cfg.BaseResolution = raw.BaseResolution;
            cfg.PerLevelScale = raw.PerLevelScale;
            return cfg;
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopThreeDCatalog` (44B C99 POD).</summary>
    public readonly struct ThreeDCatalog
    {
        public readonly uint PubUseSymbolCount;
        public readonly uint OpFnCount;
        public readonly uint StructCount;
        public readonly uint CameraIntrinsicsBytes;
        public readonly uint HashGridConfigBytes;
        public readonly uint ProjectedSplatSetBytes;
        public readonly uint Gs3dSceneBytes;
        public readonly uint NerfModelBytes;
        public readonly uint Pointnet2Bytes;
        public readonly uint DefaultHashGridLevels;
        public readonly uint DefaultHashGridOutDim;

        internal ThreeDCatalog(SynopThreeDCatalogNative raw)
        {
            PubUseSymbolCount = raw.PubUseSymbolCount;
            OpFnCount = raw.OpFnCount;
            StructCount = raw.StructCount;
            CameraIntrinsicsBytes = raw.CameraIntrinsicsBytes;
            HashGridConfigBytes = raw.HashGridConfigBytes;
            ProjectedSplatSetBytes = raw.ProjectedSplatSetBytes;
            Gs3dSceneBytes = raw.Gs3dSceneBytes;
            NerfModelBytes = raw.NerfModelBytes;
            Pointnet2Bytes = raw.Pointnet2Bytes;
            DefaultHashGridLevels = raw.DefaultHashGridLevels;
            DefaultHashGridOutDim = raw.DefaultHashGridOutDim;
        }
    }

    // ============================================================================
    // Structured Multi-Output Results
    // ============================================================================

    public readonly struct GaussianSplatRasterFwdResult : IDisposable
    {
        public readonly Tensor Image;
        public readonly Tensor Transmittance;

        public GaussianSplatRasterFwdResult(Tensor image, Tensor transmittance)
        {
            Image = image;
            Transmittance = transmittance;
        }

        public void Dispose()
        {
            Image?.Dispose();
            Transmittance?.Dispose();
        }
    }

    public readonly struct GaussianSplatRasterBwdTensorResult : IDisposable
    {
        public readonly Tensor DMeans2d;
        public readonly Tensor DConics;
        public readonly Tensor DColors;
        public readonly Tensor DOpacities;

        public GaussianSplatRasterBwdTensorResult(
            Tensor dMeans2d,
            Tensor dConics,
            Tensor dColors,
            Tensor dOpacities)
        {
            DMeans2d = dMeans2d;
            DConics = dConics;
            DColors = dColors;
            DOpacities = dOpacities;
        }

        public void Dispose()
        {
            DMeans2d?.Dispose();
            DConics?.Dispose();
            DColors?.Dispose();
            DOpacities?.Dispose();
        }
    }

    public readonly struct GaussianSplatRasterBwdFlatResult
    {
        public readonly float[] DMeans2d;
        public readonly float[] DConics;
        public readonly float[] DColors;
        public readonly float[] DOpacities;

        public GaussianSplatRasterBwdFlatResult(
            float[] dMeans2d,
            float[] dConics,
            float[] dColors,
            float[] dOpacities)
        {
            DMeans2d = dMeans2d;
            DConics = dConics;
            DColors = dColors;
            DOpacities = dOpacities;
        }
    }

    public readonly struct GaussianSplatRenderResult : IDisposable
    {
        public readonly Tensor Image;
        public readonly Tensor Transmittance;
        public readonly ProjectedSplatSet Projected;

        public GaussianSplatRenderResult(
            Tensor image,
            Tensor transmittance,
            ProjectedSplatSet projected)
        {
            Image = image;
            Transmittance = transmittance;
            Projected = projected;
        }

        public void Dispose()
        {
            Image?.Dispose();
            Transmittance?.Dispose();
            Projected?.Dispose();
        }
    }

    public readonly struct DensifyPruneCounts
    {
        public readonly nuint Added;
        public readonly nuint Pruned;

        public DensifyPruneCounts(nuint added, nuint pruned)
        {
            Added = added;
            Pruned = pruned;
        }
    }

    public readonly struct NerfVolumeRenderFwdTensorResult : IDisposable
    {
        public readonly Tensor Rgb;
        public readonly Tensor Depth;
        public readonly Tensor Acc;
        public readonly Tensor Weights;

        public NerfVolumeRenderFwdTensorResult(Tensor rgb, Tensor depth, Tensor acc, Tensor weights)
        {
            Rgb = rgb;
            Depth = depth;
            Acc = acc;
            Weights = weights;
        }

        public void Dispose()
        {
            Rgb?.Dispose();
            Depth?.Dispose();
            Acc?.Dispose();
            Weights?.Dispose();
        }
    }

    public readonly struct NerfVolumeRenderFwdFlatResult
    {
        public readonly float[] Rgb;
        public readonly float[] Depth;
        public readonly float[] Acc;
        public readonly float[] Weights;

        public NerfVolumeRenderFwdFlatResult(float[] rgb, float[] depth, float[] acc, float[] weights)
        {
            Rgb = rgb;
            Depth = depth;
            Acc = acc;
            Weights = weights;
        }
    }

    public readonly struct NerfVolumeRenderBwdFlatResult
    {
        public readonly float[] DSigmas;
        public readonly float[] DRgbs;

        public NerfVolumeRenderBwdFlatResult(float[] dSigmas, float[] dRgbs)
        {
            DSigmas = dSigmas;
            DRgbs = dRgbs;
        }
    }

    public readonly struct NerfVolumeRenderBwdTensorResult : IDisposable
    {
        public readonly Tensor DSigmas;
        public readonly Tensor DRgbs;

        public NerfVolumeRenderBwdTensorResult(Tensor dSigmas, Tensor dRgbs)
        {
            DSigmas = dSigmas;
            DRgbs = dRgbs;
        }

        public void Dispose()
        {
            DSigmas?.Dispose();
            DRgbs?.Dispose();
        }
    }

    public readonly struct NerfQueryPointsResult
    {
        public readonly float[] Sigmas;
        public readonly float[] Rgbs;

        public NerfQueryPointsResult(float[] sigmas, float[] rgbs)
        {
            Sigmas = sigmas;
            Rgbs = rgbs;
        }
    }

    public readonly struct NerfRenderRaysResult : IDisposable
    {
        public readonly Tensor Rgb;
        public readonly Tensor Depth;
        public readonly Tensor Acc;

        public NerfRenderRaysResult(Tensor rgb, Tensor depth, Tensor acc)
        {
            Rgb = rgb;
            Depth = depth;
            Acc = acc;
        }

        public void Dispose()
        {
            Rgb?.Dispose();
            Depth?.Dispose();
            Acc?.Dispose();
        }
    }

    public readonly struct PointNet2Result : IDisposable
    {
        public readonly Tensor CentroidCoords;
        public readonly Tensor PooledFeatures;
        public readonly uint[] CentroidIndices;

        public PointNet2Result(Tensor centroidCoords, Tensor pooledFeatures, uint[] centroidIndices)
        {
            CentroidCoords = centroidCoords;
            PooledFeatures = pooledFeatures;
            CentroidIndices = centroidIndices;
        }

        public void Dispose()
        {
            CentroidCoords?.Dispose();
            PooledFeatures?.Dispose();
        }
    }

    // ============================================================================
    // 1. Opaque 3D Handles (4 × IDisposable Opaque Handles #1..#4)
    // ============================================================================

    public sealed class ProjectedSplatSet : IDisposable
    {
        private IntPtr _handle;

        internal ProjectedSplatSet(IntPtr rawHandle)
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

        ~ProjectedSplatSet()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsThreeD.synop_3d_projected_splats_free(h);
            }
        }

        public unsafe SynopResult<nuint> Count()
        {
            nuint n = 0;
            uint st = NativeMethodsThreeD.synop_3d_projected_splats_count(_handle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<int> CopyIndicesTo(Span<uint> destination)
        {
            nuint written = 0;
            fixed (uint* pOut = destination)
            {
                uint st = NativeMethodsThreeD.synop_3d_projected_splats_copy_indices(
                    _handle, pOut, (nuint)destination.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public SynopResult<uint[]> Indices()
        {
            SynopResult<nuint> c = Count();
            if (c.IsErr) return SynopResult<uint[]>.Err(c.Error);
            int n = checked((int)c.Value);
            uint[] buf = n > 0 ? new uint[n] : Array.Empty<uint>();
            SynopResult<int> res = CopyIndicesTo(buf);
            if (res.IsErr) return SynopResult<uint[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<uint[]>.Ok(buf);
        }

        public unsafe SynopResult<int> CopyMeans2dTo(Span<float> destination)
        {
            nuint written = 0;
            fixed (float* pOut = destination)
            {
                uint st = NativeMethodsThreeD.synop_3d_projected_splats_copy_means2d(
                    _handle, pOut, (nuint)destination.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public SynopResult<float[]> Means2d()
        {
            SynopResult<nuint> c = Count();
            if (c.IsErr) return SynopResult<float[]>.Err(c.Error);
            int n = checked((int)c.Value * 2);
            float[] buf = n > 0 ? new float[n] : Array.Empty<float>();
            SynopResult<int> res = CopyMeans2dTo(buf);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }

        public unsafe SynopResult<int> CopyConicsTo(Span<float> destination)
        {
            nuint written = 0;
            fixed (float* pOut = destination)
            {
                uint st = NativeMethodsThreeD.synop_3d_projected_splats_copy_conics(
                    _handle, pOut, (nuint)destination.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public SynopResult<float[]> Conics()
        {
            SynopResult<nuint> c = Count();
            if (c.IsErr) return SynopResult<float[]>.Err(c.Error);
            int n = checked((int)c.Value * 3);
            float[] buf = n > 0 ? new float[n] : Array.Empty<float>();
            SynopResult<int> res = CopyConicsTo(buf);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }

        public unsafe SynopResult<int> CopyColorsTo(Span<float> destination)
        {
            nuint written = 0;
            fixed (float* pOut = destination)
            {
                uint st = NativeMethodsThreeD.synop_3d_projected_splats_copy_colors(
                    _handle, pOut, (nuint)destination.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public SynopResult<float[]> Colors()
        {
            SynopResult<nuint> c = Count();
            if (c.IsErr) return SynopResult<float[]>.Err(c.Error);
            int n = checked((int)c.Value * 3);
            float[] buf = n > 0 ? new float[n] : Array.Empty<float>();
            SynopResult<int> res = CopyColorsTo(buf);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }

        public unsafe SynopResult<int> CopyOpacitiesTo(Span<float> destination)
        {
            nuint written = 0;
            fixed (float* pOut = destination)
            {
                uint st = NativeMethodsThreeD.synop_3d_projected_splats_copy_opacities(
                    _handle, pOut, (nuint)destination.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public SynopResult<float[]> Opacities()
        {
            SynopResult<nuint> c = Count();
            if (c.IsErr) return SynopResult<float[]>.Err(c.Error);
            int n = checked((int)c.Value);
            float[] buf = n > 0 ? new float[n] : Array.Empty<float>();
            SynopResult<int> res = CopyOpacitiesTo(buf);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }

        public unsafe SynopResult<int> CopyDepthsTo(Span<float> destination)
        {
            nuint written = 0;
            fixed (float* pOut = destination)
            {
                uint st = NativeMethodsThreeD.synop_3d_projected_splats_copy_depths(
                    _handle, pOut, (nuint)destination.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public SynopResult<float[]> Depths()
        {
            SynopResult<nuint> c = Count();
            if (c.IsErr) return SynopResult<float[]>.Err(c.Error);
            int n = checked((int)c.Value);
            float[] buf = n > 0 ? new float[n] : Array.Empty<float>();
            SynopResult<int> res = CopyDepthsTo(buf);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }
    }

    public sealed class GaussianSplat3dScene : IDisposable
    {
        private IntPtr _handle;

        internal GaussianSplat3dScene(IntPtr rawHandle)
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

        ~GaussianSplat3dScene()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsThreeD.synop_3d_gs3d_scene_free(h);
            }
        }

        public static unsafe SynopResult<GaussianSplat3dScene> Create(uint numGaussians, ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsThreeD.synop_3d_gs3d_scene_new(numGaussians, seed, &raw);
            return st == 0u
                ? SynopResult<GaussianSplat3dScene>.Ok(new GaussianSplat3dScene(raw))
                : SynopResult<GaussianSplat3dScene>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> NumGaussians()
        {
            nuint n = 0;
            uint st = NativeMethodsThreeD.synop_3d_gs3d_scene_num_gaussians(_handle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<GaussianSplatRenderResult> RenderCamera(
            in CameraIntrinsics cam,
            Rgb3 bgRgb = default)
        {
            SynopCameraIntrinsicsNative nativeCam = cam.ToNative();
            float* bg = stackalloc float[3];
            bg[0] = bgRgb.R;
            bg[1] = bgRgb.G;
            bg[2] = bgRgb.B;

            IntPtr img = IntPtr.Zero;
            IntPtr tr = IntPtr.Zero;
            IntPtr proj = IntPtr.Zero;
            uint st = NativeMethodsThreeD.synop_3d_gs3d_scene_render_camera(
                _handle, &nativeCam, bg, &img, &tr, &proj);
            return st == 0u
                ? SynopResult<GaussianSplatRenderResult>.Ok(
                    new GaussianSplatRenderResult(new Tensor(img), new Tensor(tr), new ProjectedSplatSet(proj)))
                : SynopResult<GaussianSplatRenderResult>.FromLastError(st);
        }

        public unsafe SynopResult<DensifyPruneCounts> DensifyAndPrune(
            ReadOnlySpan<float> gradNorms,
            float gradThreshold = 0.05f,
            float minOpacity = 0.01f)
        {
            nuint added = 0;
            nuint pruned = 0;
            fixed (float* pGrads = gradNorms)
            {
                uint st = NativeMethodsThreeD.synop_3d_gs3d_scene_densify_and_prune(
                    _handle, pGrads, (nuint)gradNorms.Length, gradThreshold, minOpacity, &added, &pruned);
                return st == 0u
                    ? SynopResult<DensifyPruneCounts>.Ok(new DensifyPruneCounts(added, pruned))
                    : SynopResult<DensifyPruneCounts>.FromLastError(st);
            }
        }
    }

    public sealed class InstantNgpNerfModel : IDisposable
    {
        private IntPtr _handle;

        internal InstantNgpNerfModel(IntPtr rawHandle)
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

        ~InstantNgpNerfModel()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsThreeD.synop_3d_nerf_model_free(h);
            }
        }

        public static unsafe SynopResult<InstantNgpNerfModel> Create(
            HashGridConfig? cfg = null,
            uint hiddenDim = 32u,
            ulong seed = 42UL)
        {
            SynopHashGridConfigNative nativeCfg = (cfg ?? HashGridConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsThreeD.synop_3d_nerf_model_new(&nativeCfg, hiddenDim, seed, &raw);
            return st == 0u
                ? SynopResult<InstantNgpNerfModel>.Ok(new InstantNgpNerfModel(raw))
                : SynopResult<InstantNgpNerfModel>.FromLastError(st);
        }

        /// <summary>Zero-GC NeRF point query writing sigmas and RGBs into caller-supplied spans.</summary>
        public unsafe SynopResult<int> QueryPointsInto(
            Tensor coords,
            Span<float> outSigmas,
            Span<float> outRgbs)
        {
            if (coords == null) return SynopResult<int>.Err(SynopStatus.ErrNullPointer, "coords is null");
            nuint written = 0;
            fixed (float* pSig = outSigmas)
            fixed (float* pRgb = outRgbs)
            {
                uint st = NativeMethodsThreeD.synop_3d_nerf_model_query_points(
                    _handle,
                    coords.RawHandle,
                    pSig,
                    (nuint)outSigmas.Length,
                    pRgb,
                    (nuint)outRgbs.Length,
                    &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public SynopResult<NerfQueryPointsResult> QueryPoints(Tensor coords)
        {
            if (coords == null) return SynopResult<NerfQueryPointsResult>.Err(SynopStatus.ErrNullPointer, "coords is null");
            SynopResult<long[]> shapeRes = coords.Shape();
            if (shapeRes.IsErr) return SynopResult<NerfQueryPointsResult>.Err(shapeRes.Error);

            long[] shape = shapeRes.Value;
            int nPts = shape.Length > 0 && shape[0] > 0 ? checked((int)shape[0]) : 0;
            float[] sigmas = nPts > 0 ? new float[nPts] : Array.Empty<float>();
            float[] rgbs = nPts > 0 ? new float[checked(nPts * 3)] : Array.Empty<float>();

            SynopResult<int> res = QueryPointsInto(coords, sigmas, rgbs);
            if (res.IsErr) return SynopResult<NerfQueryPointsResult>.Err(res.Error);

            int written = res.Value;
            if (written != sigmas.Length) Array.Resize(ref sigmas, written);
            if (checked(written * 3) != rgbs.Length) Array.Resize(ref rgbs, checked(written * 3));
            return SynopResult<NerfQueryPointsResult>.Ok(new NerfQueryPointsResult(sigmas, rgbs));
        }

        public unsafe SynopResult<NerfRenderRaysResult> RenderRays(
            Tensor coords,
            ReadOnlySpan<float> deltas,
            ReadOnlySpan<float> zVals,
            uint nRays,
            uint nSamples,
            Rgb3 bgRgb = default)
        {
            if (coords == null) return SynopResult<NerfRenderRaysResult>.Err(SynopStatus.ErrNullPointer, "coords is null");
            ulong total = (ulong)nRays * (ulong)nSamples;
            if ((ulong)deltas.Length != total || (ulong)zVals.Length != total)
            {
                return SynopResult<NerfRenderRaysResult>.Err(
                    SynopStatus.ErrInvalidArg, "RenderRays deltas/zVals length mismatch");
            }

            float* bg = stackalloc float[3];
            bg[0] = bgRgb.R;
            bg[1] = bgRgb.G;
            bg[2] = bgRgb.B;

            IntPtr rgb = IntPtr.Zero;
            IntPtr depth = IntPtr.Zero;
            IntPtr acc = IntPtr.Zero;
            fixed (float* pDeltas = deltas)
            fixed (float* pZ = zVals)
            {
                uint st = NativeMethodsThreeD.synop_3d_nerf_model_render_rays(
                    _handle, coords.RawHandle, pDeltas, pZ, nRays, nSamples, bg, &rgb, &depth, &acc);
                return st == 0u
                    ? SynopResult<NerfRenderRaysResult>.Ok(
                        new NerfRenderRaysResult(new Tensor(rgb), new Tensor(depth), new Tensor(acc)))
                    : SynopResult<NerfRenderRaysResult>.FromLastError(st);
            }
        }
    }

    public sealed class PointNet2SetAbstraction : IDisposable
    {
        private IntPtr _handle;

        internal PointNet2SetAbstraction(IntPtr rawHandle)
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

        ~PointNet2SetAbstraction()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsThreeD.synop_3d_pointnet2_free(h);
            }
        }

        public static unsafe SynopResult<PointNet2SetAbstraction> Create(
            uint numCentroids,
            float radius,
            uint maxSamples,
            uint coordDim,
            uint inFeatDim,
            uint hiddenDim,
            uint outDim,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsThreeD.synop_3d_pointnet2_new(
                numCentroids, radius, maxSamples, coordDim, inFeatDim, hiddenDim, outDim, seed, &raw);
            return st == 0u
                ? SynopResult<PointNet2SetAbstraction>.Ok(new PointNet2SetAbstraction(raw))
                : SynopResult<PointNet2SetAbstraction>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> NumCentroids()
        {
            nuint n = 0;
            uint st = NativeMethodsThreeD.synop_3d_pointnet2_num_centroids(_handle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<PointNet2Result> Forward(Tensor coords, Tensor? featuresOpt = null)
        {
            if (coords == null) return SynopResult<PointNet2Result>.Err(SynopStatus.ErrNullPointer, "coords is null");
            SynopResult<nuint> ncRes = NumCentroids();
            if (ncRes.IsErr) return SynopResult<PointNet2Result>.Err(ncRes.Error);

            int nc = checked((int)ncRes.Value);
            uint[] indices = nc > 0 ? new uint[nc] : Array.Empty<uint>();
            IntPtr cc = IntPtr.Zero;
            IntPtr pf = IntPtr.Zero;
            nuint written = 0;
            fixed (uint* pIdx = indices)
            {
                uint st = NativeMethodsThreeD.synop_3d_pointnet2_forward(
                    _handle,
                    coords.RawHandle,
                    featuresOpt != null ? featuresOpt.RawHandle : IntPtr.Zero,
                    &cc,
                    &pf,
                    pIdx,
                    (nuint)indices.Length,
                    &written);
                if (st != 0u) return SynopResult<PointNet2Result>.FromLastError(st);
            }

            int n = checked((int)written);
            if (n != indices.Length) Array.Resize(ref indices, n);
            return SynopResult<PointNet2Result>.Ok(new PointNet2Result(new Tensor(cc), new Tensor(pf), indices));
        }
    }

    // ============================================================================
    // 2. Static 3D / 3DGS / NeRF / HashGrid Ops & Catalog (`SynopThreeD`)
    // ============================================================================

    public static class SynopThreeD
    {
        // ---- CameraIntrinsics & HashGridConfig POD Helpers ----

        public static unsafe SynopResult<CameraIntrinsics> CameraIntrinsicsIdentity(
            uint width,
            uint height,
            float focal)
        {
            SynopCameraIntrinsicsNative raw = default;
            uint st = NativeMethodsThreeD.synop_3d_camera_intrinsics_identity(width, height, focal, &raw);
            return st == 0u
                ? SynopResult<CameraIntrinsics>.Ok(CameraIntrinsics.FromNative(&raw))
                : SynopResult<CameraIntrinsics>.FromLastError(st);
        }

        public static unsafe SynopResult<HashGridConfig> HashGridConfigDefault()
        {
            SynopHashGridConfigNative raw = default;
            uint st = NativeMethodsThreeD.synop_3d_hash_grid_config_default(&raw);
            return st == 0u
                ? SynopResult<HashGridConfig>.Ok(HashGridConfig.FromNative(raw))
                : SynopResult<HashGridConfig>.FromLastError(st);
        }

        public static unsafe SynopResult<uint> HashGridConfigOutDim(in HashGridConfig cfg)
        {
            SynopHashGridConfigNative nativeCfg = cfg.ToNative();
            uint d = 0;
            uint st = NativeMethodsThreeD.synop_3d_hash_grid_config_out_dim(&nativeCfg, &d);
            return st == 0u ? SynopResult<uint>.Ok(d) : SynopResult<uint>.FromLastError(st);
        }

        public static unsafe SynopResult<uint[]> HashGridConfigLevelResolutions(in HashGridConfig cfg)
        {
            SynopHashGridConfigNative nativeCfg = cfg.ToNative();
            int nLevels = checked((int)cfg.NumLevels);
            uint[] outRes = nLevels > 0 ? new uint[nLevels] : Array.Empty<uint>();
            nuint written = 0;
            fixed (uint* pOut = outRes)
            {
                uint st = NativeMethodsThreeD.synop_3d_hash_grid_config_level_resolutions(
                    &nativeCfg, pOut, (nuint)outRes.Length, &written);
                if (st != 0u) return SynopResult<uint[]>.FromLastError(st);
            }
            int n = checked((int)written);
            if (n != outRes.Length) Array.Resize(ref outRes, n);
            return SynopResult<uint[]>.Ok(outRes);
        }

        // ---- 3D Gaussian Splatting Ops ----

        public static unsafe SynopResult<ProjectedSplatSet> Gaussian3dProjectSplats(
            ReadOnlySpan<float> means3d,
            ReadOnlySpan<float> logScales,
            ReadOnlySpan<float> quatsWxyz,
            ReadOnlySpan<float> shDc,
            ReadOnlySpan<float> opacityLogits,
            in CameraIntrinsics cam)
        {
            int n = opacityLogits.Length;
            if (means3d.Length != n * 3 || logScales.Length != n * 3 ||
                quatsWxyz.Length != n * 4 || shDc.Length != n * 3)
            {
                return SynopResult<ProjectedSplatSet>.Err(
                    SynopStatus.ErrInvalidArg, "Gaussian3dProjectSplats length mismatch");
            }

            SynopCameraIntrinsicsNative nativeCam = cam.ToNative();
            IntPtr raw = IntPtr.Zero;
            fixed (float* pMeans = means3d)
            fixed (float* pScales = logScales)
            fixed (float* pQuats = quatsWxyz)
            fixed (float* pSh = shDc)
            fixed (float* pOp = opacityLogits)
            {
                uint st = NativeMethodsThreeD.synop_3d_gaussian_project_splats(
                    pMeans, pScales, pQuats, pSh, pOp, (nuint)n, &nativeCam, &raw);
                return st == 0u
                    ? SynopResult<ProjectedSplatSet>.Ok(new ProjectedSplatSet(raw))
                    : SynopResult<ProjectedSplatSet>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<GaussianSplatRasterFwdResult> GaussianSplatRasterizeFwd(
            Tensor means2d,
            Tensor conics,
            Tensor colors,
            Tensor opacities,
            uint height,
            uint width,
            Rgb3 bgRgb = default)
        {
            if (means2d == null) return SynopResult<GaussianSplatRasterFwdResult>.Err(SynopStatus.ErrNullPointer, "means2d is null");
            if (conics == null) return SynopResult<GaussianSplatRasterFwdResult>.Err(SynopStatus.ErrNullPointer, "conics is null");
            if (colors == null) return SynopResult<GaussianSplatRasterFwdResult>.Err(SynopStatus.ErrNullPointer, "colors is null");
            if (opacities == null) return SynopResult<GaussianSplatRasterFwdResult>.Err(SynopStatus.ErrNullPointer, "opacities is null");

            float* bg = stackalloc float[3];
            bg[0] = bgRgb.R;
            bg[1] = bgRgb.G;
            bg[2] = bgRgb.B;

            IntPtr img = IntPtr.Zero;
            IntPtr tr = IntPtr.Zero;
            uint st = NativeMethodsThreeD.synop_3d_gaussian_splat_rasterize_fwd(
                means2d.RawHandle, conics.RawHandle, colors.RawHandle, opacities.RawHandle, height, width, bg, &img, &tr);
            return st == 0u
                ? SynopResult<GaussianSplatRasterFwdResult>.Ok(
                    new GaussianSplatRasterFwdResult(new Tensor(img), new Tensor(tr)))
                : SynopResult<GaussianSplatRasterFwdResult>.FromLastError(st);
        }

        public static unsafe SynopResult<GaussianSplatRasterBwdTensorResult> GaussianSplatRasterizeBwd(
            Tensor dImg,
            Tensor means2d,
            Tensor conics,
            Tensor colors,
            Tensor opacities,
            uint height,
            uint width,
            Rgb3 bgRgb = default)
        {
            if (dImg == null) return SynopResult<GaussianSplatRasterBwdTensorResult>.Err(SynopStatus.ErrNullPointer, "dImg is null");
            if (means2d == null) return SynopResult<GaussianSplatRasterBwdTensorResult>.Err(SynopStatus.ErrNullPointer, "means2d is null");
            if (conics == null) return SynopResult<GaussianSplatRasterBwdTensorResult>.Err(SynopStatus.ErrNullPointer, "conics is null");
            if (colors == null) return SynopResult<GaussianSplatRasterBwdTensorResult>.Err(SynopStatus.ErrNullPointer, "colors is null");
            if (opacities == null) return SynopResult<GaussianSplatRasterBwdTensorResult>.Err(SynopStatus.ErrNullPointer, "opacities is null");

            float* bg = stackalloc float[3];
            bg[0] = bgRgb.R;
            bg[1] = bgRgb.G;
            bg[2] = bgRgb.B;

            IntPtr dm = IntPtr.Zero;
            IntPtr dc = IntPtr.Zero;
            IntPtr dcol = IntPtr.Zero;
            IntPtr dop = IntPtr.Zero;
            uint st = NativeMethodsThreeD.synop_3d_gaussian_splat_rasterize_bwd_tensor(
                dImg.RawHandle,
                means2d.RawHandle,
                conics.RawHandle,
                colors.RawHandle,
                opacities.RawHandle,
                height,
                width,
                bg,
                &dm,
                &dc,
                &dcol,
                &dop);
            return st == 0u
                ? SynopResult<GaussianSplatRasterBwdTensorResult>.Ok(
                    new GaussianSplatRasterBwdTensorResult(new Tensor(dm), new Tensor(dc), new Tensor(dcol), new Tensor(dop)))
                : SynopResult<GaussianSplatRasterBwdTensorResult>.FromLastError(st);
        }

        /// <summary>Zero-GC flat 3DGS backward rasterization writing gradients into caller-supplied spans.</summary>
        public static unsafe SynopUnitResult GaussianSplatRasterizeBwdFlatInto(
            ReadOnlySpan<float> dImg,
            ReadOnlySpan<float> means2d,
            ReadOnlySpan<float> conics,
            ReadOnlySpan<float> colors,
            ReadOnlySpan<float> opacities,
            uint height,
            uint width,
            Span<float> outDMeans2d,
            Span<float> outDConics,
            Span<float> outDColors,
            Span<float> outDOpacities,
            Rgb3 bgRgb = default)
        {
            int n = opacities.Length;
            ulong pixels3 = (ulong)height * (ulong)width * 3UL;
            if ((ulong)dImg.Length != pixels3 || means2d.Length != n * 2 || conics.Length != n * 3 ||
                colors.Length != n * 3 || outDMeans2d.Length < n * 2 || outDConics.Length < n * 3 ||
                outDColors.Length < n * 3 || outDOpacities.Length < n)
            {
                return SynopUnitResult.Err(
                    new SynopError(SynopStatus.ErrInvalidArg, "GaussianSplatRasterizeBwdFlatInto length mismatch"));
            }

            float* bg = stackalloc float[3];
            bg[0] = bgRgb.R;
            bg[1] = bgRgb.G;
            bg[2] = bgRgb.B;

            fixed (float* pDImg = dImg)
            fixed (float* pMeans = means2d)
            fixed (float* pConics = conics)
            fixed (float* pColors = colors)
            fixed (float* pOp = opacities)
            fixed (float* pOutM = outDMeans2d)
            fixed (float* pOutC = outDConics)
            fixed (float* pOutCol = outDColors)
            fixed (float* pOutOp = outDOpacities)
            {
                uint st = NativeMethodsThreeD.synop_3d_gaussian_splat_rasterize_bwd_flat(
                    pDImg, pMeans, pConics, pColors, pOp, (nuint)n, height, width, bg, pOutM, pOutC, pOutCol, pOutOp);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<GaussianSplatRasterBwdFlatResult> GaussianSplatRasterizeBwdFlat(
            ReadOnlySpan<float> dImg,
            ReadOnlySpan<float> means2d,
            ReadOnlySpan<float> conics,
            ReadOnlySpan<float> colors,
            ReadOnlySpan<float> opacities,
            uint height,
            uint width,
            Rgb3 bgRgb = default)
        {
            int n = opacities.Length;
            float[] dm = n > 0 ? new float[checked(n * 2)] : Array.Empty<float>();
            float[] dc = n > 0 ? new float[checked(n * 3)] : Array.Empty<float>();
            float[] dcol = n > 0 ? new float[checked(n * 3)] : Array.Empty<float>();
            float[] dop = n > 0 ? new float[n] : Array.Empty<float>();
            SynopUnitResult res = GaussianSplatRasterizeBwdFlatInto(
                dImg, means2d, conics, colors, opacities, height, width, dm, dc, dcol, dop, bgRgb);
            return res.IsOk
                ? SynopResult<GaussianSplatRasterBwdFlatResult>.Ok(
                    new GaussianSplatRasterBwdFlatResult(dm, dc, dcol, dop))
                : SynopResult<GaussianSplatRasterBwdFlatResult>.Err(res.Error);
        }

        // ---- Instant-NGP HashGrid & NeRF Volume Rendering Ops ----

        public static unsafe SynopResult<Tensor> HashGridEncodeFwd(
            Tensor coords,
            Tensor table,
            in HashGridConfig cfg)
        {
            if (coords == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "coords is null");
            if (table == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "table is null");
            SynopHashGridConfigNative nativeCfg = cfg.ToNative();
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsThreeD.synop_3d_hash_grid_encode_fwd(
                coords.RawHandle, table.RawHandle, &nativeCfg, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> HashGridEncodeBwd(
            Tensor coords,
            Tensor dOut,
            in HashGridConfig cfg)
        {
            if (coords == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "coords is null");
            if (dOut == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "dOut is null");
            SynopHashGridConfigNative nativeCfg = cfg.ToNative();
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsThreeD.synop_3d_hash_grid_encode_bwd(
                coords.RawHandle, dOut.RawHandle, &nativeCfg, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<NerfVolumeRenderFwdTensorResult> NerfVolumeRenderFwd(
            Tensor sigmas,
            Tensor rgbs,
            Tensor deltas,
            Tensor zVals,
            uint nRays,
            uint nSamples,
            Rgb3 bgRgb = default)
        {
            if (sigmas == null) return SynopResult<NerfVolumeRenderFwdTensorResult>.Err(SynopStatus.ErrNullPointer, "sigmas is null");
            if (rgbs == null) return SynopResult<NerfVolumeRenderFwdTensorResult>.Err(SynopStatus.ErrNullPointer, "rgbs is null");
            if (deltas == null) return SynopResult<NerfVolumeRenderFwdTensorResult>.Err(SynopStatus.ErrNullPointer, "deltas is null");
            if (zVals == null) return SynopResult<NerfVolumeRenderFwdTensorResult>.Err(SynopStatus.ErrNullPointer, "zVals is null");

            float* bg = stackalloc float[3];
            bg[0] = bgRgb.R;
            bg[1] = bgRgb.G;
            bg[2] = bgRgb.B;

            IntPtr rgb = IntPtr.Zero;
            IntPtr depth = IntPtr.Zero;
            IntPtr acc = IntPtr.Zero;
            IntPtr weights = IntPtr.Zero;
            uint st = NativeMethodsThreeD.synop_3d_nerf_volume_render_fwd_tensor(
                sigmas.RawHandle,
                rgbs.RawHandle,
                deltas.RawHandle,
                zVals.RawHandle,
                nRays,
                nSamples,
                bg,
                &rgb,
                &depth,
                &acc,
                &weights);
            return st == 0u
                ? SynopResult<NerfVolumeRenderFwdTensorResult>.Ok(
                    new NerfVolumeRenderFwdTensorResult(new Tensor(rgb), new Tensor(depth), new Tensor(acc), new Tensor(weights)))
                : SynopResult<NerfVolumeRenderFwdTensorResult>.FromLastError(st);
        }

        /// <summary>Zero-GC flat NeRF volume render forward pass into caller-supplied spans.</summary>
        public static unsafe SynopUnitResult NerfVolumeRenderFwdFlatInto(
            ReadOnlySpan<float> sigmas,
            ReadOnlySpan<float> rgbs,
            ReadOnlySpan<float> deltas,
            ReadOnlySpan<float> zVals,
            uint nRays,
            uint nSamples,
            Span<float> outRgb,
            Span<float> outDepth,
            Span<float> outAcc,
            Span<float> outWeights,
            Rgb3 bgRgb = default)
        {
            ulong nr = nRays;
            ulong total = nr * (ulong)nSamples;
            if ((ulong)sigmas.Length != total || (ulong)rgbs.Length != total * 3UL ||
                (ulong)deltas.Length != total || (ulong)zVals.Length != total ||
                (ulong)outRgb.Length < nr * 3UL || (ulong)outDepth.Length < nr ||
                (ulong)outAcc.Length < nr || (ulong)outWeights.Length < total)
            {
                return SynopUnitResult.Err(
                    new SynopError(SynopStatus.ErrInvalidArg, "NerfVolumeRenderFwdFlatInto length mismatch"));
            }

            float* bg = stackalloc float[3];
            bg[0] = bgRgb.R;
            bg[1] = bgRgb.G;
            bg[2] = bgRgb.B;

            fixed (float* pSig = sigmas)
            fixed (float* pRgb = rgbs)
            fixed (float* pDel = deltas)
            fixed (float* pZ = zVals)
            fixed (float* pOutRgb = outRgb)
            fixed (float* pOutDepth = outDepth)
            fixed (float* pOutAcc = outAcc)
            fixed (float* pOutW = outWeights)
            {
                uint st = NativeMethodsThreeD.synop_3d_nerf_volume_render_fwd_flat(
                    pSig, pRgb, pDel, pZ, nRays, nSamples, bg, pOutRgb, pOutDepth, pOutAcc, pOutW);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<NerfVolumeRenderFwdFlatResult> NerfVolumeRenderFwdFlat(
            ReadOnlySpan<float> sigmas,
            ReadOnlySpan<float> rgbs,
            ReadOnlySpan<float> deltas,
            ReadOnlySpan<float> zVals,
            uint nRays,
            uint nSamples,
            Rgb3 bgRgb = default)
        {
            int nr = checked((int)nRays);
            int total = checked(nr * (int)nSamples);
            float[] outRgb = nr > 0 ? new float[checked(nr * 3)] : Array.Empty<float>();
            float[] outDepth = nr > 0 ? new float[nr] : Array.Empty<float>();
            float[] outAcc = nr > 0 ? new float[nr] : Array.Empty<float>();
            float[] outW = total > 0 ? new float[total] : Array.Empty<float>();
            SynopUnitResult res = NerfVolumeRenderFwdFlatInto(
                sigmas, rgbs, deltas, zVals, nRays, nSamples, outRgb, outDepth, outAcc, outW, bgRgb);
            return res.IsOk
                ? SynopResult<NerfVolumeRenderFwdFlatResult>.Ok(
                    new NerfVolumeRenderFwdFlatResult(outRgb, outDepth, outAcc, outW))
                : SynopResult<NerfVolumeRenderFwdFlatResult>.Err(res.Error);
        }

        /// <summary>Zero-GC flat NeRF volume render backward pass into caller-supplied spans.</summary>
        public static unsafe SynopUnitResult NerfVolumeRenderBwdFlatInto(
            ReadOnlySpan<float> dRgb,
            ReadOnlySpan<float> sigmas,
            ReadOnlySpan<float> rgbs,
            ReadOnlySpan<float> deltas,
            uint nRays,
            uint nSamples,
            Span<float> outDSigmas,
            Span<float> outDRgbs,
            Rgb3 bgRgb = default)
        {
            ulong nr = nRays;
            ulong total = nr * (ulong)nSamples;
            if ((ulong)dRgb.Length != nr * 3UL || (ulong)sigmas.Length != total ||
                (ulong)rgbs.Length != total * 3UL || (ulong)deltas.Length != total ||
                (ulong)outDSigmas.Length < total || (ulong)outDRgbs.Length < total * 3UL)
            {
                return SynopUnitResult.Err(
                    new SynopError(SynopStatus.ErrInvalidArg, "NerfVolumeRenderBwdFlatInto length mismatch"));
            }

            float* bg = stackalloc float[3];
            bg[0] = bgRgb.R;
            bg[1] = bgRgb.G;
            bg[2] = bgRgb.B;

            fixed (float* pDRgb = dRgb)
            fixed (float* pSig = sigmas)
            fixed (float* pRgb = rgbs)
            fixed (float* pDel = deltas)
            fixed (float* pOutDSig = outDSigmas)
            fixed (float* pOutDRgb = outDRgbs)
            {
                uint st = NativeMethodsThreeD.synop_3d_nerf_volume_render_bwd_flat(
                    pDRgb, pSig, pRgb, pDel, nRays, nSamples, bg, pOutDSig, pOutDRgb);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<NerfVolumeRenderBwdFlatResult> NerfVolumeRenderBwdFlat(
            ReadOnlySpan<float> dRgb,
            ReadOnlySpan<float> sigmas,
            ReadOnlySpan<float> rgbs,
            ReadOnlySpan<float> deltas,
            uint nRays,
            uint nSamples,
            Rgb3 bgRgb = default)
        {
            int total = checked((int)((ulong)nRays * (ulong)nSamples));
            float[] outDSig = total > 0 ? new float[total] : Array.Empty<float>();
            float[] outDRgb = total > 0 ? new float[checked(total * 3)] : Array.Empty<float>();
            SynopUnitResult res = NerfVolumeRenderBwdFlatInto(
                dRgb, sigmas, rgbs, deltas, nRays, nSamples, outDSig, outDRgb, bgRgb);
            return res.IsOk
                ? SynopResult<NerfVolumeRenderBwdFlatResult>.Ok(new NerfVolumeRenderBwdFlatResult(outDSig, outDRgb))
                : SynopResult<NerfVolumeRenderBwdFlatResult>.Err(res.Error);
        }

        public static unsafe SynopResult<NerfVolumeRenderBwdTensorResult> NerfVolumeRenderBwd(
            Tensor dRgb,
            Tensor sigmas,
            Tensor rgbs,
            Tensor deltas,
            uint nRays,
            uint nSamples,
            Rgb3 bgRgb = default)
        {
            if (dRgb == null) return SynopResult<NerfVolumeRenderBwdTensorResult>.Err(SynopStatus.ErrNullPointer, "dRgb is null");
            if (sigmas == null) return SynopResult<NerfVolumeRenderBwdTensorResult>.Err(SynopStatus.ErrNullPointer, "sigmas is null");
            if (rgbs == null) return SynopResult<NerfVolumeRenderBwdTensorResult>.Err(SynopStatus.ErrNullPointer, "rgbs is null");
            if (deltas == null) return SynopResult<NerfVolumeRenderBwdTensorResult>.Err(SynopStatus.ErrNullPointer, "deltas is null");

            float* bg = stackalloc float[3];
            bg[0] = bgRgb.R;
            bg[1] = bgRgb.G;
            bg[2] = bgRgb.B;

            IntPtr ds = IntPtr.Zero;
            IntPtr dr = IntPtr.Zero;
            uint st = NativeMethodsThreeD.synop_3d_nerf_volume_render_bwd_tensor(
                dRgb.RawHandle, sigmas.RawHandle, rgbs.RawHandle, deltas.RawHandle, nRays, nSamples, bg, &ds, &dr);
            return st == 0u
                ? SynopResult<NerfVolumeRenderBwdTensorResult>.Ok(
                    new NerfVolumeRenderBwdTensorResult(new Tensor(ds), new Tensor(dr)))
                : SynopResult<NerfVolumeRenderBwdTensorResult>.FromLastError(st);
        }

        // ---- Full 13-Symbol 3D Catalog ----

        public static unsafe SynopResult<ThreeDCatalog> Catalog()
        {
            SynopThreeDCatalogNative raw = default;
            uint st = NativeMethodsThreeD.synop_3d_catalog(&raw);
            return st == 0u
                ? SynopResult<ThreeDCatalog>.Ok(new ThreeDCatalog(raw))
                : SynopResult<ThreeDCatalog>.FromLastError(st);
        }
    }
}
