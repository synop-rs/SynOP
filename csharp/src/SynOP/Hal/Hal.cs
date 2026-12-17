using System;
using System.Text;
using System.Threading;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Hal
{
    internal static class HalUtf8Helper
    {
        internal static unsafe string ReadFixedUtf8(byte* buf, int capacity)
        {
            if (buf == null || capacity <= 0)
            {
                return string.Empty;
            }

            int len = 0;
            while (len < capacity && buf[len] != 0)
            {
                len++;
            }

            return len == 0 ? string.Empty : Encoding.UTF8.GetString(buf, len);
        }

        internal static void WriteNullTerminatedUtf8(string value, Span<byte> destination, int byteCount)
        {
            if (byteCount > 0)
            {
                Encoding.UTF8.GetBytes(value.AsSpan(), destination);
            }
            destination[byteCount] = 0;
        }
    }

    // ========================================================================
    // Managed Immutable Value Structs Mirroring Layer 0 HAL C99 PODs
    // ========================================================================

    /// <summary>Managed snapshot of `SynopGpuArchProfileInfo` (120B C99 POD).</summary>
    public readonly struct GpuArchProfileInfo
    {
        public readonly uint SmArch;
        public readonly uint MaxSmemPerSmBytes;
        public readonly uint TmemBytesPerSm;
        public readonly bool SupportsBf16;
        public readonly bool SupportsCpAsync;
        public readonly bool SupportsTma;
        public readonly bool SupportsCtaClusters;
        public readonly bool SupportsWgmma;
        public readonly bool SupportsTcgen05Tmem;
        public readonly bool SupportsSm120BlockScaledMma;
        public readonly bool SupportsFp8Tensorcore;
        public readonly bool SupportsNvfp4Hw;
        public readonly bool SupportsMxfpHw;
        public readonly bool RequiresArchASuffix;
        public readonly string Family;
        public readonly string PreferredFa;

        internal unsafe GpuArchProfileInfo(SynopGpuArchProfileInfoNative* raw)
        {
            SmArch = raw->SmArch;
            MaxSmemPerSmBytes = raw->MaxSmemPerSmBytes;
            TmemBytesPerSm = raw->TmemBytesPerSm;
            SupportsBf16 = raw->SupportsBf16 != 0;
            SupportsCpAsync = raw->SupportsCpAsync != 0;
            SupportsTma = raw->SupportsTma != 0;
            SupportsCtaClusters = raw->SupportsCtaClusters != 0;
            SupportsWgmma = raw->SupportsWgmma != 0;
            SupportsTcgen05Tmem = raw->SupportsTcgen05Tmem != 0;
            SupportsSm120BlockScaledMma = raw->SupportsSm120BlockScaledMma != 0;
            SupportsFp8Tensorcore = raw->SupportsFp8Tensorcore != 0;
            SupportsNvfp4Hw = raw->SupportsNvfp4Hw != 0;
            SupportsMxfpHw = raw->SupportsMxfpHw != 0;
            RequiresArchASuffix = raw->RequiresArchASuffix != 0;
            Family = HalUtf8Helper.ReadFixedUtf8(raw->Family, 48);
            PreferredFa = HalUtf8Helper.ReadFixedUtf8(raw->PreferredFa, 48);
        }
    }

    /// <summary>Managed snapshot of `SynopNvrtcTargetInfo` (124B C99 POD).</summary>
    public readonly struct NvrtcTargetInfo
    {
        public readonly uint RequestedSm;
        public readonly uint ResolvedSm;
        public readonly bool ClampedByToolkit;
        public readonly string ArchFlag;
        public readonly string EffectiveFa;

        internal unsafe NvrtcTargetInfo(SynopNvrtcTargetInfoNative* raw)
        {
            RequestedSm = raw->RequestedSm;
            ResolvedSm = raw->ResolvedSm;
            ClampedByToolkit = raw->ClampedByToolkit != 0;
            ArchFlag = HalUtf8Helper.ReadFixedUtf8(raw->ArchFlag, 64);
            EffectiveFa = HalUtf8Helper.ReadFixedUtf8(raw->EffectiveFa, 48);
        }
    }

    /// <summary>Managed snapshot of `SynopCpuIsaInfo` (72B C99 POD).</summary>
    public readonly struct CpuIsaInfo
    {
        public readonly uint VectorWidthBytes;
        public readonly bool ForcedByEnv;
        public readonly bool HasFma;
        public readonly bool HasF16c;
        public readonly string DetectedIsa;
        public readonly string ActiveIsa;

        internal unsafe CpuIsaInfo(SynopCpuIsaInfoNative* raw)
        {
            VectorWidthBytes = raw->VectorWidthBytes;
            ForcedByEnv = raw->ForcedByEnv != 0;
            HasFma = raw->HasFma != 0;
            HasF16c = raw->HasF16c != 0;
            DetectedIsa = HalUtf8Helper.ReadFixedUtf8(raw->DetectedIsa, 32);
            ActiveIsa = HalUtf8Helper.ReadFixedUtf8(raw->ActiveIsa, 32);
        }
    }

    /// <summary>Managed snapshot of `SynopForkEpochInfo` (16B C99 POD).</summary>
    public readonly struct ForkEpochInfo
    {
        public readonly ulong Generation;
        public readonly uint Pid;
        public readonly bool IsValidInCurrentProcess;

        internal unsafe ForkEpochInfo(SynopForkEpochInfoNative* raw)
        {
            Generation = raw->Generation;
            Pid = raw->Pid;
            IsValidInCurrentProcess = raw->IsValidInCurrentProcess != 0;
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopLaunchGridInfo` (40B C99 POD).</summary>
    public readonly struct LaunchGridInfo
    {
        public readonly ulong TotalThreads;
        public readonly uint GridX;
        public readonly uint GridY;
        public readonly uint GridZ;
        public readonly uint BlockX;
        public readonly uint BlockY;
        public readonly uint BlockZ;
        public readonly uint SharedMemBytes;
        public readonly bool HasCluster;
        public readonly bool HasTotalThreads;

        internal unsafe LaunchGridInfo(SynopLaunchGridInfoNative* raw)
        {
            TotalThreads = raw->TotalThreads;
            GridX = raw->Grid[0];
            GridY = raw->Grid[1];
            GridZ = raw->Grid[2];
            BlockX = raw->Block[0];
            BlockY = raw->Block[1];
            BlockZ = raw->Block[2];
            SharedMemBytes = raw->SharedMemBytes;
            HasCluster = raw->HasCluster != 0;
            HasTotalThreads = raw->HasTotalThreads != 0;
        }
    }

    /// <summary>Managed snapshot of `SynopDeviceInfo` (320B C99 POD).</summary>
    public readonly struct DeviceInfo
    {
        public readonly ulong TotalMemoryBytes;
        public readonly ulong VmmGranularityBytes;
        public readonly uint DeviceId;
        public readonly uint ComputeMajor;
        public readonly uint ComputeMinor;
        public readonly uint WarpSize;
        public readonly uint ComputeUnitCount;
        public readonly uint SharedMemPerBlockBytes;
        public readonly uint CacheLineBytes;
        public readonly uint DeviceKindCode;
        public readonly GpuArchProfileInfo ArchProfile;
        public readonly string Name;
        public readonly string Kind;

        internal unsafe DeviceInfo(SynopDeviceInfoNative* raw)
        {
            TotalMemoryBytes = raw->TotalMemoryBytes;
            VmmGranularityBytes = raw->VmmGranularityBytes;
            DeviceId = raw->DeviceId;
            ComputeMajor = raw->ComputeMajor;
            ComputeMinor = raw->ComputeMinor;
            WarpSize = raw->WarpSize;
            ComputeUnitCount = raw->ComputeUnitCount;
            SharedMemPerBlockBytes = raw->SharedMemPerBlockBytes;
            CacheLineBytes = raw->CacheLineBytes;
            DeviceKindCode = raw->DeviceKindCode;
            ArchProfile = new GpuArchProfileInfo(&raw->ArchProfile);
            Name = HalUtf8Helper.ReadFixedUtf8(raw->Name, 128);
            Kind = HalUtf8Helper.ReadFixedUtf8(raw->Kind, 24);
        }
    }

    /// <summary>Managed snapshot of `SynopSlabProbeInfo` (88B C99 POD).</summary>
    public readonly struct SlabProbeInfo
    {
        public readonly ulong ByteLen;
        public readonly ulong CacheHits;
        public readonly ulong OsMmaps;
        public readonly string Backing;

        internal unsafe SlabProbeInfo(SynopSlabProbeInfoNative* raw)
        {
            ByteLen = raw->ByteLen;
            CacheHits = raw->CacheHits;
            OsMmaps = raw->OsMmaps;
            Backing = HalUtf8Helper.ReadFixedUtf8(raw->Backing, 64);
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopWxCodeBufferInfo` (12B C99 POD).</summary>
    public readonly struct WxCodeBufferInfo
    {
        public readonly uint CodeLen;
        public readonly uint MappedLen;
        public readonly bool IsSealedExec;

        internal unsafe WxCodeBufferInfo(SynopWxCodeBufferInfoNative* raw)
        {
            CodeLen = raw->CodeLen;
            MappedLen = raw->MappedLen;
            IsSealedExec = raw->IsSealedExec != 0;
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopPjrtBufferTypes` (16B C99 POD).</summary>
    public readonly struct PjrtBufferTypes
    {
        public readonly int F32;
        public readonly int F16;
        public readonly int Bf16;
        public readonly int U8;

        internal PjrtBufferTypes(SynopPjrtBufferTypesNative raw)
        {
            F32 = raw.F32;
            F16 = raw.F16;
            Bf16 = raw.Bf16;
            U8 = raw.U8;
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopHalAbiCatalog` (56B C99 POD).</summary>
    public readonly struct HalAbiCatalog
    {
        public readonly int PjrtBufferTypeF32;
        public readonly int PjrtBufferTypeF16;
        public readonly int PjrtBufferTypeBf16;
        public readonly int PjrtBufferTypeU8;
        public readonly int PjrtHostSemanticsImmutable;
        public readonly uint CudaVtableBytes;
        public readonly uint CublasltVtableBytes;
        public readonly uint CufftVtableBytes;
        public readonly uint HipVtableBytes;
        public readonly uint MetalVtableBytes;
        public readonly uint VulkanVtableBytes;
        public readonly uint PjrtVtableBytes;
        public readonly uint SimdVtableBytes;
        public readonly uint PubUseSymbolCount;

        internal HalAbiCatalog(SynopHalAbiCatalogNative raw)
        {
            PjrtBufferTypeF32 = raw.PjrtBufferTypeF32;
            PjrtBufferTypeF16 = raw.PjrtBufferTypeF16;
            PjrtBufferTypeBf16 = raw.PjrtBufferTypeBf16;
            PjrtBufferTypeU8 = raw.PjrtBufferTypeU8;
            PjrtHostSemanticsImmutable = raw.PjrtHostSemanticsImmutable;
            CudaVtableBytes = raw.CudaVtableBytes;
            CublasltVtableBytes = raw.CublasltVtableBytes;
            CufftVtableBytes = raw.CufftVtableBytes;
            HipVtableBytes = raw.HipVtableBytes;
            MetalVtableBytes = raw.MetalVtableBytes;
            VulkanVtableBytes = raw.VulkanVtableBytes;
            PjrtVtableBytes = raw.PjrtVtableBytes;
            SimdVtableBytes = raw.SimdVtableBytes;
            PubUseSymbolCount = raw.PubUseSymbolCount;
        }
    }

    // ========================================================================
    // Deterministic IDisposable Wrapper: WorkStealingDeque
    // ========================================================================

    /// <summary>
    /// Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopWorkStealingDequeHandle`
    /// (lock-free Chase-Lev `WorkStealingDeque&lt;u64&gt;`).
    /// </summary>
    public sealed class WorkStealingDeque : IDisposable
    {
        private IntPtr _handle;

        internal WorkStealingDeque(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;

        internal IntPtr RawHandle => _handle;

        internal IntPtr ReleaseRawHandle()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            GC.SuppressFinalize(this);
            return h;
        }

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~WorkStealingDeque()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsHal.synop_hal_work_stealing_deque_free(h);
            }
        }

        public static unsafe SynopResult<WorkStealingDeque> Create(nuint capacity = 64)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsHal.synop_hal_work_stealing_deque_new(capacity, &raw);
            return st == 0u
                ? SynopResult<WorkStealingDeque>.Ok(new WorkStealingDeque(raw))
                : SynopResult<WorkStealingDeque>.FromLastError(st);
        }

        public SynopUnitResult PushLocal(ulong item)
        {
            uint st = NativeMethodsHal.synop_hal_work_stealing_deque_push_local(_handle, item);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<ulong?> PopLocal()
        {
            ulong item = 0;
            byte hasItem = 0;
            uint st = NativeMethodsHal.synop_hal_work_stealing_deque_pop_local(_handle, &item, &hasItem);
            if (st != 0u)
            {
                return SynopResult<ulong?>.FromLastError(st);
            }
            return SynopResult<ulong?>.Ok(hasItem != 0 ? (ulong?)item : null);
        }

        public unsafe SynopResult<ulong?> Steal()
        {
            ulong item = 0;
            byte hasItem = 0;
            uint st = NativeMethodsHal.synop_hal_work_stealing_deque_steal(_handle, &item, &hasItem);
            if (st != 0u)
            {
                return SynopResult<ulong?>.FromLastError(st);
            }
            return SynopResult<ulong?>.Ok(hasItem != 0 ? (ulong?)item : null);
        }

        public unsafe SynopResult<nuint> Len()
        {
            nuint len = 0;
            uint st = NativeMethodsHal.synop_hal_work_stealing_deque_len(_handle, &len);
            return st == 0u ? SynopResult<nuint>.Ok(len) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<bool> IsEmpty()
        {
            byte empty = 0;
            uint st = NativeMethodsHal.synop_hal_work_stealing_deque_is_empty(_handle, &empty);
            return st == 0u ? SynopResult<bool>.Ok(empty != 0) : SynopResult<bool>.FromLastError(st);
        }
    }

    // ========================================================================
    // Deterministic IDisposable Wrapper: NumaSlabAllocator
    // ========================================================================

    /// <summary>
    /// Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopNumaSlabAllocatorHandle`
    /// (NUMA-aware slab &amp; THP allocator).
    /// </summary>
    public sealed class NumaSlabAllocator : IDisposable
    {
        private IntPtr _handle;

        internal NumaSlabAllocator(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;

        internal IntPtr RawHandle => _handle;

        internal IntPtr ReleaseRawHandle()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            GC.SuppressFinalize(this);
            return h;
        }

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~NumaSlabAllocator()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsHal.synop_hal_numa_slab_allocator_free(h);
            }
        }

        public static unsafe SynopResult<NumaSlabAllocator> Create(ushort numaNode = 0)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsHal.synop_hal_numa_slab_allocator_new(numaNode, &raw);
            return st == 0u
                ? SynopResult<NumaSlabAllocator>.Ok(new NumaSlabAllocator(raw))
                : SynopResult<NumaSlabAllocator>.FromLastError(st);
        }

        public unsafe SynopResult<ushort> NumaNode()
        {
            ushort node = 0;
            uint st = NativeMethodsHal.synop_hal_numa_slab_allocator_numa_node(_handle, &node);
            return st == 0u ? SynopResult<ushort>.Ok(node) : SynopResult<ushort>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> CacheHits()
        {
            ulong hits = 0;
            uint st = NativeMethodsHal.synop_hal_numa_slab_allocator_cache_hits(_handle, &hits);
            return st == 0u ? SynopResult<ulong>.Ok(hits) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> OsMmaps()
        {
            ulong mmaps = 0;
            uint st = NativeMethodsHal.synop_hal_numa_slab_allocator_os_mmaps(_handle, &mmaps);
            return st == 0u ? SynopResult<ulong>.Ok(mmaps) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<SlabProbeInfo> ProbeAllocate(
            nuint bytes,
            string? hugePolicy = "default",
            bool zeroInit = true)
        {
            SynopSlabProbeInfoNative raw = default;
            uint st;
            if (string.IsNullOrEmpty(hugePolicy))
            {
                st = NativeMethodsHal.synop_hal_numa_slab_allocator_probe_allocate(
                    _handle,
                    bytes,
                    null,
                    zeroInit,
                    &raw);
            }
            else
            {
                string policy = hugePolicy!;
                int byteCount = Encoding.UTF8.GetByteCount(policy);
                Span<byte> policyBuf = byteCount < 256
                    ? stackalloc byte[byteCount + 1]
                    : new byte[byteCount + 1];
                HalUtf8Helper.WriteNullTerminatedUtf8(policy, policyBuf, byteCount);
                fixed (byte* pPolicy = policyBuf)
                {
                    st = NativeMethodsHal.synop_hal_numa_slab_allocator_probe_allocate(
                        _handle,
                        bytes,
                        pPolicy,
                        zeroInit,
                        &raw);
                }
            }

            return st == 0u
                ? SynopResult<SlabProbeInfo>.Ok(new SlabProbeInfo(&raw))
                : SynopResult<SlabProbeInfo>.FromLastError(st);
        }
    }

    // ========================================================================
    // Static Layer 0 HAL Facade (`synop-hal` 100.0% C99 Parity)
    // ========================================================================

    /// <summary>
    /// Managed zero-exception facade over SynOP Layer 0 HAL (`synop_c_hal.h`).
    /// </summary>
    public static class SynopHal
    {
        // 1. GPU Architecture Profile & NVRTC Target Resolver

        public static unsafe SynopResult<GpuArchProfileInfo> GpuProfileFromSm(uint major, uint minor)
        {
            SynopGpuArchProfileInfoNative raw = default;
            uint st = NativeMethodsHal.synop_hal_gpu_profile_from_sm(major, minor, &raw);
            return st == 0u
                ? SynopResult<GpuArchProfileInfo>.Ok(new GpuArchProfileInfo(&raw))
                : SynopResult<GpuArchProfileInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<GpuArchProfileInfo> GpuProfileCpuDefault()
        {
            SynopGpuArchProfileInfoNative raw = default;
            uint st = NativeMethodsHal.synop_hal_gpu_profile_cpu_default(&raw);
            return st == 0u
                ? SynopResult<GpuArchProfileInfo>.Ok(new GpuArchProfileInfo(&raw))
                : SynopResult<GpuArchProfileInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<bool> GpuProfileSupportsFa(uint major, uint minor, string faVersion)
        {
            if (faVersion == null)
            {
                return SynopResult<bool>.Err(SynopStatus.ErrNullPointer, "faVersion is null");
            }

            int byteCount = Encoding.UTF8.GetByteCount(faVersion);
            Span<byte> buf = byteCount < 256
                ? stackalloc byte[byteCount + 1]
                : new byte[byteCount + 1];
            HalUtf8Helper.WriteNullTerminatedUtf8(faVersion, buf, byteCount);
            byte supported = 0;
            fixed (byte* pFa = buf)
            {
                uint st = NativeMethodsHal.synop_hal_gpu_profile_supports_fa(major, minor, pFa, &supported);
                return st == 0u
                    ? SynopResult<bool>.Ok(supported != 0)
                    : SynopResult<bool>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<NvrtcTargetInfo> ResolveNvrtcTarget(
            uint major,
            uint minor,
            int toolkitMajor,
            int toolkitMinor)
        {
            SynopNvrtcTargetInfoNative raw = default;
            uint st = NativeMethodsHal.synop_hal_resolve_nvrtc_target(
                major,
                minor,
                toolkitMajor,
                toolkitMinor,
                &raw);
            return st == 0u
                ? SynopResult<NvrtcTargetInfo>.Ok(new NvrtcTargetInfo(&raw))
                : SynopResult<NvrtcTargetInfo>.FromLastError(st);
        }

        // 2. CPU ISA Capability Probe & OS PAL / CSPRNG / Path Firewall / Fork Epoch

        public static unsafe SynopResult<CpuIsaInfo> ProbeCpuIsa()
        {
            SynopCpuIsaInfoNative raw = default;
            uint st = NativeMethodsHal.synop_hal_probe_cpu_isa(&raw);
            return st == 0u
                ? SynopResult<CpuIsaInfo>.Ok(new CpuIsaInfo(&raw))
                : SynopResult<CpuIsaInfo>.FromLastError(st);
        }

        public static nuint ThpThresholdBytes() => NativeMethodsHal.synop_hal_thp_threshold_bytes();

        public static nuint OsPageSize() => NativeMethodsHal.synop_hal_os_page_size();

        public static unsafe SynopResult<ulong> CsprngU64()
        {
            ulong value = 0;
            uint st = NativeMethodsHal.synop_hal_csprng_u64(&value);
            return st == 0u ? SynopResult<ulong>.Ok(value) : SynopResult<ulong>.FromLastError(st);
        }

        /// <summary>Zero-GC OS CSPRNG fill into caller-supplied span.</summary>
        public static unsafe SynopUnitResult CsprngBytes(Span<byte> destination)
        {
            byte dummy = 0;
            fixed (byte* pDst = destination)
            {
                byte* ptr = destination.IsEmpty ? &dummy : pDst;
                uint st = NativeMethodsHal.synop_hal_csprng_bytes(ptr, (nuint)destination.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static SynopResult<byte[]> CsprngBytes(int length)
        {
            if (length < 0)
            {
                return SynopResult<byte[]>.Err(SynopStatus.ErrInvalidArg, "length must be non-negative");
            }

            byte[] buf = new byte[length];
            SynopUnitResult res = CsprngBytes(buf.AsSpan());
            return res.IsOk ? SynopResult<byte[]>.Ok(buf) : SynopResult<byte[]>.Err(res.Error);
        }

        public static unsafe SynopResult<string> JoinConfinedPath(string baseDir, string relPath)
        {
            if (baseDir == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "baseDir is null");
            }
            if (relPath == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "relPath is null");
            }

            int baseByteCount = Encoding.UTF8.GetByteCount(baseDir);
            Span<byte> baseBuf = baseByteCount < 256
                ? stackalloc byte[baseByteCount + 1]
                : new byte[baseByteCount + 1];
            HalUtf8Helper.WriteNullTerminatedUtf8(baseDir, baseBuf, baseByteCount);

            int relByteCount = Encoding.UTF8.GetByteCount(relPath);
            Span<byte> relBuf = relByteCount < 256
                ? stackalloc byte[relByteCount + 1]
                : new byte[relByteCount + 1];
            HalUtf8Helper.WriteNullTerminatedUtf8(relPath, relBuf, relByteCount);

            Span<byte> stackOut = stackalloc byte[512];
            nuint needed = 0;

            fixed (byte* pBase = baseBuf)
            fixed (byte* pRel = relBuf)
            fixed (byte* pStackOut = stackOut)
            {
                uint st = NativeMethodsHal.synop_hal_join_confined_path(
                    pBase,
                    pRel,
                    pStackOut,
                    (nuint)stackOut.Length,
                    &needed);

                if (st == 0u)
                {
                    return SynopResult<string>.Ok(
                        needed == 0 ? string.Empty : Encoding.UTF8.GetString(pStackOut, checked((int)needed)));
                }

                if (st == (uint)SynopStatus.ErrInvalidArg && needed + 1 > (nuint)stackOut.Length)
                {
                    int cap = checked((int)(needed + 1));
                    byte[] heapOut = new byte[cap];
                    fixed (byte* pHeapOut = heapOut)
                    {
                        st = NativeMethodsHal.synop_hal_join_confined_path(
                            pBase,
                            pRel,
                            pHeapOut,
                            (nuint)cap,
                            &needed);
                        if (st == 0u)
                        {
                            return SynopResult<string>.Ok(
                                needed == 0 ? string.Empty : Encoding.UTF8.GetString(pHeapOut, checked((int)needed)));
                        }
                    }
                }

                return SynopResult<string>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<ForkEpochInfo> ForkEpochStamp()
        {
            SynopForkEpochInfoNative raw = default;
            uint st = NativeMethodsHal.synop_hal_fork_epoch_stamp(&raw);
            return st == 0u
                ? SynopResult<ForkEpochInfo>.Ok(new ForkEpochInfo(&raw))
                : SynopResult<ForkEpochInfo>.FromLastError(st);
        }

        // 3. Launch Grid Validation

        public static unsafe SynopResult<LaunchGridInfo> ValidateLaunchGrid(
            uint gx,
            uint gy,
            uint gz,
            uint bx,
            uint by,
            uint bz,
            uint sharedMem = 0u)
        {
            SynopLaunchGridInfoNative raw = default;
            uint st = NativeMethodsHal.synop_hal_validate_launch_grid(
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                sharedMem,
                &raw);
            return st == 0u
                ? SynopResult<LaunchGridInfo>.Ok(new LaunchGridInfo(&raw))
                : SynopResult<LaunchGridInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<LaunchGridInfo> ValidateLaunchGridWithCluster(
            uint gx,
            uint gy,
            uint gz,
            uint bx,
            uint by,
            uint bz,
            ushort cx,
            ushort cy,
            ushort cz,
            uint sharedMem = 0u)
        {
            SynopLaunchGridInfoNative raw = default;
            uint st = NativeMethodsHal.synop_hal_validate_launch_grid_with_cluster(
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                cx,
                cy,
                cz,
                sharedMem,
                &raw);
            return st == 0u
                ? SynopResult<LaunchGridInfo>.Ok(new LaunchGridInfo(&raw))
                : SynopResult<LaunchGridInfo>.FromLastError(st);
        }

        // 4. Device Enumeration, Capabilities & Registry

        public static unsafe SynopResult<DeviceInfo> CpuDeviceInfo()
        {
            SynopDeviceInfoNative raw = default;
            uint st = NativeMethodsHal.synop_hal_cpu_device_info(&raw);
            return st == 0u
                ? SynopResult<DeviceInfo>.Ok(new DeviceInfo(&raw))
                : SynopResult<DeviceInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<DeviceInfo> CpuDeviceInfo(uint ordinal)
        {
            SynopDeviceInfoNative raw = default;
            uint st = NativeMethodsHal.synop_hal_cpu_device_info_at(ordinal, &raw);
            return st == 0u
                ? SynopResult<DeviceInfo>.Ok(new DeviceInfo(&raw))
                : SynopResult<DeviceInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<bool> CpuSupportsNativeDtype(string dtype)
        {
            if (dtype == null)
            {
                return SynopResult<bool>.Err(SynopStatus.ErrNullPointer, "dtype is null");
            }

            int byteCount = Encoding.UTF8.GetByteCount(dtype);
            Span<byte> buf = byteCount < 256
                ? stackalloc byte[byteCount + 1]
                : new byte[byteCount + 1];
            HalUtf8Helper.WriteNullTerminatedUtf8(dtype, buf, byteCount);
            byte supported = 0;
            fixed (byte* pDt = buf)
            {
                uint st = NativeMethodsHal.synop_hal_cpu_supports_native_dtype(pDt, &supported);
                return st == 0u
                    ? SynopResult<bool>.Ok(supported != 0)
                    : SynopResult<bool>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<bool> CpuSupportsTensorCore(string dtype)
        {
            if (dtype == null)
            {
                return SynopResult<bool>.Err(SynopStatus.ErrNullPointer, "dtype is null");
            }

            int byteCount = Encoding.UTF8.GetByteCount(dtype);
            Span<byte> buf = byteCount < 256
                ? stackalloc byte[byteCount + 1]
                : new byte[byteCount + 1];
            HalUtf8Helper.WriteNullTerminatedUtf8(dtype, buf, byteCount);
            byte supported = 0;
            fixed (byte* pDt = buf)
            {
                uint st = NativeMethodsHal.synop_hal_cpu_supports_tensor_core(pDt, &supported);
                return st == 0u
                    ? SynopResult<bool>.Ok(supported != 0)
                    : SynopResult<bool>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<DeviceInfo[]> EnumerateDevices()
        {
            nuint count = 0;
            uint st = NativeMethodsHal.synop_hal_enumerate_devices(null, 0, &count);
            if (st != 0u)
            {
                return SynopResult<DeviceInfo[]>.FromLastError(st);
            }

            if (count == 0)
            {
                return SynopResult<DeviceInfo[]>.Ok(Array.Empty<DeviceInfo>());
            }

            int cap = checked((int)count);
            SynopDeviceInfoNative[] rawDevs = new SynopDeviceInfoNative[cap];
            nuint written = 0;
            fixed (SynopDeviceInfoNative* pDevs = rawDevs)
            {
                st = NativeMethodsHal.synop_hal_enumerate_devices(pDevs, (nuint)cap, &written);
                if (st != 0u)
                {
                    return SynopResult<DeviceInfo[]>.FromLastError(st);
                }

                int actual = checked((int)written);
                if (actual > cap)
                {
                    actual = cap;
                }

                DeviceInfo[] result = new DeviceInfo[actual];
                for (int i = 0; i < actual; i++)
                {
                    result[i] = new DeviceInfo(&pDevs[i]);
                }

                return SynopResult<DeviceInfo[]>.Ok(result);
            }
        }

        public static uint RegistryDeviceCount() => NativeMethodsHal.synop_hal_registry_device_count();

        // 5. BLIS GEMM F32 & MXCSR DenormalGuard

        /// <summary>Zero-GC multi-core BLIS F32 GEMM: `C = alpha * A * B + beta * C`.</summary>
        public static unsafe SynopUnitResult BlisGemmF32(
            nuint m,
            nuint n,
            nuint k,
            float alpha,
            ReadOnlySpan<float> a,
            ReadOnlySpan<float> b,
            float beta,
            Span<float> cOut)
        {
            float dummyA = 0f;
            float dummyB = 0f;
            float dummyC = 0f;
            fixed (float* pA = a)
            fixed (float* pB = b)
            fixed (float* pC = cOut)
            {
                uint st = NativeMethodsHal.synop_hal_blis_gemm_f32(
                    m,
                    n,
                    k,
                    alpha,
                    a.IsEmpty ? &dummyA : pA,
                    (nuint)a.Length,
                    b.IsEmpty ? &dummyB : pB,
                    (nuint)b.Length,
                    beta,
                    cOut.IsEmpty ? &dummyC : pC,
                    (nuint)cOut.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static unsafe SynopResult<bool> VerifyDenormalGuard()
        {
            byte ok = 0;
            uint st = NativeMethodsHal.synop_hal_verify_denormal_guard(&ok);
            return st == 0u ? SynopResult<bool>.Ok(ok != 0) : SynopResult<bool>.FromLastError(st);
        }

        // 8. W^X Code Buffer Probe, PJRT Buffer Types, DeviceAddr & Full 149-Symbol Catalog

        public static unsafe SynopResult<WxCodeBufferInfo> ProbeWxCodeBuffer()
        {
            SynopWxCodeBufferInfoNative raw = default;
            uint st = NativeMethodsHal.synop_hal_probe_wx_code_buffer(&raw);
            return st == 0u
                ? SynopResult<WxCodeBufferInfo>.Ok(new WxCodeBufferInfo(&raw))
                : SynopResult<WxCodeBufferInfo>.FromLastError(st);
        }

        /// <summary>Zero-GC W^X code buffer probe over caller-supplied machine code bytes.</summary>
        public static unsafe SynopResult<WxCodeBufferInfo> ProbeWxCodeBuffer(ReadOnlySpan<byte> machineCode)
        {
            SynopWxCodeBufferInfoNative raw = default;
            byte dummy = 0;
            fixed (byte* pCode = machineCode)
            {
                uint st = NativeMethodsHal.synop_hal_probe_wx_code_buffer_bytes(
                    machineCode.IsEmpty ? &dummy : pCode,
                    (nuint)machineCode.Length,
                    &raw);
                return st == 0u
                    ? SynopResult<WxCodeBufferInfo>.Ok(new WxCodeBufferInfo(&raw))
                    : SynopResult<WxCodeBufferInfo>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<PjrtBufferTypes> PjrtBufferTypes()
        {
            SynopPjrtBufferTypesNative raw = default;
            uint st = NativeMethodsHal.synop_hal_pjrt_buffer_types(&raw);
            return st == 0u
                ? SynopResult<PjrtBufferTypes>.Ok(new PjrtBufferTypes(raw))
                : SynopResult<PjrtBufferTypes>.FromLastError(st);
        }

        public static bool IsValidDeviceAddr(ulong addr) =>
            NativeMethodsHal.synop_hal_is_valid_device_addr(addr);

        public static unsafe SynopResult<HalAbiCatalog> AbiCatalog()
        {
            SynopHalAbiCatalogNative raw = default;
            uint st = NativeMethodsHal.synop_hal_abi_catalog(&raw);
            return st == 0u
                ? SynopResult<HalAbiCatalog>.Ok(new HalAbiCatalog(raw))
                : SynopResult<HalAbiCatalog>.FromLastError(st);
        }
    }
}
