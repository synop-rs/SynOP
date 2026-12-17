using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    /// <summary>Exact 120-byte C99 POD matching SynopGpuArchProfileInfo (SYNOP_STATIC_ASSERT == 120).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopGpuArchProfileInfoNative
    {
        public uint SmArch;
        public uint MaxSmemPerSmBytes;
        public uint TmemBytesPerSm;
        public byte SupportsBf16;
        public byte SupportsCpAsync;
        public byte SupportsTma;
        public byte SupportsCtaClusters;
        public byte SupportsWgmma;
        public byte SupportsTcgen05Tmem;
        public byte SupportsSm120BlockScaledMma;
        public byte SupportsFp8Tensorcore;
        public byte SupportsNvfp4Hw;
        public byte SupportsMxfpHw;
        public byte RequiresArchASuffix;
        public byte Pad0;
        public fixed byte Family[48];
        public fixed byte PreferredFa[48];
    }

    /// <summary>Exact 124-byte C99 POD matching SynopNvrtcTargetInfo (SYNOP_STATIC_ASSERT == 124).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopNvrtcTargetInfoNative
    {
        public uint RequestedSm;
        public uint ResolvedSm;
        public byte ClampedByToolkit;
        public fixed byte Pad0[3];
        public fixed byte ArchFlag[64];
        public fixed byte EffectiveFa[48];
    }

    /// <summary>Exact 72-byte C99 POD matching SynopCpuIsaInfo (SYNOP_STATIC_ASSERT == 72).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopCpuIsaInfoNative
    {
        public uint VectorWidthBytes;
        public byte ForcedByEnv;
        public byte HasFma;
        public byte HasF16c;
        public byte Pad0;
        public fixed byte DetectedIsa[32];
        public fixed byte ActiveIsa[32];
    }

    /// <summary>Exact 16-byte C99 POD matching SynopForkEpochInfo (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopForkEpochInfoNative
    {
        public ulong Generation;
        public uint Pid;
        public byte IsValidInCurrentProcess;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 40-byte C99 POD matching SynopLaunchGridInfo (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopLaunchGridInfoNative
    {
        public ulong TotalThreads;
        public fixed uint Grid[3];
        public fixed uint Block[3];
        public uint SharedMemBytes;
        public byte HasCluster;
        public byte HasTotalThreads;
        public fixed byte Pad0[2];
    }

    /// <summary>Exact 320-byte C99 POD matching SynopDeviceInfo (SYNOP_STATIC_ASSERT == 320).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopDeviceInfoNative
    {
        public ulong TotalMemoryBytes;
        public ulong VmmGranularityBytes;
        public uint DeviceId;
        public uint ComputeMajor;
        public uint ComputeMinor;
        public uint WarpSize;
        public uint ComputeUnitCount;
        public uint SharedMemPerBlockBytes;
        public uint CacheLineBytes;
        public uint DeviceKindCode;
        public SynopGpuArchProfileInfoNative ArchProfile;
        public fixed byte Name[128];
        public fixed byte Kind[24];
    }

    /// <summary>Exact 88-byte C99 POD matching SynopSlabProbeInfo (SYNOP_STATIC_ASSERT == 88).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopSlabProbeInfoNative
    {
        public ulong ByteLen;
        public ulong CacheHits;
        public ulong OsMmaps;
        public fixed byte Backing[64];
    }

    /// <summary>Exact 12-byte C99 POD matching SynopWxCodeBufferInfo (SYNOP_STATIC_ASSERT == 12).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopWxCodeBufferInfoNative
    {
        public uint CodeLen;
        public uint MappedLen;
        public byte IsSealedExec;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 16-byte C99 POD matching SynopPjrtBufferTypes (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopPjrtBufferTypesNative
    {
        public int F32;
        public int F16;
        public int Bf16;
        public int U8;
    }

    /// <summary>Exact 56-byte C99 POD matching SynopHalAbiCatalog (SYNOP_STATIC_ASSERT == 56).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopHalAbiCatalogNative
    {
        public int PjrtBufferTypeF32;
        public int PjrtBufferTypeF16;
        public int PjrtBufferTypeBf16;
        public int PjrtBufferTypeU8;
        public int PjrtHostSemanticsImmutable;
        public uint CudaVtableBytes;
        public uint CublasltVtableBytes;
        public uint CufftVtableBytes;
        public uint HipVtableBytes;
        public uint MetalVtableBytes;
        public uint VulkanVtableBytes;
        public uint PjrtVtableBytes;
        public uint SimdVtableBytes;
        public uint PubUseSymbolCount;
    }

    /// <summary>
    /// Stage 1 Layer 0 HAL P/Invoke declarations over Pure C99 `synop_c_hal.h` (`libsynop_ffi`).
    /// Strictly blittable signatures so Unity Mono, Unity IL2CPP AOT, and .NET 8+ marshal with zero GC allocation.
    /// </summary>
    internal static unsafe class NativeMethodsHal
    {
        static NativeMethodsHal()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // 1. GPU Architecture Profile & NVRTC Target Resolver
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_gpu_profile_from_sm(
            uint major,
            uint minor,
            SynopGpuArchProfileInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_gpu_profile_cpu_default(
            SynopGpuArchProfileInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_gpu_profile_supports_fa(
            uint major,
            uint minor,
            byte* faVerCstr,
            byte* outBool
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_resolve_nvrtc_target(
            uint major,
            uint minor,
            int toolkitMajor,
            int toolkitMinor,
            SynopNvrtcTargetInfoNative* outInfo
        );

        // 2. CPU ISA Capability Probe & OS PAL / CSPRNG / Path Firewall / Fork Epoch
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_probe_cpu_isa(
            SynopCpuIsaInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern nuint synop_hal_thp_threshold_bytes();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern nuint synop_hal_os_page_size();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_csprng_u64(
            ulong* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_csprng_bytes(
            byte* outBuf,
            nuint len
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_join_confined_path(
            byte* baseCstr,
            byte* relCstr,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_fork_epoch_stamp(
            SynopForkEpochInfoNative* outInfo
        );

        // 3. Launch Grid Validation
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_validate_launch_grid(
            uint gx,
            uint gy,
            uint gz,
            uint bx,
            uint by,
            uint bz,
            uint sharedMem,
            SynopLaunchGridInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_validate_launch_grid_with_cluster(
            uint gx,
            uint gy,
            uint gz,
            uint bx,
            uint by,
            uint bz,
            ushort cx,
            ushort cy,
            ushort cz,
            uint sharedMem,
            SynopLaunchGridInfoNative* outInfo
        );

        // 4. Device Enumeration, Capabilities & Registry
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_cpu_device_info(
            SynopDeviceInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_cpu_device_info_at(
            uint ordinal,
            SynopDeviceInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_cpu_supports_native_dtype(
            byte* dtypeCstr,
            byte* outBool
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_cpu_supports_tensor_core(
            byte* dtypeCstr,
            byte* outBool
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_enumerate_devices(
            SynopDeviceInfoNative* outBuf,
            nuint cap,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_registry_device_count();

        // 5. BLIS GEMM F32 & MXCSR DenormalGuard
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_blis_gemm_f32(
            nuint m,
            nuint n,
            nuint k,
            float alpha,
            float* a,
            nuint aLen,
            float* b,
            nuint bLen,
            float beta,
            float* cOut,
            nuint cLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_verify_denormal_guard(
            byte* outOk
        );

        // 6. Opaque 8B RAII Work-Stealing Deque
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_work_stealing_deque_new(
            nuint capacity,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_hal_work_stealing_deque_free(
            IntPtr handle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_work_stealing_deque_push_local(
            IntPtr handle,
            ulong item
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_work_stealing_deque_pop_local(
            IntPtr handle,
            ulong* outItem,
            byte* outHasItem
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_work_stealing_deque_steal(
            IntPtr handle,
            ulong* outItem,
            byte* outHasItem
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_work_stealing_deque_len(
            IntPtr handle,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_work_stealing_deque_is_empty(
            IntPtr handle,
            byte* outEmpty
        );

        // 7. Opaque 8B RAII NUMA Slab Allocator
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_numa_slab_allocator_new(
            ushort numaNode,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_hal_numa_slab_allocator_free(
            IntPtr handle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_numa_slab_allocator_numa_node(
            IntPtr handle,
            ushort* outNode
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_numa_slab_allocator_cache_hits(
            IntPtr handle,
            ulong* outHits
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_numa_slab_allocator_os_mmaps(
            IntPtr handle,
            ulong* outMmaps
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_numa_slab_allocator_probe_allocate(
            IntPtr handle,
            nuint bytes,
            byte* hugePolicyCstr,
            [MarshalAs(UnmanagedType.I1)] bool zeroInit,
            SynopSlabProbeInfoNative* outInfo
        );

        // 8. W^X Code Buffer Probe, PJRT Buffer Types, DeviceAddr & Full 149-Symbol Catalog
        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_probe_wx_code_buffer(
            SynopWxCodeBufferInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_probe_wx_code_buffer_bytes(
            byte* code,
            nuint codeLen,
            SynopWxCodeBufferInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_pjrt_buffer_types(
            SynopPjrtBufferTypesNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.I1)]
        internal static extern bool synop_hal_is_valid_device_addr(
            ulong addr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_hal_abi_catalog(
            SynopHalAbiCatalogNative* outInfo
        );
    }
}
