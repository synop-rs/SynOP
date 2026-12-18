package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;
import java.nio.charset.StandardCharsets;

/**
 * Exact Panama FFM struct layouts and downcall {@link MethodHandle} bindings for
 * {@code cpp/include/synop/synop_c_hal.h} (10 C99 POD structs, 39 functions).
 */
public final class NativeHal {
    private NativeHal() {}

    // =========================================================================
    // C99 POD Struct Layouts (10/10 verified against SYNOP_STATIC_ASSERT in synop_c_hal.h)
    // =========================================================================

    /** {@code SynopGpuArchProfileInfo}: 120 bytes, align 4. */
    public static final StructLayout GPU_ARCH_PROFILE_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("sm_arch"),
            ValueLayout.JAVA_INT.withName("max_smem_per_sm_bytes"),
            ValueLayout.JAVA_INT.withName("tmem_bytes_per_sm"),
            ValueLayout.JAVA_BYTE.withName("supports_bf16"),
            ValueLayout.JAVA_BYTE.withName("supports_cp_async"),
            ValueLayout.JAVA_BYTE.withName("supports_tma"),
            ValueLayout.JAVA_BYTE.withName("supports_cta_clusters"),
            ValueLayout.JAVA_BYTE.withName("supports_wgmma"),
            ValueLayout.JAVA_BYTE.withName("supports_tcgen05_tmem"),
            ValueLayout.JAVA_BYTE.withName("supports_sm120_block_scaled_mma"),
            ValueLayout.JAVA_BYTE.withName("supports_fp8_tensorcore"),
            ValueLayout.JAVA_BYTE.withName("supports_nvfp4_hw"),
            ValueLayout.JAVA_BYTE.withName("supports_mxfp_hw"),
            ValueLayout.JAVA_BYTE.withName("requires_arch_a_suffix"),
            MemoryLayout.paddingLayout(1),
            MemoryLayout.sequenceLayout(48, ValueLayout.JAVA_BYTE).withName("family"),
            MemoryLayout.sequenceLayout(48, ValueLayout.JAVA_BYTE).withName("preferred_fa")
    );

    public static final VarHandle VH_GPU_SM_ARCH =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("sm_arch"));
    public static final VarHandle VH_GPU_MAX_SMEM_PER_SM_BYTES =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("max_smem_per_sm_bytes"));
    public static final VarHandle VH_GPU_TMEM_BYTES_PER_SM =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("tmem_bytes_per_sm"));
    public static final VarHandle VH_GPU_SUPPORTS_BF16 =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("supports_bf16"));
    public static final VarHandle VH_GPU_SUPPORTS_CP_ASYNC =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("supports_cp_async"));
    public static final VarHandle VH_GPU_SUPPORTS_TMA =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("supports_tma"));
    public static final VarHandle VH_GPU_SUPPORTS_CTA_CLUSTERS =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("supports_cta_clusters"));
    public static final VarHandle VH_GPU_SUPPORTS_WGMMA =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("supports_wgmma"));
    public static final VarHandle VH_GPU_SUPPORTS_TCGEN05_TMEM =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("supports_tcgen05_tmem"));
    public static final VarHandle VH_GPU_SUPPORTS_SM120_BLOCK_SCALED_MMA =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("supports_sm120_block_scaled_mma"));
    public static final VarHandle VH_GPU_SUPPORTS_FP8_TENSORCORE =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("supports_fp8_tensorcore"));
    public static final VarHandle VH_GPU_SUPPORTS_NVFP4_HW =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("supports_nvfp4_hw"));
    public static final VarHandle VH_GPU_SUPPORTS_MXFP_HW =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("supports_mxfp_hw"));
    public static final VarHandle VH_GPU_REQUIRES_ARCH_A_SUFFIX =
            GPU_ARCH_PROFILE_INFO_LAYOUT.varHandle(PathElement.groupElement("requires_arch_a_suffix"));
    public static final long OFF_GPU_FAMILY =
            GPU_ARCH_PROFILE_INFO_LAYOUT.byteOffset(PathElement.groupElement("family"));
    public static final long OFF_GPU_PREFERRED_FA =
            GPU_ARCH_PROFILE_INFO_LAYOUT.byteOffset(PathElement.groupElement("preferred_fa"));

    /** {@code SynopNvrtcTargetInfo}: 124 bytes, align 4. */
    public static final StructLayout NVRTC_TARGET_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("requested_sm"),
            ValueLayout.JAVA_INT.withName("resolved_sm"),
            ValueLayout.JAVA_BYTE.withName("clamped_by_toolkit"),
            MemoryLayout.paddingLayout(3),
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("arch_flag"),
            MemoryLayout.sequenceLayout(48, ValueLayout.JAVA_BYTE).withName("effective_fa")
    );

    public static final VarHandle VH_NVRTC_REQUESTED_SM =
            NVRTC_TARGET_INFO_LAYOUT.varHandle(PathElement.groupElement("requested_sm"));
    public static final VarHandle VH_NVRTC_RESOLVED_SM =
            NVRTC_TARGET_INFO_LAYOUT.varHandle(PathElement.groupElement("resolved_sm"));
    public static final VarHandle VH_NVRTC_CLAMPED_BY_TOOLKIT =
            NVRTC_TARGET_INFO_LAYOUT.varHandle(PathElement.groupElement("clamped_by_toolkit"));
    public static final long OFF_NVRTC_ARCH_FLAG =
            NVRTC_TARGET_INFO_LAYOUT.byteOffset(PathElement.groupElement("arch_flag"));
    public static final long OFF_NVRTC_EFFECTIVE_FA =
            NVRTC_TARGET_INFO_LAYOUT.byteOffset(PathElement.groupElement("effective_fa"));

    /** {@code SynopCpuIsaInfo}: 72 bytes, align 4. */
    public static final StructLayout CPU_ISA_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("vector_width_bytes"),
            ValueLayout.JAVA_BYTE.withName("forced_by_env"),
            ValueLayout.JAVA_BYTE.withName("has_fma"),
            ValueLayout.JAVA_BYTE.withName("has_f16c"),
            MemoryLayout.paddingLayout(1),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("detected_isa"),
            MemoryLayout.sequenceLayout(32, ValueLayout.JAVA_BYTE).withName("active_isa")
    );

    public static final VarHandle VH_CPU_ISA_VECTOR_WIDTH_BYTES =
            CPU_ISA_INFO_LAYOUT.varHandle(PathElement.groupElement("vector_width_bytes"));
    public static final VarHandle VH_CPU_ISA_FORCED_BY_ENV =
            CPU_ISA_INFO_LAYOUT.varHandle(PathElement.groupElement("forced_by_env"));
    public static final VarHandle VH_CPU_ISA_HAS_FMA =
            CPU_ISA_INFO_LAYOUT.varHandle(PathElement.groupElement("has_fma"));
    public static final VarHandle VH_CPU_ISA_HAS_F16C =
            CPU_ISA_INFO_LAYOUT.varHandle(PathElement.groupElement("has_f16c"));
    public static final long OFF_CPU_ISA_DETECTED_ISA =
            CPU_ISA_INFO_LAYOUT.byteOffset(PathElement.groupElement("detected_isa"));
    public static final long OFF_CPU_ISA_ACTIVE_ISA =
            CPU_ISA_INFO_LAYOUT.byteOffset(PathElement.groupElement("active_isa"));

    /** {@code SynopForkEpochInfo}: 16 bytes, align 8. */
    public static final StructLayout FORK_EPOCH_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("generation"),
            ValueLayout.JAVA_INT.withName("pid"),
            ValueLayout.JAVA_BYTE.withName("is_valid_in_current_process"),
            MemoryLayout.paddingLayout(3)
    );

    public static final VarHandle VH_FORK_GENERATION =
            FORK_EPOCH_INFO_LAYOUT.varHandle(PathElement.groupElement("generation"));
    public static final VarHandle VH_FORK_PID =
            FORK_EPOCH_INFO_LAYOUT.varHandle(PathElement.groupElement("pid"));
    public static final VarHandle VH_FORK_IS_VALID =
            FORK_EPOCH_INFO_LAYOUT.varHandle(PathElement.groupElement("is_valid_in_current_process"));

    /** {@code SynopLaunchGridInfo}: 40 bytes, align 8. */
    public static final StructLayout LAUNCH_GRID_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("total_threads"),
            MemoryLayout.sequenceLayout(3, ValueLayout.JAVA_INT).withName("grid"),
            MemoryLayout.sequenceLayout(3, ValueLayout.JAVA_INT).withName("block"),
            ValueLayout.JAVA_INT.withName("shared_mem_bytes"),
            ValueLayout.JAVA_BYTE.withName("has_cluster"),
            ValueLayout.JAVA_BYTE.withName("has_total_threads"),
            MemoryLayout.paddingLayout(2)
    );

    public static final VarHandle VH_GRID_TOTAL_THREADS =
            LAUNCH_GRID_INFO_LAYOUT.varHandle(PathElement.groupElement("total_threads"));
    public static final VarHandle VH_GRID_ELEMENT =
            LAUNCH_GRID_INFO_LAYOUT.varHandle(
                    PathElement.groupElement("grid"), PathElement.sequenceElement());
    public static final VarHandle VH_BLOCK_ELEMENT =
            LAUNCH_GRID_INFO_LAYOUT.varHandle(
                    PathElement.groupElement("block"), PathElement.sequenceElement());
    public static final VarHandle VH_GRID_SHARED_MEM_BYTES =
            LAUNCH_GRID_INFO_LAYOUT.varHandle(PathElement.groupElement("shared_mem_bytes"));
    public static final VarHandle VH_GRID_HAS_CLUSTER =
            LAUNCH_GRID_INFO_LAYOUT.varHandle(PathElement.groupElement("has_cluster"));
    public static final VarHandle VH_GRID_HAS_TOTAL_THREADS =
            LAUNCH_GRID_INFO_LAYOUT.varHandle(PathElement.groupElement("has_total_threads"));

    /** {@code SynopDeviceInfo}: 320 bytes, align 8. */
    public static final StructLayout DEVICE_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("total_memory_bytes"),
            ValueLayout.JAVA_LONG.withName("vmm_granularity_bytes"),
            ValueLayout.JAVA_INT.withName("device_id"),
            ValueLayout.JAVA_INT.withName("compute_major"),
            ValueLayout.JAVA_INT.withName("compute_minor"),
            ValueLayout.JAVA_INT.withName("warp_size"),
            ValueLayout.JAVA_INT.withName("compute_unit_count"),
            ValueLayout.JAVA_INT.withName("shared_mem_per_block_bytes"),
            ValueLayout.JAVA_INT.withName("cache_line_bytes"),
            ValueLayout.JAVA_INT.withName("device_kind_code"),
            GPU_ARCH_PROFILE_INFO_LAYOUT.withName("arch_profile"),
            MemoryLayout.sequenceLayout(128, ValueLayout.JAVA_BYTE).withName("name"),
            MemoryLayout.sequenceLayout(24, ValueLayout.JAVA_BYTE).withName("kind")
    );

    public static final VarHandle VH_DEV_TOTAL_MEMORY_BYTES =
            DEVICE_INFO_LAYOUT.varHandle(PathElement.groupElement("total_memory_bytes"));
    public static final VarHandle VH_DEV_VMM_GRANULARITY_BYTES =
            DEVICE_INFO_LAYOUT.varHandle(PathElement.groupElement("vmm_granularity_bytes"));
    public static final VarHandle VH_DEV_DEVICE_ID =
            DEVICE_INFO_LAYOUT.varHandle(PathElement.groupElement("device_id"));
    public static final VarHandle VH_DEV_COMPUTE_MAJOR =
            DEVICE_INFO_LAYOUT.varHandle(PathElement.groupElement("compute_major"));
    public static final VarHandle VH_DEV_COMPUTE_MINOR =
            DEVICE_INFO_LAYOUT.varHandle(PathElement.groupElement("compute_minor"));
    public static final VarHandle VH_DEV_WARP_SIZE =
            DEVICE_INFO_LAYOUT.varHandle(PathElement.groupElement("warp_size"));
    public static final VarHandle VH_DEV_COMPUTE_UNIT_COUNT =
            DEVICE_INFO_LAYOUT.varHandle(PathElement.groupElement("compute_unit_count"));
    public static final VarHandle VH_DEV_SHARED_MEM_PER_BLOCK_BYTES =
            DEVICE_INFO_LAYOUT.varHandle(PathElement.groupElement("shared_mem_per_block_bytes"));
    public static final VarHandle VH_DEV_CACHE_LINE_BYTES =
            DEVICE_INFO_LAYOUT.varHandle(PathElement.groupElement("cache_line_bytes"));
    public static final VarHandle VH_DEV_DEVICE_KIND_CODE =
            DEVICE_INFO_LAYOUT.varHandle(PathElement.groupElement("device_kind_code"));
    public static final long OFF_DEV_ARCH_PROFILE =
            DEVICE_INFO_LAYOUT.byteOffset(PathElement.groupElement("arch_profile"));
    public static final long OFF_DEV_NAME =
            DEVICE_INFO_LAYOUT.byteOffset(PathElement.groupElement("name"));
    public static final long OFF_DEV_KIND =
            DEVICE_INFO_LAYOUT.byteOffset(PathElement.groupElement("kind"));

    /** {@code SynopSlabProbeInfo}: 88 bytes, align 8. */
    public static final StructLayout SLAB_PROBE_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("byte_len"),
            ValueLayout.JAVA_LONG.withName("cache_hits"),
            ValueLayout.JAVA_LONG.withName("os_mmaps"),
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("backing")
    );

    public static final VarHandle VH_SLAB_BYTE_LEN =
            SLAB_PROBE_INFO_LAYOUT.varHandle(PathElement.groupElement("byte_len"));
    public static final VarHandle VH_SLAB_CACHE_HITS =
            SLAB_PROBE_INFO_LAYOUT.varHandle(PathElement.groupElement("cache_hits"));
    public static final VarHandle VH_SLAB_OS_MMAPS =
            SLAB_PROBE_INFO_LAYOUT.varHandle(PathElement.groupElement("os_mmaps"));
    public static final long OFF_SLAB_BACKING =
            SLAB_PROBE_INFO_LAYOUT.byteOffset(PathElement.groupElement("backing"));

    /** {@code SynopWxCodeBufferInfo}: 12 bytes, align 4. */
    public static final StructLayout WX_CODE_BUFFER_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("code_len"),
            ValueLayout.JAVA_INT.withName("mapped_len"),
            ValueLayout.JAVA_BYTE.withName("is_sealed_exec"),
            MemoryLayout.paddingLayout(3)
    );

    public static final VarHandle VH_WX_CODE_LEN =
            WX_CODE_BUFFER_INFO_LAYOUT.varHandle(PathElement.groupElement("code_len"));
    public static final VarHandle VH_WX_MAPPED_LEN =
            WX_CODE_BUFFER_INFO_LAYOUT.varHandle(PathElement.groupElement("mapped_len"));
    public static final VarHandle VH_WX_IS_SEALED_EXEC =
            WX_CODE_BUFFER_INFO_LAYOUT.varHandle(PathElement.groupElement("is_sealed_exec"));

    /** {@code SynopPjrtBufferTypes}: 16 bytes, align 4. */
    public static final StructLayout PJRT_BUFFER_TYPES_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("f32"),
            ValueLayout.JAVA_INT.withName("f16"),
            ValueLayout.JAVA_INT.withName("bf16"),
            ValueLayout.JAVA_INT.withName("u8")
    );

    public static final VarHandle VH_PJRT_F32 =
            PJRT_BUFFER_TYPES_LAYOUT.varHandle(PathElement.groupElement("f32"));
    public static final VarHandle VH_PJRT_F16 =
            PJRT_BUFFER_TYPES_LAYOUT.varHandle(PathElement.groupElement("f16"));
    public static final VarHandle VH_PJRT_BF16 =
            PJRT_BUFFER_TYPES_LAYOUT.varHandle(PathElement.groupElement("bf16"));
    public static final VarHandle VH_PJRT_U8 =
            PJRT_BUFFER_TYPES_LAYOUT.varHandle(PathElement.groupElement("u8"));

    /** {@code SynopHalAbiCatalog}: 56 bytes, align 4. */
    public static final StructLayout HAL_ABI_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("pjrt_buffer_type_f32"),
            ValueLayout.JAVA_INT.withName("pjrt_buffer_type_f16"),
            ValueLayout.JAVA_INT.withName("pjrt_buffer_type_bf16"),
            ValueLayout.JAVA_INT.withName("pjrt_buffer_type_u8"),
            ValueLayout.JAVA_INT.withName("pjrt_host_semantics_immutable"),
            ValueLayout.JAVA_INT.withName("cuda_vtable_bytes"),
            ValueLayout.JAVA_INT.withName("cublaslt_vtable_bytes"),
            ValueLayout.JAVA_INT.withName("cufft_vtable_bytes"),
            ValueLayout.JAVA_INT.withName("hip_vtable_bytes"),
            ValueLayout.JAVA_INT.withName("metal_vtable_bytes"),
            ValueLayout.JAVA_INT.withName("vulkan_vtable_bytes"),
            ValueLayout.JAVA_INT.withName("pjrt_vtable_bytes"),
            ValueLayout.JAVA_INT.withName("simd_vtable_bytes"),
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count")
    );

    public static final VarHandle VH_CAT_PJRT_F32 =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pjrt_buffer_type_f32"));
    public static final VarHandle VH_CAT_PJRT_F16 =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pjrt_buffer_type_f16"));
    public static final VarHandle VH_CAT_PJRT_BF16 =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pjrt_buffer_type_bf16"));
    public static final VarHandle VH_CAT_PJRT_U8 =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pjrt_buffer_type_u8"));
    public static final VarHandle VH_CAT_PJRT_HOST_SEMANTICS_IMMUTABLE =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pjrt_host_semantics_immutable"));
    public static final VarHandle VH_CAT_CUDA_VTABLE_BYTES =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("cuda_vtable_bytes"));
    public static final VarHandle VH_CAT_CUBLASLT_VTABLE_BYTES =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("cublaslt_vtable_bytes"));
    public static final VarHandle VH_CAT_CUFFT_VTABLE_BYTES =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("cufft_vtable_bytes"));
    public static final VarHandle VH_CAT_HIP_VTABLE_BYTES =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("hip_vtable_bytes"));
    public static final VarHandle VH_CAT_METAL_VTABLE_BYTES =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("metal_vtable_bytes"));
    public static final VarHandle VH_CAT_VULKAN_VTABLE_BYTES =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("vulkan_vtable_bytes"));
    public static final VarHandle VH_CAT_PJRT_VTABLE_BYTES =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pjrt_vtable_bytes"));
    public static final VarHandle VH_CAT_SIMD_VTABLE_BYTES =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("simd_vtable_bytes"));
    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            HAL_ABI_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));

    // =========================================================================
    // 1. GPU Architecture Profile & NVRTC Target Resolver (4 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_HAL_GPU_PROFILE_FROM_SM = SynopNativeLib.downcall(
            "synop_hal_gpu_profile_from_sm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_GPU_PROFILE_CPU_DEFAULT = SynopNativeLib.downcall(
            "synop_hal_gpu_profile_cpu_default",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_GPU_PROFILE_SUPPORTS_FA = SynopNativeLib.downcall(
            "synop_hal_gpu_profile_supports_fa",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_RESOLVE_NVRTC_TARGET = SynopNativeLib.downcall(
            "synop_hal_resolve_nvrtc_target",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 2. CPU ISA Capability Probe & OS PAL / CSPRNG / Path Firewall / Fork Epoch (7 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_HAL_PROBE_CPU_ISA = SynopNativeLib.downcall(
            "synop_hal_probe_cpu_isa",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_THP_THRESHOLD_BYTES = SynopNativeLib.downcall(
            "synop_hal_thp_threshold_bytes",
            FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_HAL_OS_PAGE_SIZE = SynopNativeLib.downcall(
            "synop_hal_os_page_size",
            FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_HAL_CSPRNG_U64 = SynopNativeLib.downcall(
            "synop_hal_csprng_u64",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_CSPRNG_BYTES = SynopNativeLib.downcall(
            "synop_hal_csprng_bytes",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_HAL_JOIN_CONFINED_PATH = SynopNativeLib.downcall(
            "synop_hal_join_confined_path",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_FORK_EPOCH_STAMP = SynopNativeLib.downcall(
            "synop_hal_fork_epoch_stamp",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    // =========================================================================
    // 3. Launch Grid Validation (2 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_HAL_VALIDATE_LAUNCH_GRID = SynopNativeLib.downcall(
            "synop_hal_validate_launch_grid",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_VALIDATE_LAUNCH_GRID_WITH_CLUSTER = SynopNativeLib.downcall(
            "synop_hal_validate_launch_grid_with_cluster",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_SHORT,
                    ValueLayout.JAVA_SHORT,
                    ValueLayout.JAVA_SHORT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 4. Device Enumeration, Capabilities & Registry (6 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_HAL_CPU_DEVICE_INFO = SynopNativeLib.downcall(
            "synop_hal_cpu_device_info",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_CPU_DEVICE_INFO_AT = SynopNativeLib.downcall(
            "synop_hal_cpu_device_info_at",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_CPU_SUPPORTS_NATIVE_DTYPE = SynopNativeLib.downcall(
            "synop_hal_cpu_supports_native_dtype",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_CPU_SUPPORTS_TENSOR_CORE = SynopNativeLib.downcall(
            "synop_hal_cpu_supports_tensor_core",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_ENUMERATE_DEVICES = SynopNativeLib.downcall(
            "synop_hal_enumerate_devices",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_REGISTRY_DEVICE_COUNT = SynopNativeLib.downcall(
            "synop_hal_registry_device_count",
            FunctionDescriptor.of(ValueLayout.JAVA_INT));

    // =========================================================================
    // 5. BLIS GEMM F32 & MXCSR DenormalGuard (2 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_HAL_BLIS_GEMM_F32 = SynopNativeLib.downcall(
            "synop_hal_blis_gemm_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_HAL_VERIFY_DENORMAL_GUARD = SynopNativeLib.downcall(
            "synop_hal_verify_denormal_guard",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    // =========================================================================
    // 6. Opaque 8B RAII Work-Stealing Deque (7 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_HAL_WORK_STEALING_DEQUE_NEW = SynopNativeLib.downcall(
            "synop_hal_work_stealing_deque_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_WORK_STEALING_DEQUE_FREE = SynopNativeLib.downcall(
            "synop_hal_work_stealing_deque_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_WORK_STEALING_DEQUE_PUSH_LOCAL = SynopNativeLib.downcall(
            "synop_hal_work_stealing_deque_push_local",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_HAL_WORK_STEALING_DEQUE_POP_LOCAL = SynopNativeLib.downcall(
            "synop_hal_work_stealing_deque_pop_local",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_WORK_STEALING_DEQUE_STEAL = SynopNativeLib.downcall(
            "synop_hal_work_stealing_deque_steal",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_WORK_STEALING_DEQUE_LEN = SynopNativeLib.downcall(
            "synop_hal_work_stealing_deque_len",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_WORK_STEALING_DEQUE_IS_EMPTY = SynopNativeLib.downcall(
            "synop_hal_work_stealing_deque_is_empty",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    // =========================================================================
    // 7. Opaque 8B RAII NUMA Slab Allocator (6 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_HAL_NUMA_SLAB_ALLOCATOR_NEW = SynopNativeLib.downcall(
            "synop_hal_numa_slab_allocator_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_SHORT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_NUMA_SLAB_ALLOCATOR_FREE = SynopNativeLib.downcall(
            "synop_hal_numa_slab_allocator_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_NUMA_SLAB_ALLOCATOR_NUMA_NODE = SynopNativeLib.downcall(
            "synop_hal_numa_slab_allocator_numa_node",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_NUMA_SLAB_ALLOCATOR_CACHE_HITS = SynopNativeLib.downcall(
            "synop_hal_numa_slab_allocator_cache_hits",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_NUMA_SLAB_ALLOCATOR_OS_MMAPS = SynopNativeLib.downcall(
            "synop_hal_numa_slab_allocator_os_mmaps",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_NUMA_SLAB_ALLOCATOR_PROBE_ALLOCATE = SynopNativeLib.downcall(
            "synop_hal_numa_slab_allocator_probe_allocate",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 8. W^X Code Buffer Probe, PJRT Buffer Types, DeviceAddr & Full 149-Symbol Catalog (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_HAL_PROBE_WX_CODE_BUFFER = SynopNativeLib.downcall(
            "synop_hal_probe_wx_code_buffer",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_PROBE_WX_CODE_BUFFER_BYTES = SynopNativeLib.downcall(
            "synop_hal_probe_wx_code_buffer_bytes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_PJRT_BUFFER_TYPES = SynopNativeLib.downcall(
            "synop_hal_pjrt_buffer_types",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_HAL_IS_VALID_DEVICE_ADDR = SynopNativeLib.downcall(
            "synop_hal_is_valid_device_addr",
            FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_HAL_ABI_CATALOG = SynopNativeLib.downcall(
            "synop_hal_abi_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    // =========================================================================
    // Fixed-Width NUL-Terminated C String Helper
    // =========================================================================

    /**
     * Reads a NUL-terminated UTF-8 string from a fixed-capacity byte array inside a POD struct.
     */
    public static String readFixedCString(MemorySegment segment, long offset, long maxBytes) {
        long len = 0L;
        while (len < maxBytes && segment.get(ValueLayout.JAVA_BYTE, offset + len) != 0) {
            len++;
        }
        if (len == 0L) {
            return "";
        }
        byte[] bytes = segment.asSlice(offset, len).toArray(ValueLayout.JAVA_BYTE);
        return new String(bytes, StandardCharsets.UTF_8);
    }
}
