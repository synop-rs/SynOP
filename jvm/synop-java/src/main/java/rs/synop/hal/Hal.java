package rs.synop.hal;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeHal;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Idiomatic Java 23 wrapper covering 100% of SynOP Layer 0 HAL ({@code synop_c_hal.h}, 39 symbols).
 */
public final class Hal {
    private Hal() {}

    // =========================================================================
    // 1. GPU Architecture Profile & NVRTC Target Resolver
    // =========================================================================

    public static SynopResult<GpuArchProfileInfo> gpuProfileFromSm(int major, int minor) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.GPU_ARCH_PROFILE_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_GPU_PROFILE_FROM_SM.invokeExact(major, minor, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(decodeGpuArchProfile(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<GpuArchProfileInfo> gpuProfileCpuDefault() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.GPU_ARCH_PROFILE_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_GPU_PROFILE_CPU_DEFAULT.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(decodeGpuArchProfile(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Boolean> gpuProfileSupportsFa(int major, int minor, String faVersion) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment faSeg = faVersion == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(faVersion, StandardCharsets.UTF_8);
            MemorySegment outBool = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeHal.SYNOP_HAL_GPU_PROFILE_SUPPORTS_FA.invokeExact(
                    major, minor, faSeg, outBool);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBool.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<NvrtcTargetInfo> resolveNvrtcTarget(
            int major,
            int minor,
            int toolkitMajor,
            int toolkitMinor) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.NVRTC_TARGET_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_RESOLVE_NVRTC_TARGET.invokeExact(
                    major, minor, toolkitMajor, toolkitMinor, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NvrtcTargetInfo(
                    (int) NativeHal.VH_NVRTC_REQUESTED_SM.get(out, 0L),
                    (int) NativeHal.VH_NVRTC_RESOLVED_SM.get(out, 0L),
                    ((byte) NativeHal.VH_NVRTC_CLAMPED_BY_TOOLKIT.get(out, 0L)) != 0,
                    NativeHal.readFixedCString(out, NativeHal.OFF_NVRTC_ARCH_FLAG, 64L),
                    NativeHal.readFixedCString(out, NativeHal.OFF_NVRTC_EFFECTIVE_FA, 48L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 2. CPU ISA Capability Probe & OS PAL / CSPRNG / Path Firewall / Fork Epoch
    // =========================================================================

    public static SynopResult<CpuIsaInfo> probeCpuIsa() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.CPU_ISA_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_PROBE_CPU_ISA.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CpuIsaInfo(
                    (int) NativeHal.VH_CPU_ISA_VECTOR_WIDTH_BYTES.get(out, 0L),
                    ((byte) NativeHal.VH_CPU_ISA_FORCED_BY_ENV.get(out, 0L)) != 0,
                    ((byte) NativeHal.VH_CPU_ISA_HAS_FMA.get(out, 0L)) != 0,
                    ((byte) NativeHal.VH_CPU_ISA_HAS_F16C.get(out, 0L)) != 0,
                    NativeHal.readFixedCString(out, NativeHal.OFF_CPU_ISA_DETECTED_ISA, 32L),
                    NativeHal.readFixedCString(out, NativeHal.OFF_CPU_ISA_ACTIVE_ISA, 32L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static long thpThresholdBytes() {
        try {
            return (long) NativeHal.SYNOP_HAL_THP_THRESHOLD_BYTES.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static long osPageSize() {
        try {
            return (long) NativeHal.SYNOP_HAL_OS_PAGE_SIZE.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Long> csprngU64() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeHal.SYNOP_HAL_CSPRNG_U64.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<byte[]> csprngBytes(int length) {
        if (length < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "length must be non-negative: " + length);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment buf = arena.allocate(length);
            int status = (int) NativeHal.SYNOP_HAL_CSPRNG_BYTES.invokeExact(buf, (long) length);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.toArray(ValueLayout.JAVA_BYTE));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<String> joinConfinedPath(String baseDir, String relEntry) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment baseSeg = baseDir == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(baseDir, StandardCharsets.UTF_8);
            MemorySegment relSeg = relEntry == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(relEntry, StandardCharsets.UTF_8);
            long cap = 512L;
            MemorySegment outBuf = arena.allocate(cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeHal.SYNOP_HAL_JOIN_CONFINED_PATH.invokeExact(
                    baseSeg, relSeg, outBuf, cap, outLen);
            long neededLen = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && neededLen + 1L > cap) {
                cap = neededLen + 1L;
                outBuf = arena.allocate(cap);
                status = (int) NativeHal.SYNOP_HAL_JOIN_CONFINED_PATH.invokeExact(
                        baseSeg, relSeg, outBuf, cap, outLen);
                neededLen = outLen.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            byte[] bytes = outBuf.asSlice(0L, neededLen).toArray(ValueLayout.JAVA_BYTE);
            return SynopResult.ok(new String(bytes, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ForkEpochInfo> forkEpochStamp() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.FORK_EPOCH_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_FORK_EPOCH_STAMP.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ForkEpochInfo(
                    (long) NativeHal.VH_FORK_GENERATION.get(out, 0L),
                    (int) NativeHal.VH_FORK_PID.get(out, 0L),
                    ((byte) NativeHal.VH_FORK_IS_VALID.get(out, 0L)) != 0));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 3. Launch Grid Validation
    // =========================================================================

    public static SynopResult<LaunchGridInfo> validateLaunchGrid(
            int gx,
            int gy,
            int gz,
            int bx,
            int by,
            int bz,
            int sharedMemBytes) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.LAUNCH_GRID_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_VALIDATE_LAUNCH_GRID.invokeExact(
                    gx, gy, gz, bx, by, bz, sharedMemBytes, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(decodeLaunchGrid(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LaunchGridInfo> validateLaunchGridWithCluster(
            int gx,
            int gy,
            int gz,
            int bx,
            int by,
            int bz,
            int cx,
            int cy,
            int cz,
            int sharedMemBytes) {
        if (cx < 0 || cx > 0xFFFF || cy < 0 || cy > 0xFFFF || cz < 0 || cz > 0xFFFF) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "cluster dimensions must be in [0, 65535]");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.LAUNCH_GRID_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_VALIDATE_LAUNCH_GRID_WITH_CLUSTER.invokeExact(
                    gx, gy, gz, bx, by, bz, (short) cx, (short) cy, (short) cz, sharedMemBytes, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(decodeLaunchGrid(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 4. Device Enumeration, Capabilities & Registry
    // =========================================================================

    public static SynopResult<DeviceInfo> cpuDeviceInfo() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.DEVICE_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_CPU_DEVICE_INFO.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(decodeDeviceInfo(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<DeviceInfo> cpuDeviceInfoAt(int ordinal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.DEVICE_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_CPU_DEVICE_INFO_AT.invokeExact(ordinal, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(decodeDeviceInfo(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Boolean> cpuSupportsNativeDtype(String dtype) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dtypeSeg = dtype == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(dtype, StandardCharsets.UTF_8);
            MemorySegment outBool = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeHal.SYNOP_HAL_CPU_SUPPORTS_NATIVE_DTYPE.invokeExact(
                    dtypeSeg, outBool);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBool.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Boolean> cpuSupportsTensorCore(String dtype) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dtypeSeg = dtype == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(dtype, StandardCharsets.UTF_8);
            MemorySegment outBool = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeHal.SYNOP_HAL_CPU_SUPPORTS_TENSOR_CORE.invokeExact(
                    dtypeSeg, outBool);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBool.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<List<DeviceInfo>> enumerateDevices() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int countStatus = (int) NativeHal.SYNOP_HAL_ENUMERATE_DEVICES.invokeExact(
                    MemorySegment.NULL, 0L, outCount);
            if (countStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(countStatus);
            }
            long count = outCount.get(ValueLayout.JAVA_LONG, 0L);
            if (count == 0L) {
                return SynopResult.ok(List.of());
            }
            if (count > Integer.MAX_VALUE) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "device count overflow: " + count);
            }
            MemorySegment buf = arena.allocate(NativeHal.DEVICE_INFO_LAYOUT, count);
            int fillStatus = (int) NativeHal.SYNOP_HAL_ENUMERATE_DEVICES.invokeExact(
                    buf, count, outCount);
            if (fillStatus != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(fillStatus);
            }
            long actual = Math.min(count, outCount.get(ValueLayout.JAVA_LONG, 0L));
            long stride = NativeHal.DEVICE_INFO_LAYOUT.byteSize();
            List<DeviceInfo> result = new ArrayList<>((int) actual);
            for (long i = 0L; i < actual; i++) {
                result.add(decodeDeviceInfo(buf.asSlice(i * stride, stride)));
            }
            return SynopResult.ok(List.copyOf(result));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static int registryDeviceCount() {
        try {
            return (int) NativeHal.SYNOP_HAL_REGISTRY_DEVICE_COUNT.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 5. BLIS GEMM F32 & MXCSR DenormalGuard
    // =========================================================================

    /**
     * Multi-core BLIS 6x16 F32 GEMM: {@code C_out = alpha * A * B + beta * C}
     * where {@code A} is {@code [m, k]}, {@code B} is {@code [k, n]}, and {@code C} is {@code [m, n]}.
     */
    public static SynopResult<float[]> blisGemmF32(
            long m,
            long n,
            long k,
            float alpha,
            float[] a,
            float[] b,
            float beta,
            float[] c) {
        if (m < 0L || n < 0L || k < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "GEMM dimensions must be non-negative");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment aSeg = a == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, a);
            long aLen = a == null ? 1L : a.length;
            MemorySegment bSeg = b == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, b);
            long bLen = b == null ? 1L : b.length;
            MemorySegment cSeg = c == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, c);
            long cLen = c == null ? 1L : c.length;
            int status = (int) NativeHal.SYNOP_HAL_BLIS_GEMM_F32.invokeExact(
                    m, n, k, alpha, aSeg, aLen, bSeg, bLen, beta, cSeg, cLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(cSeg.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Boolean> verifyDenormalGuard() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outOk = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeHal.SYNOP_HAL_VERIFY_DENORMAL_GUARD.invokeExact(outOk);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outOk.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 6 & 7. RAII Handle Factories (WorkStealingDeque & NumaSlabAllocator)
    // =========================================================================

    public static SynopResult<WorkStealingDeque> newWorkStealingDeque(long capacity) {
        return WorkStealingDeque.create(capacity);
    }

    public static SynopResult<NumaSlabAllocator> newNumaSlabAllocator(int numaNode) {
        return NumaSlabAllocator.create(numaNode);
    }

    // =========================================================================
    // 8. W^X Code Buffer Probe, PJRT Buffer Types, DeviceAddr & Full 149-Symbol Catalog
    // =========================================================================

    public static SynopResult<WxCodeBufferInfo> probeWxCodeBuffer() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.WX_CODE_BUFFER_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_PROBE_WX_CODE_BUFFER.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(decodeWxCodeBuffer(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<WxCodeBufferInfo> probeWxCodeBufferBytes(byte[] code) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment codeSeg = code == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_BYTE, code);
            long codeLen = code == null ? 1L : code.length;
            MemorySegment out = arena.allocate(NativeHal.WX_CODE_BUFFER_INFO_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_PROBE_WX_CODE_BUFFER_BYTES.invokeExact(
                    codeSeg, codeLen, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(decodeWxCodeBuffer(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<PjrtBufferTypes> pjrtBufferTypes() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.PJRT_BUFFER_TYPES_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_PJRT_BUFFER_TYPES.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PjrtBufferTypes(
                    (int) NativeHal.VH_PJRT_F32.get(out, 0L),
                    (int) NativeHal.VH_PJRT_F16.get(out, 0L),
                    (int) NativeHal.VH_PJRT_BF16.get(out, 0L),
                    (int) NativeHal.VH_PJRT_U8.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static boolean isValidDeviceAddr(long addr) {
        try {
            return (boolean) NativeHal.SYNOP_HAL_IS_VALID_DEVICE_ADDR.invokeExact(addr);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<HalAbiCatalog> abiCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeHal.HAL_ABI_CATALOG_LAYOUT);
            int status = (int) NativeHal.SYNOP_HAL_ABI_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new HalAbiCatalog(
                    (int) NativeHal.VH_CAT_PJRT_F32.get(out, 0L),
                    (int) NativeHal.VH_CAT_PJRT_F16.get(out, 0L),
                    (int) NativeHal.VH_CAT_PJRT_BF16.get(out, 0L),
                    (int) NativeHal.VH_CAT_PJRT_U8.get(out, 0L),
                    (int) NativeHal.VH_CAT_PJRT_HOST_SEMANTICS_IMMUTABLE.get(out, 0L),
                    (int) NativeHal.VH_CAT_CUDA_VTABLE_BYTES.get(out, 0L),
                    (int) NativeHal.VH_CAT_CUBLASLT_VTABLE_BYTES.get(out, 0L),
                    (int) NativeHal.VH_CAT_CUFFT_VTABLE_BYTES.get(out, 0L),
                    (int) NativeHal.VH_CAT_HIP_VTABLE_BYTES.get(out, 0L),
                    (int) NativeHal.VH_CAT_METAL_VTABLE_BYTES.get(out, 0L),
                    (int) NativeHal.VH_CAT_VULKAN_VTABLE_BYTES.get(out, 0L),
                    (int) NativeHal.VH_CAT_PJRT_VTABLE_BYTES.get(out, 0L),
                    (int) NativeHal.VH_CAT_SIMD_VTABLE_BYTES.get(out, 0L),
                    (int) NativeHal.VH_CAT_PUB_USE_SYMBOL_COUNT.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Internal POD Decoders
    // =========================================================================

    private static GpuArchProfileInfo decodeGpuArchProfile(MemorySegment seg) {
        return new GpuArchProfileInfo(
                (int) NativeHal.VH_GPU_SM_ARCH.get(seg, 0L),
                (int) NativeHal.VH_GPU_MAX_SMEM_PER_SM_BYTES.get(seg, 0L),
                (int) NativeHal.VH_GPU_TMEM_BYTES_PER_SM.get(seg, 0L),
                ((byte) NativeHal.VH_GPU_SUPPORTS_BF16.get(seg, 0L)) != 0,
                ((byte) NativeHal.VH_GPU_SUPPORTS_CP_ASYNC.get(seg, 0L)) != 0,
                ((byte) NativeHal.VH_GPU_SUPPORTS_TMA.get(seg, 0L)) != 0,
                ((byte) NativeHal.VH_GPU_SUPPORTS_CTA_CLUSTERS.get(seg, 0L)) != 0,
                ((byte) NativeHal.VH_GPU_SUPPORTS_WGMMA.get(seg, 0L)) != 0,
                ((byte) NativeHal.VH_GPU_SUPPORTS_TCGEN05_TMEM.get(seg, 0L)) != 0,
                ((byte) NativeHal.VH_GPU_SUPPORTS_SM120_BLOCK_SCALED_MMA.get(seg, 0L)) != 0,
                ((byte) NativeHal.VH_GPU_SUPPORTS_FP8_TENSORCORE.get(seg, 0L)) != 0,
                ((byte) NativeHal.VH_GPU_SUPPORTS_NVFP4_HW.get(seg, 0L)) != 0,
                ((byte) NativeHal.VH_GPU_SUPPORTS_MXFP_HW.get(seg, 0L)) != 0,
                ((byte) NativeHal.VH_GPU_REQUIRES_ARCH_A_SUFFIX.get(seg, 0L)) != 0,
                NativeHal.readFixedCString(seg, NativeHal.OFF_GPU_FAMILY, 48L),
                NativeHal.readFixedCString(seg, NativeHal.OFF_GPU_PREFERRED_FA, 48L));
    }

    private static LaunchGridInfo decodeLaunchGrid(MemorySegment seg) {
        return new LaunchGridInfo(
                (long) NativeHal.VH_GRID_TOTAL_THREADS.get(seg, 0L),
                (int) NativeHal.VH_GRID_ELEMENT.get(seg, 0L, 0L),
                (int) NativeHal.VH_GRID_ELEMENT.get(seg, 0L, 1L),
                (int) NativeHal.VH_GRID_ELEMENT.get(seg, 0L, 2L),
                (int) NativeHal.VH_BLOCK_ELEMENT.get(seg, 0L, 0L),
                (int) NativeHal.VH_BLOCK_ELEMENT.get(seg, 0L, 1L),
                (int) NativeHal.VH_BLOCK_ELEMENT.get(seg, 0L, 2L),
                (int) NativeHal.VH_GRID_SHARED_MEM_BYTES.get(seg, 0L),
                ((byte) NativeHal.VH_GRID_HAS_CLUSTER.get(seg, 0L)) != 0,
                ((byte) NativeHal.VH_GRID_HAS_TOTAL_THREADS.get(seg, 0L)) != 0);
    }

    private static DeviceInfo decodeDeviceInfo(MemorySegment seg) {
        MemorySegment profileSlice = seg.asSlice(
                NativeHal.OFF_DEV_ARCH_PROFILE,
                NativeHal.GPU_ARCH_PROFILE_INFO_LAYOUT.byteSize());
        return new DeviceInfo(
                (long) NativeHal.VH_DEV_TOTAL_MEMORY_BYTES.get(seg, 0L),
                (long) NativeHal.VH_DEV_VMM_GRANULARITY_BYTES.get(seg, 0L),
                (int) NativeHal.VH_DEV_DEVICE_ID.get(seg, 0L),
                (int) NativeHal.VH_DEV_COMPUTE_MAJOR.get(seg, 0L),
                (int) NativeHal.VH_DEV_COMPUTE_MINOR.get(seg, 0L),
                (int) NativeHal.VH_DEV_WARP_SIZE.get(seg, 0L),
                (int) NativeHal.VH_DEV_COMPUTE_UNIT_COUNT.get(seg, 0L),
                (int) NativeHal.VH_DEV_SHARED_MEM_PER_BLOCK_BYTES.get(seg, 0L),
                (int) NativeHal.VH_DEV_CACHE_LINE_BYTES.get(seg, 0L),
                (int) NativeHal.VH_DEV_DEVICE_KIND_CODE.get(seg, 0L),
                decodeGpuArchProfile(profileSlice),
                NativeHal.readFixedCString(seg, NativeHal.OFF_DEV_NAME, 128L),
                NativeHal.readFixedCString(seg, NativeHal.OFF_DEV_KIND, 24L));
    }

    private static WxCodeBufferInfo decodeWxCodeBuffer(MemorySegment seg) {
        return new WxCodeBufferInfo(
                (int) NativeHal.VH_WX_CODE_LEN.get(seg, 0L),
                (int) NativeHal.VH_WX_MAPPED_LEN.get(seg, 0L),
                ((byte) NativeHal.VH_WX_IS_SEALED_EXEC.get(seg, 0L)) != 0);
    }
}
