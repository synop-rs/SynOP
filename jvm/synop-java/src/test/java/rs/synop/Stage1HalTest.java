package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.OptionalLong;
import org.junit.jupiter.api.Test;
import rs.synop.hal.CpuIsaInfo;
import rs.synop.hal.DeviceInfo;
import rs.synop.hal.ForkEpochInfo;
import rs.synop.hal.GpuArchProfileInfo;
import rs.synop.hal.Hal;
import rs.synop.hal.HalAbiCatalog;
import rs.synop.hal.LaunchGridInfo;
import rs.synop.hal.NumaSlabAllocator;
import rs.synop.hal.NvrtcTargetInfo;
import rs.synop.hal.PjrtBufferTypes;
import rs.synop.hal.SlabProbeInfo;
import rs.synop.hal.WorkStealingDeque;
import rs.synop.hal.WxCodeBufferInfo;
import rs.synop.nativeabi.NativeHal;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

final class Stage1HalTest {

    @Test
    void allTenPodStructLayoutsMatchC99StaticAssertsByteForByte() {
        assertEquals(120L, NativeHal.GPU_ARCH_PROFILE_INFO_LAYOUT.byteSize());
        assertEquals(124L, NativeHal.NVRTC_TARGET_INFO_LAYOUT.byteSize());
        assertEquals(72L, NativeHal.CPU_ISA_INFO_LAYOUT.byteSize());
        assertEquals(16L, NativeHal.FORK_EPOCH_INFO_LAYOUT.byteSize());
        assertEquals(40L, NativeHal.LAUNCH_GRID_INFO_LAYOUT.byteSize());
        assertEquals(320L, NativeHal.DEVICE_INFO_LAYOUT.byteSize());
        assertEquals(88L, NativeHal.SLAB_PROBE_INFO_LAYOUT.byteSize());
        assertEquals(12L, NativeHal.WX_CODE_BUFFER_INFO_LAYOUT.byteSize());
        assertEquals(16L, NativeHal.PJRT_BUFFER_TYPES_LAYOUT.byteSize());
        assertEquals(56L, NativeHal.HAL_ABI_CATALOG_LAYOUT.byteSize());
    }

    @Test
    void gpuArchProfilesAndNvrtcTargetResolverAcrossSm70ToSm120() {
        GpuArchProfileInfo sm70 = Hal.gpuProfileFromSm(7, 0).unwrap();
        assertEquals(70, sm70.smArch());
        assertFalse(sm70.supportsBf16());
        assertFalse(sm70.supportsTma());
        assertFalse(sm70.family().isBlank());
        assertFalse(sm70.preferredFa().isBlank());

        GpuArchProfileInfo sm80 = Hal.gpuProfileFromSm(8, 0).unwrap();
        assertEquals(80, sm80.smArch());
        assertTrue(sm80.supportsBf16());
        assertTrue(sm80.supportsCpAsync());
        assertFalse(sm80.supportsTma());
        assertFalse(sm80.supportsWgmma());

        GpuArchProfileInfo sm90 = Hal.gpuProfileFromSm(9, 0).unwrap();
        assertEquals(90, sm90.smArch());
        assertTrue(sm90.supportsBf16());
        assertTrue(sm90.supportsTma());
        assertTrue(sm90.supportsCtaClusters());
        assertTrue(sm90.supportsWgmma());
        assertFalse(sm90.supportsTcgen05Tmem());
        assertTrue(sm90.supportsFp8Tensorcore());
        assertEquals(228 * 1024, sm90.maxSmemPerSmBytes());
        assertTrue(sm90.requiresArchASuffix());

        GpuArchProfileInfo sm100 = Hal.gpuProfileFromSm(10, 0).unwrap();
        assertEquals(100, sm100.smArch());
        assertTrue(sm100.supportsTma());
        assertTrue(sm100.supportsCtaClusters());
        assertFalse(sm100.supportsWgmma());
        assertTrue(sm100.supportsTcgen05Tmem());
        assertEquals(256 * 1024, sm100.tmemBytesPerSm());
        assertTrue(sm100.supportsNvfp4Hw());
        assertTrue(sm100.supportsMxfpHw());

        GpuArchProfileInfo sm120 = Hal.gpuProfileFromSm(12, 0).unwrap();
        assertEquals(120, sm120.smArch());
        assertTrue(sm120.supportsTma());
        assertFalse(sm120.supportsCtaClusters());
        assertFalse(sm120.supportsWgmma());
        assertFalse(sm120.supportsTcgen05Tmem());
        assertTrue(sm120.supportsSm120BlockScaledMma());
        assertEquals(0, sm120.tmemBytesPerSm());
        assertEquals(100 * 1024, sm120.maxSmemPerSmBytes());
        assertTrue(sm120.supportsNvfp4Hw());

        // CPU default profile
        GpuArchProfileInfo cpuDef = Hal.gpuProfileCpuDefault().unwrap();
        assertEquals(0, cpuDef.smArch());
        assertFalse(cpuDef.supportsTma());
        assertFalse(cpuDef.family().isBlank());

        // FlashAttention support queries
        assertTrue(Hal.gpuProfileSupportsFa(9, 0, "fa3").unwrap());
        assertFalse(Hal.gpuProfileSupportsFa(9, 0, "fa4").unwrap());
        assertTrue(Hal.gpuProfileSupportsFa(10, 0, "fa4").unwrap());
        assertTrue(Hal.gpuProfileSupportsFa(12, 0, "fa2_sm120").unwrap());
        assertFalse(Hal.gpuProfileSupportsFa(12, 0, "fa4").unwrap());
        SynopResult<Boolean> badFa = Hal.gpuProfileSupportsFa(9, 0, "fa99_unknown");
        assertTrue(badFa.isErr());
        assertEquals(SynopStatus.ERR_INVALID_ARG, badFa.error().status());

        // NVRTC target resolution (unclamped & clamped)
        NvrtcTargetInfo hopperLatest = Hal.resolveNvrtcTarget(9, 0, 12, 8).unwrap();
        assertEquals(90, hopperLatest.requestedSm());
        assertEquals(90, hopperLatest.resolvedSm());
        assertFalse(hopperLatest.clampedByToolkit());
        assertFalse(hopperLatest.archFlag().isBlank());
        assertFalse(hopperLatest.effectiveFa().isBlank());

        NvrtcTargetInfo sm120OnOldToolkit = Hal.resolveNvrtcTarget(12, 0, 12, 4).unwrap();
        assertEquals(120, sm120OnOldToolkit.requestedSm());
        assertTrue(sm120OnOldToolkit.clampedByToolkit());
        assertTrue(sm120OnOldToolkit.resolvedSm() < 120);
    }

    @Test
    void cpuIsaOsPalCsprngConfinedPathAndForkEpoch() {
        CpuIsaInfo isa = Hal.probeCpuIsa().unwrap();
        assertTrue(isa.vectorWidthBytes() >= 4, "vectorWidthBytes must be >= 4");
        assertFalse(isa.detectedIsa().isBlank());
        assertFalse(isa.activeIsa().isBlank());

        long thpBytes = Hal.thpThresholdBytes();
        assertTrue(thpBytes > 0L);

        long pageSize = Hal.osPageSize();
        assertTrue(pageSize >= 4096L && (pageSize & (pageSize - 1L)) == 0L,
                "OS page size must be a power of two >= 4096");

        long r1 = Hal.csprngU64().unwrap();
        long r2 = Hal.csprngU64().unwrap();
        assertNotEquals(r1, r2, "two consecutive 64-bit CSPRNG draws should differ");

        byte[] randBytes = Hal.csprngBytes(32).unwrap();
        assertEquals(32, randBytes.length);
        boolean anyNonZero = false;
        for (byte b : randBytes) {
            if (b != 0) {
                anyNonZero = true;
                break;
            }
        }
        assertTrue(anyNonZero, "32 random bytes should not be all zeros");

        // Confined path join (valid + ZIP-slip escape rejection)
        String safePath = Hal.joinConfinedPath("/tmp/synop_sandbox", "weights/model.safetensors").unwrap();
        assertTrue(safePath.endsWith("weights/model.safetensors"));

        SynopResult<String> zipSlip = Hal.joinConfinedPath("/tmp/synop_sandbox", "../../etc/passwd");
        assertTrue(zipSlip.isErr(), "ZIP-slip path traversal must be rejected");
        assertEquals(SynopStatus.ERR_INVALID_ARG, zipSlip.error().status());

        // Fork epoch stamp
        ForkEpochInfo fork = Hal.forkEpochStamp().unwrap();
        assertTrue(fork.pid() > 0);
        assertTrue(fork.isValidInCurrentProcess());
        assertEquals(ProcessHandle.current().pid(), Integer.toUnsignedLong(fork.pid()));
    }

    @Test
    void launchGridValidationAndClusterSupport() {
        LaunchGridInfo grid = Hal.validateLaunchGrid(4, 2, 1, 128, 1, 1, 4096).unwrap();
        assertEquals(4, grid.gridX());
        assertEquals(2, grid.gridY());
        assertEquals(1, grid.gridZ());
        assertArrayEquals(new int[] {4, 2, 1}, grid.grid());
        assertArrayEquals(new int[] {128, 1, 1}, grid.block());
        assertEquals(4096, grid.sharedMemBytes());
        assertFalse(grid.hasCluster());
        assertTrue(grid.hasTotalThreads());
        assertEquals(4L * 2L * 1L * 128L, grid.totalThreads());

        // Invalid zero grid dimension rejected
        SynopResult<LaunchGridInfo> invalidGrid = Hal.validateLaunchGrid(0, 1, 1, 64, 1, 1, 0);
        assertTrue(invalidGrid.isErr());
        assertEquals(SynopStatus.ERR_INVALID_ARG, invalidGrid.error().status());

        // Cluster launch grid (2x1x1 cluster dividing 4x2x1 grid)
        LaunchGridInfo clusterGrid =
                Hal.validateLaunchGridWithCluster(4, 2, 1, 128, 1, 1, 2, 1, 1, 8192).unwrap();
        assertTrue(clusterGrid.hasCluster());
        assertEquals(8192, clusterGrid.sharedMemBytes());
        assertEquals(1024L, clusterGrid.totalThreads());
    }

    @Test
    void deviceInfoCapabilitiesEnumerationAndRegistry() {
        DeviceInfo cpu0 = Hal.cpuDeviceInfo().unwrap();
        assertEquals(0, cpu0.deviceId());
        assertEquals("cpu", cpu0.kind());
        assertFalse(cpu0.name().isBlank());
        assertTrue(cpu0.computeUnitCount() >= 1);
        assertTrue(cpu0.cacheLineBytes() >= 32);

        DeviceInfo cpu1 = Hal.cpuDeviceInfoAt(1).unwrap();
        assertEquals(1, cpu1.deviceId());
        assertEquals("cpu", cpu1.kind());

        assertTrue(Hal.cpuSupportsNativeDtype("f32").unwrap());
        assertFalse(Hal.cpuSupportsTensorCore("f32").unwrap());

        SynopResult<Boolean> badDtype = Hal.cpuSupportsNativeDtype("not_a_dtype");
        assertTrue(badDtype.isErr());
        assertEquals(SynopStatus.ERR_INVALID_ARG, badDtype.error().status());

        List<DeviceInfo> devices = Hal.enumerateDevices().unwrap();
        assertFalse(devices.isEmpty(), "at least CPU device must be enumerated");
        assertTrue(devices.stream().anyMatch(d -> "cpu".equals(d.kind())));

        int regCount = Hal.registryDeviceCount();
        assertTrue(regCount >= 0);
    }

    @Test
    void blisGemmF32AndDenormalGuard() {
        // A (2x3) @ B (3x2) = [[22, 28], [49, 64]]
        float[] a = {1f, 2f, 3f, 4f, 5f, 6f};
        float[] b = {1f, 2f, 3f, 4f, 5f, 6f};
        float[] c = {10f, 10f, 10f, 10f};

        // C_out = 2.0 * A @ B + 0.5 * C = [[49, 61], [103, 133]]
        float[] out = Hal.blisGemmF32(2, 2, 3, 2.0f, a, b, 0.5f, c).unwrap();
        assertArrayEquals(new float[] {49f, 61f, 103f, 133f}, out, 1e-4f);

        // Non-finite alpha rejected cleanly
        SynopResult<float[]> badAlpha = Hal.blisGemmF32(2, 2, 3, Float.NaN, a, b, 0.0f, c);
        assertTrue(badAlpha.isErr());
        assertEquals(SynopStatus.ERR_NON_FINITE, badAlpha.error().status());

        // Denormal guard RAII verification
        assertTrue(Hal.verifyDenormalGuard().unwrap());
    }

    @Test
    void workStealingDequeRaiiLifecycleLifoPopAndFifoSteal() {
        WorkStealingDeque deque = Hal.newWorkStealingDeque(16).unwrap();
        try {
            assertTrue(deque.isValid());
            assertTrue(deque.isEmpty().unwrap());
            assertEquals(0L, deque.length().unwrap());
            assertEquals(OptionalLong.empty(), deque.popLocal().unwrap());
            assertEquals(OptionalLong.empty(), deque.steal().unwrap());

            assertTrue(deque.pushLocal(100L).isOk());
            assertTrue(deque.pushLocal(200L).isOk());
            assertTrue(deque.pushLocal(300L).isOk());
            assertFalse(deque.isEmpty().unwrap());
            assertEquals(3L, deque.length().unwrap());

            // Steal is FIFO from top -> 100
            assertEquals(OptionalLong.of(100L), deque.steal().unwrap());
            // Pop local is LIFO from bottom -> 300
            assertEquals(OptionalLong.of(300L), deque.popLocal().unwrap());
            // Remaining item -> 200
            assertEquals(OptionalLong.of(200L), deque.popLocal().unwrap());
            assertTrue(deque.isEmpty().unwrap());
            assertEquals(OptionalLong.empty(), deque.steal().unwrap());
        } finally {
            deque.close();
        }
        // Idempotent double close & post-close null-pointer trap
        deque.close();
        assertFalse(deque.isValid());
        SynopResult<Long> lenAfterClose = deque.length();
        assertTrue(lenAfterClose.isErr());
        assertEquals(SynopStatus.ERR_NULL_POINTER, lenAfterClose.error().status());
    }

    @Test
    void numaSlabAllocatorRaiiLifecycleAndProbeAllocation() {
        NumaSlabAllocator alloc = Hal.newNumaSlabAllocator(0).unwrap();
        try {
            assertTrue(alloc.isValid());
            assertEquals(0, alloc.numaNode().unwrap());
            assertTrue(alloc.cacheHits().unwrap() >= 0L);
            assertTrue(alloc.osMmaps().unwrap() >= 0L);

            SlabProbeInfo probe1 = alloc.probeAllocate(4096L, null, true).unwrap();
            assertTrue(probe1.byteLen() >= 4096L);
            assertFalse(probe1.backing().isBlank());

            SlabProbeInfo probe2 = alloc.probeAllocate(4096L, "never", false).unwrap();
            assertTrue(probe2.byteLen() >= 4096L);
            assertEquals(probe2.cacheHits(), alloc.cacheHits().unwrap());
            assertEquals(probe2.osMmaps(), alloc.osMmaps().unwrap());

            // Zero-byte allocation & unknown huge-page policy rejected
            assertEquals(
                    SynopStatus.ERR_INVALID_ARG,
                    alloc.probeAllocate(0L, "default", false).error().status());
            assertEquals(
                    SynopStatus.ERR_INVALID_ARG,
                    alloc.probeAllocate(4096L, "invalid_policy", false).error().status());
        } finally {
            alloc.close();
        }
        alloc.close();
        assertFalse(alloc.isValid());
        assertEquals(SynopStatus.ERR_NULL_POINTER, alloc.numaNode().error().status());
    }

    @Test
    void wxCodeBufferPjrtBufferTypesDeviceAddrAndAbiCatalog() {
        WxCodeBufferInfo wxDefault = Hal.probeWxCodeBuffer().unwrap();
        assertTrue(wxDefault.codeLen() >= 1);
        assertTrue(wxDefault.mappedLen() >= wxDefault.codeLen());
        assertTrue(wxDefault.isSealedExec());

        byte[] customStub = new byte[] {(byte) 0x90, (byte) 0xC3};
        WxCodeBufferInfo wxCustom = Hal.probeWxCodeBufferBytes(customStub).unwrap();
        assertEquals(customStub.length, wxCustom.codeLen());
        assertTrue(wxCustom.mappedLen() >= customStub.length);
        assertTrue(wxCustom.isSealedExec());

        PjrtBufferTypes pjrt = Hal.pjrtBufferTypes().unwrap();
        assertNotEquals(pjrt.f32(), pjrt.f16());
        assertNotEquals(pjrt.f32(), pjrt.bf16());
        assertNotEquals(pjrt.f32(), pjrt.u8());

        assertFalse(Hal.isValidDeviceAddr(0L));
        assertTrue(Hal.isValidDeviceAddr(0x1000L));

        HalAbiCatalog catalog = Hal.abiCatalog().unwrap();
        assertEquals(pjrt.f32(), catalog.pjrtBufferTypeF32());
        assertEquals(pjrt.f16(), catalog.pjrtBufferTypeF16());
        assertEquals(pjrt.bf16(), catalog.pjrtBufferTypeBf16());
        assertEquals(pjrt.u8(), catalog.pjrtBufferTypeU8());
        assertTrue(catalog.cudaVtableBytes() > 0);
        assertTrue(catalog.cublasltVtableBytes() > 0);
        assertTrue(catalog.cufftVtableBytes() > 0);
        assertTrue(catalog.hipVtableBytes() > 0);
        assertTrue(catalog.metalVtableBytes() > 0);
        assertTrue(catalog.vulkanVtableBytes() > 0);
        assertTrue(catalog.pjrtVtableBytes() > 0);
        assertTrue(catalog.simdVtableBytes() > 0);
        assertEquals(149, catalog.pubUseSymbolCount());
    }
}
