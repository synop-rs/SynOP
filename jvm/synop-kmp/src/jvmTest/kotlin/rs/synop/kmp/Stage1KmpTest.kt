package rs.synop.kmp

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue
import rs.synop.generated.SynopOpSchema

class Stage1KmpTest {

    @Test
    fun foundationCountsAndCanonicalDTypeNamesMatchLiveRustFfi() {
        assertEquals(33, SynopFoundation.dtypeCount())
        assertEquals(26, SynopFoundation.quantSchemeCount())
        assertEquals(63, SynopFoundation.opCoreCount())
        assertEquals(SynopOpSchema.CORE_OP_COUNT, SynopFoundation.opCoreCount().toUInt())

        val names = SynopFoundation.dtypeAllNames()
        assertEquals(33, names.size)
        assertEquals(33, names.toSet().size, "Canonical dtype names must be unique")
        assertTrue(names.all { it.isNotBlank() }, "Canonical dtype names must be non-blank")
        assertTrue("float32" in names, "Expected canonical dtype 'float32'")
        assertTrue("bfloat16" in names, "Expected canonical dtype 'bfloat16'")
        assertTrue("float8_e4m3fn" in names, "Expected canonical dtype 'float8_e4m3fn'")
        assertTrue("complex128" in names, "Expected canonical dtype 'complex128'")
    }

    @Test
    fun foundationDTypeCodecSummaryAndOpSchemaSummaryMatchLiveRustFfi() {
        val dtypeSummary = SynopFoundation.dtypeCodecSummary().unwrap()
        assertEquals(33, dtypeSummary.dtypeCount)
        assertEquals(26, dtypeSummary.quantSchemeCount)
        assertEquals(4, dtypeSummary.complex32Bytes)
        assertEquals(8, dtypeSummary.complex64Bytes)
        assertEquals(16, dtypeSummary.complex128Bytes)
        assertEquals(32, dtypeSummary.complex256Bytes)
        assertTrue(dtypeSummary.ggufQ4_0BlockBytes > 0)
        assertTrue(dtypeSummary.ggufQ8_0BlockBytes > 0)
        assertTrue(dtypeSummary.ggufQ4KBlockBytes > 0)
        assertTrue(dtypeSummary.ggufQ5KBlockBytes > 0)
        assertTrue(dtypeSummary.ggufQ6KBlockBytes > 0)
        assertTrue(dtypeSummary.ggufIq2XxsBlockBytes > 0)
        assertTrue(dtypeSummary.ggufIq4NlBlockBytes > 0)
        assertTrue(dtypeSummary.dtypeTagBytes > 0)
        assertTrue(dtypeSummary.storageFormatTagBytes > 0)

        val opSummary = SynopFoundation.opSchemaSummary().unwrap()
        assertEquals(SynopOpSchema.SCHEMA_ABI_VERSION, opSummary.schemaAbiVersion.toUInt())
        assertEquals(63, opSummary.coreOpTableLen)
        assertTrue(opSummary.coreOpSlotsLen >= opSummary.coreOpTableLen)
        assertEquals(63, opSummary.activeSlotCount)
        assertTrue(opSummary.pathIdBytes > 0)
        assertTrue(opSummary.regionIdBytes > 0)
        assertTrue(opSummary.shardingSpecIdBytes > 0)
        assertTrue(opSummary.symDimIdBytes > 0)
        assertTrue(opSummary.aliasGroupIdBytes > 0)
    }

    @Test
    fun halCpuIsaSummaryProbesLiveHostSimdCapabilities() {
        val isa = SynopHal.cpuIsaSummary().unwrap()
        assertTrue(isa.vectorWidthBytes >= 4, "vectorWidthBytes must be >= 4, got ${isa.vectorWidthBytes}")
        assertTrue(isa.detectedIsa.isNotBlank(), "detectedIsa must be non-blank")
        assertTrue(isa.activeIsa.isNotBlank(), "activeIsa must be non-blank")
    }

    @Test
    fun halGpuArchProfilesCoverSm70Sm90Sm100Sm120AndRejectNegative() {
        assertEquals(70, SynopHal.gpuArchSmVersion(70).unwrap())
        assertEquals(80, SynopHal.gpuArchSmVersion(80).unwrap())
        assertEquals(90, SynopHal.gpuArchSmVersion(90).unwrap())
        assertEquals(100, SynopHal.gpuArchSmVersion(100).unwrap())
        assertEquals(120, SynopHal.gpuArchSmVersion(120).unwrap())
        assertEquals(
            SynopStatus.ERR_INVALID_ARG,
            SynopHal.gpuArchSmVersion(-1).errorOrNull()?.status,
        )

        val sm70 = SynopHal.gpuArchSummary(70).unwrap()
        assertEquals(70, sm70.smArch)
        assertFalse(sm70.supportsBf16)
        assertFalse(sm70.supportsTma)
        assertTrue(sm70.family.isNotBlank())
        assertTrue(sm70.preferredFa.isNotBlank())

        val sm90 = SynopHal.gpuArchSummary(90).unwrap()
        assertEquals(90, sm90.smArch)
        assertTrue(sm90.supportsBf16)
        assertTrue(sm90.supportsTma)
        assertTrue(sm90.supportsCtaClusters)
        assertTrue(sm90.supportsWgmma)
        assertFalse(sm90.supportsTcgen05Tmem)
        assertTrue(sm90.supportsFp8Tensorcore)
        assertEquals(228 * 1024, sm90.maxSmemPerSmBytes)
        assertTrue(sm90.requiresArchASuffix)

        val sm100 = SynopHal.gpuArchSummary(100).unwrap()
        assertEquals(100, sm100.smArch)
        assertTrue(sm100.supportsTma)
        assertTrue(sm100.supportsCtaClusters)
        assertFalse(sm100.supportsWgmma)
        assertTrue(sm100.supportsTcgen05Tmem)
        assertEquals(256 * 1024, sm100.tmemBytesPerSm)
        assertTrue(sm100.supportsNvfp4Hw)
        assertTrue(sm100.supportsMxfpHw)

        val sm120 = SynopHal.gpuArchSummary(120).unwrap()
        assertEquals(120, sm120.smArch)
        assertTrue(sm120.supportsTma)
        assertFalse(sm120.supportsCtaClusters)
        assertFalse(sm120.supportsWgmma)
        assertFalse(sm120.supportsTcgen05Tmem)
        assertTrue(sm120.supportsSm120BlockScaledMma)
        assertEquals(0, sm120.tmemBytesPerSm)
        assertEquals(100 * 1024, sm120.maxSmemPerSmBytes)
        assertTrue(sm120.supportsNvfp4Hw)

        assertEquals(
            SynopStatus.ERR_INVALID_ARG,
            SynopHal.gpuArchSummary(-1).errorOrNull()?.status,
        )
    }

    @Test
    fun halAbiSummaryMatches149SymbolCatalogAndVtables() {
        val hal = SynopHal.halSummary().unwrap()
        assertNotEquals(hal.pjrtBufferTypeF32, hal.pjrtBufferTypeF16)
        assertNotEquals(hal.pjrtBufferTypeF32, hal.pjrtBufferTypeBf16)
        assertNotEquals(hal.pjrtBufferTypeF32, hal.pjrtBufferTypeU8)
        assertTrue(hal.cudaVtableBytes > 0)
        assertTrue(hal.cublasltVtableBytes > 0)
        assertTrue(hal.cufftVtableBytes > 0)
        assertTrue(hal.hipVtableBytes > 0)
        assertTrue(hal.metalVtableBytes > 0)
        assertTrue(hal.vulkanVtableBytes > 0)
        assertTrue(hal.pjrtVtableBytes > 0)
        assertTrue(hal.simdVtableBytes > 0)
        assertEquals(149, hal.pubUseSymbolCount)
    }
}
