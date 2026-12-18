package rs.synop.kmp

/**
 * Multiplatform summary of Foundation #1 (`synop-dtype`) scalar/quantization counts
 * and C99 codec catalog byte layouts (`SynopDTypeCodecCatalog`).
 */
data class DTypeSummary(
    val dtypeCount: Int,
    val quantSchemeCount: Int,
    val complex32Bytes: Int,
    val complex64Bytes: Int,
    val complex128Bytes: Int,
    val complex256Bytes: Int,
    val ggufQ4_0BlockBytes: Int,
    val ggufQ8_0BlockBytes: Int,
    val ggufQ4KBlockBytes: Int,
    val ggufQ5KBlockBytes: Int,
    val ggufQ6KBlockBytes: Int,
    val ggufIq2XxsBlockBytes: Int,
    val ggufIq4NlBlockBytes: Int,
    val dtypeTagBytes: Int,
    val storageFormatTagBytes: Int,
)

/**
 * Multiplatform summary of Foundation #2 (`synop-opschema`) core op slot catalog
 * (`SynopOpSchemaSlotCatalog`).
 */
data class OpSchemaSummary(
    val schemaAbiVersion: Int,
    val coreOpTableLen: Int,
    val coreOpSlotsLen: Int,
    val activeSlotCount: Int,
    val pathIdBytes: Int,
    val regionIdBytes: Int,
    val shardingSpecIdBytes: Int,
    val symDimIdBytes: Int,
    val aliasGroupIdBytes: Int,
)

/**
 * Runtime CPU SIMD ISA probe summary (`SynopCpuIsaInfo`).
 */
data class CpuIsaSummary(
    val vectorWidthBytes: Int,
    val forcedByEnv: Boolean,
    val hasFma: Boolean,
    val hasF16c: Boolean,
    val detectedIsa: String = "",
    val activeIsa: String = "",
)

/**
 * Hardware capability profile for a GPU SM architecture (`SynopGpuArchProfileInfo`).
 */
data class GpuArchSummary(
    val smArch: Int,
    val maxSmemPerSmBytes: Int = 0,
    val tmemBytesPerSm: Int = 0,
    val supportsBf16: Boolean = false,
    val supportsCpAsync: Boolean = false,
    val supportsTma: Boolean = false,
    val supportsCtaClusters: Boolean = false,
    val supportsWgmma: Boolean = false,
    val supportsTcgen05Tmem: Boolean = false,
    val supportsSm120BlockScaledMma: Boolean = false,
    val supportsFp8Tensorcore: Boolean = false,
    val supportsNvfp4Hw: Boolean = false,
    val supportsMxfpHw: Boolean = false,
    val requiresArchASuffix: Boolean = false,
    val family: String = "",
    val preferredFa: String = "",
)

/**
 * Layer 0 HAL ABI vtable byte sizes, PJRT constants, and 149-symbol witness count
 * (`SynopHalAbiCatalog`).
 */
data class HalSummary(
    val pjrtBufferTypeF32: Int,
    val pjrtBufferTypeF16: Int,
    val pjrtBufferTypeBf16: Int,
    val pjrtBufferTypeU8: Int,
    val pjrtHostSemanticsImmutable: Int,
    val cudaVtableBytes: Int,
    val cublasltVtableBytes: Int,
    val cufftVtableBytes: Int,
    val hipVtableBytes: Int,
    val metalVtableBytes: Int,
    val vulkanVtableBytes: Int,
    val pjrtVtableBytes: Int,
    val simdVtableBytes: Int,
    val pubUseSymbolCount: Int,
)

/**
 * Multiplatform Foundation (`synop-dtype` + `synop-opschema`) introspection entry point.
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `DType` / `OpSchema`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopFoundation {
    fun dtypeCount(): Int
    fun quantSchemeCount(): Int
    fun dtypeAllNames(): List<String>
    fun opCoreCount(): Int
    fun dtypeCodecSummary(): SynopResult<DTypeSummary>
    fun opSchemaSummary(): SynopResult<OpSchemaSummary>
}

/**
 * Multiplatform Layer 0 HAL (`synop-hal`) introspection entry point.
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `Hal`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopHal {
    fun cpuIsaSummary(): SynopResult<CpuIsaSummary>
    fun gpuArchSmVersion(smCode: Int): SynopResult<Int>
    fun gpuArchSummary(smCode: Int): SynopResult<GpuArchSummary>
    fun halSummary(): SynopResult<HalSummary>
}
