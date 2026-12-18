package rs.synop.kmp

import rs.synop.foundation.DType as JavaDType
import rs.synop.foundation.OpSchema as JavaOpSchema
import rs.synop.hal.Hal as JavaHal
import rs.synop.safety.SynopError as JavaSynopError
import rs.synop.safety.SynopResult as JavaSynopResult

private fun JavaSynopError.toKmpFoundationHalError(): SynopError =
    SynopError(SynopStatus.fromCode(status().code()), message())

private fun <T, U> JavaSynopResult<T>.mapFoundationHal(transform: (T) -> U): SynopResult<U> =
    if (isOk) {
        SynopResult.Ok(transform(unwrap()))
    } else {
        SynopResult.Err(error().toKmpFoundationHalError())
    }

private fun <T> JavaSynopResult<T>.unwrapFoundationHal(): T =
    if (isOk) {
        unwrap()
    } else {
        throw SynopException(error().toKmpFoundationHalError())
    }

/**
 * JVM `actual` implementation for Stage 1 Foundation (`synop-dtype` + `synop-opschema`)
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
 */
actual object SynopFoundation {
    actual fun dtypeCount(): Int = JavaDType.count().toInt()

    actual fun quantSchemeCount(): Int = JavaDType.quantSchemeCount().toInt()

    actual fun dtypeAllNames(): List<String> = JavaDType.allNames().unwrapFoundationHal()

    actual fun opCoreCount(): Int = JavaOpSchema.totalDefinedCoreOps()

    actual fun dtypeCodecSummary(): SynopResult<DTypeSummary> =
        JavaDType.codecCatalog().mapFoundationHal { cat ->
            DTypeSummary(
                dtypeCount = JavaDType.count().toInt(),
                quantSchemeCount = JavaDType.quantSchemeCount().toInt(),
                complex32Bytes = cat.complex32Bytes(),
                complex64Bytes = cat.complex64Bytes(),
                complex128Bytes = cat.complex128Bytes(),
                complex256Bytes = cat.complex256Bytes(),
                ggufQ4_0BlockBytes = cat.ggufQ4_0BlockBytes(),
                ggufQ8_0BlockBytes = cat.ggufQ8_0BlockBytes(),
                ggufQ4KBlockBytes = cat.ggufQ4KBlockBytes(),
                ggufQ5KBlockBytes = cat.ggufQ5KBlockBytes(),
                ggufQ6KBlockBytes = cat.ggufQ6KBlockBytes(),
                ggufIq2XxsBlockBytes = cat.ggufIq2XxsBlockBytes(),
                ggufIq4NlBlockBytes = cat.ggufIq4NlBlockBytes(),
                dtypeTagBytes = cat.dtypeTagBytes(),
                storageFormatTagBytes = cat.storageFormatTagBytes(),
            )
        }

    actual fun opSchemaSummary(): SynopResult<OpSchemaSummary> =
        JavaOpSchema.slotCatalog().mapFoundationHal { cat ->
            OpSchemaSummary(
                schemaAbiVersion = cat.schemaAbiVersion(),
                coreOpTableLen = cat.coreOpTableLen(),
                coreOpSlotsLen = cat.coreOpSlotsLen(),
                activeSlotCount = cat.activeSlotCount(),
                pathIdBytes = cat.pathIdBytes(),
                regionIdBytes = cat.regionIdBytes(),
                shardingSpecIdBytes = cat.shardingSpecIdBytes(),
                symDimIdBytes = cat.symDimIdBytes(),
                aliasGroupIdBytes = cat.aliasGroupIdBytes(),
            )
        }
}

/**
 * JVM `actual` implementation for Stage 1 Layer 0 HAL (`synop-hal`)
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
 */
actual object SynopHal {
    actual fun cpuIsaSummary(): SynopResult<CpuIsaSummary> =
        JavaHal.probeCpuIsa().mapFoundationHal { info ->
            CpuIsaSummary(
                vectorWidthBytes = info.vectorWidthBytes(),
                forcedByEnv = info.forcedByEnv(),
                hasFma = info.hasFma(),
                hasF16c = info.hasF16c(),
                detectedIsa = info.detectedIsa(),
                activeIsa = info.activeIsa(),
            )
        }

    actual fun gpuArchSmVersion(smCode: Int): SynopResult<Int> {
        if (smCode < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "SM code must be non-negative: $smCode")
        }
        return JavaHal.gpuProfileFromSm(smCode / 10, smCode % 10).mapFoundationHal { it.smArch() }
    }

    actual fun gpuArchSummary(smCode: Int): SynopResult<GpuArchSummary> {
        if (smCode < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "SM code must be non-negative: $smCode")
        }
        return JavaHal.gpuProfileFromSm(smCode / 10, smCode % 10).mapFoundationHal { info ->
            GpuArchSummary(
                smArch = info.smArch(),
                maxSmemPerSmBytes = info.maxSmemPerSmBytes(),
                tmemBytesPerSm = info.tmemBytesPerSm(),
                supportsBf16 = info.supportsBf16(),
                supportsCpAsync = info.supportsCpAsync(),
                supportsTma = info.supportsTma(),
                supportsCtaClusters = info.supportsCtaClusters(),
                supportsWgmma = info.supportsWgmma(),
                supportsTcgen05Tmem = info.supportsTcgen05Tmem(),
                supportsSm120BlockScaledMma = info.supportsSm120BlockScaledMma(),
                supportsFp8Tensorcore = info.supportsFp8Tensorcore(),
                supportsNvfp4Hw = info.supportsNvfp4Hw(),
                supportsMxfpHw = info.supportsMxfpHw(),
                requiresArchASuffix = info.requiresArchASuffix(),
                family = info.family(),
                preferredFa = info.preferredFa(),
            )
        }
    }

    actual fun halSummary(): SynopResult<HalSummary> =
        JavaHal.abiCatalog().mapFoundationHal { cat ->
            HalSummary(
                pjrtBufferTypeF32 = cat.pjrtBufferTypeF32(),
                pjrtBufferTypeF16 = cat.pjrtBufferTypeF16(),
                pjrtBufferTypeBf16 = cat.pjrtBufferTypeBf16(),
                pjrtBufferTypeU8 = cat.pjrtBufferTypeU8(),
                pjrtHostSemanticsImmutable = cat.pjrtHostSemanticsImmutable(),
                cudaVtableBytes = cat.cudaVtableBytes(),
                cublasltVtableBytes = cat.cublasltVtableBytes(),
                cufftVtableBytes = cat.cufftVtableBytes(),
                hipVtableBytes = cat.hipVtableBytes(),
                metalVtableBytes = cat.metalVtableBytes(),
                vulkanVtableBytes = cat.vulkanVtableBytes(),
                pjrtVtableBytes = cat.pjrtVtableBytes(),
                simdVtableBytes = cat.simdVtableBytes(),
                pubUseSymbolCount = cat.pubUseSymbolCount(),
            )
        }
}
