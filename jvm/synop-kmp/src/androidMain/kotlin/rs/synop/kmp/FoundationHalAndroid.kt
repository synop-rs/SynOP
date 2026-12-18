package rs.synop.kmp

import rs.synop.jni.SynopJniBridge

private fun jniFoundationHalErr(statusCode: Int): SynopResult.Err {
    val status = SynopStatus.fromCode(statusCode)
    val message = SynopJniBridge.lastErrorUtf8() ?: ""
    return SynopResult.Err(SynopError(status, message))
}

/**
 * Android ART `actual` implementation for Stage 1 Foundation (`synop-dtype` + `synop-opschema`)
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopFoundation {
    actual fun dtypeCount(): Int = SynopJniBridge.dtypeCount()

    actual fun quantSchemeCount(): Int = SynopJniBridge.quantSchemeCount()

    /**
     * JNI Stage 1 exports [dtypeCount] and [dtypeCodecSummary]; per-index dtype name enumeration
     * is available on JVM Panama and iOS cinterop and returns an empty list on Android JNI until
     * a name-at bridge method is added.
     */
    actual fun dtypeAllNames(): List<String> = emptyList()

    actual fun opCoreCount(): Int = SynopJniBridge.coreOpCount()

    actual fun dtypeCodecSummary(): SynopResult<DTypeSummary> {
        val out = IntArray(SynopJniBridge.DTYPE_CODEC_CATALOG_LEN)
        val status = SynopJniBridge.dtypeCodecCatalogCounts(out)
        if (status != SynopJniBridge.SYNOP_OK) {
            return jniFoundationHalErr(status)
        }
        return SynopResult.Ok(
            DTypeSummary(
                dtypeCount = SynopJniBridge.dtypeCount(),
                quantSchemeCount = SynopJniBridge.quantSchemeCount(),
                complex32Bytes = out[0],
                complex64Bytes = out[1],
                complex128Bytes = out[2],
                complex256Bytes = out[3],
                ggufQ4_0BlockBytes = out[4],
                ggufQ8_0BlockBytes = out[5],
                ggufQ4KBlockBytes = out[6],
                ggufQ5KBlockBytes = out[7],
                ggufQ6KBlockBytes = out[8],
                ggufIq2XxsBlockBytes = out[9],
                ggufIq4NlBlockBytes = out[10],
                dtypeTagBytes = out[11],
                storageFormatTagBytes = out[12],
            )
        )
    }

    actual fun opSchemaSummary(): SynopResult<OpSchemaSummary> {
        val out = IntArray(SynopJniBridge.OPSCHEMA_SLOT_CATALOG_LEN)
        val status = SynopJniBridge.opSchemaSlotCatalogCounts(out)
        if (status != SynopJniBridge.SYNOP_OK) {
            return jniFoundationHalErr(status)
        }
        return SynopResult.Ok(
            OpSchemaSummary(
                schemaAbiVersion = out[0],
                coreOpTableLen = out[1],
                coreOpSlotsLen = out[2],
                activeSlotCount = out[3],
                pathIdBytes = out[4],
                regionIdBytes = out[5],
                shardingSpecIdBytes = out[6],
                symDimIdBytes = out[7],
                aliasGroupIdBytes = out[8],
            )
        )
    }
}

/**
 * Android ART `actual` implementation for Stage 1 Layer 0 HAL (`synop-hal`)
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopHal {
    actual fun cpuIsaSummary(): SynopResult<CpuIsaSummary> {
        val out = IntArray(SynopJniBridge.HAL_CPU_ISA_SUMMARY_LEN)
        val status = SynopJniBridge.halCpuIsaSummary(out)
        if (status != SynopJniBridge.SYNOP_OK) {
            return jniFoundationHalErr(status)
        }
        return SynopResult.Ok(
            CpuIsaSummary(
                vectorWidthBytes = out[0],
                forcedByEnv = out[1] != 0,
                hasFma = out[2] != 0,
                hasF16c = out[3] != 0,
            )
        )
    }

    actual fun gpuArchSmVersion(smCode: Int): SynopResult<Int> {
        val sm = SynopJniBridge.halGpuArchSmVersion(smCode)
        return if (sm < 0) {
            SynopResult.err(SynopStatus.ERR_INVALID_ARG, "invalid SM code: $smCode")
        } else {
            SynopResult.Ok(sm)
        }
    }

    actual fun gpuArchSummary(smCode: Int): SynopResult<GpuArchSummary> =
        gpuArchSmVersion(smCode).map { sm -> GpuArchSummary(smArch = sm) }

    actual fun halSummary(): SynopResult<HalSummary> {
        val out = IntArray(SynopJniBridge.HAL_ABI_CATALOG_LEN)
        val status = SynopJniBridge.halAbiCatalogCounts(out)
        if (status != SynopJniBridge.SYNOP_OK) {
            return jniFoundationHalErr(status)
        }
        return SynopResult.Ok(
            HalSummary(
                pjrtBufferTypeF32 = out[0],
                pjrtBufferTypeF16 = out[1],
                pjrtBufferTypeBf16 = out[2],
                pjrtBufferTypeU8 = out[3],
                pjrtHostSemanticsImmutable = out[4],
                cudaVtableBytes = out[5],
                cublasltVtableBytes = out[6],
                cufftVtableBytes = out[7],
                hipVtableBytes = out[8],
                metalVtableBytes = out[9],
                vulkanVtableBytes = out[10],
                pjrtVtableBytes = out[11],
                simdVtableBytes = out[12],
                pubUseSymbolCount = out[13],
            )
        )
    }
}
