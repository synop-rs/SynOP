@file:OptIn(ExperimentalForeignApi::class)

package rs.synop.kmp

import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.convert
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.set
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.size_t
import platform.posix.size_tVar
import rs.synop.cinterop.SYNOP_OK
import rs.synop.cinterop.SynopEquivalenceReport
import rs.synop.cinterop.SynopHubCertSummary
import rs.synop.cinterop.synop_last_error_utf8
import rs.synop.cinterop.synop_string_free
import rs.synop.cinterop.synop_translate_build_weight_plan
import rs.synop.cinterop.synop_translate_certify_model_hub
import rs.synop.cinterop.synop_translate_fuse_qkv_f32
import rs.synop.cinterop.synop_translate_ingest_hf_config
import rs.synop.cinterop.synop_translate_kwarg_through_hub_json
import rs.synop.cinterop.synop_translate_list_rewrite_ops_json
import rs.synop.cinterop.synop_translate_purify_and_verify
import rs.synop.cinterop.synop_translate_rope_half_to_interleaved_f32
import rs.synop.cinterop.synop_translate_rope_interleaved_to_half_f32
import rs.synop.cinterop.synop_translate_split_fused_qkv_f32
import rs.synop.cinterop.synop_translate_supported_dialects_json
import rs.synop.cinterop.synop_translate_supported_hf_families_json
import rs.synop.cinterop.synop_translate_symbol_through_hub_json
import rs.synop.cinterop.synop_translate_transpile_hf_config
import rs.synop.cinterop.synop_translate_transpile_ir
import rs.synop.cinterop.synop_translate_transpose_2d_f32
import rs.synop.cinterop.synop_translate_transpose_hwio_to_oihw_f32
import rs.synop.cinterop.synop_translate_transpose_oihw_to_hwio_f32
import rs.synop.cinterop.synop_translate_verify_equivalence_f32
import rs.synop.cinterop.synop_translate_weave_all

private fun nativeTranslateErr(statusCode: UInt): SynopResult.Err = memScoped {
    val outLen = alloc<size_tVar>()
    val ptr = synop_last_error_utf8(outLen.ptr)
    val len = outLen.value.toInt()
    val message = if (ptr != null && len > 0) {
        ptr.readBytes(len).decodeToString()
    } else {
        ""
    }
    SynopResult.Err(SynopError(SynopStatus.fromCode(statusCode.toInt()), message))
}

private inline fun withOwnedCString(
    call: (CPointerVar<ByteVar>) -> UInt,
): SynopResult<String> = memScoped {
    val outSlot = alloc<CPointerVar<ByteVar>>()
    outSlot.value = null
    try {
        val status = call(outSlot)
        if (status != SYNOP_OK) {
            nativeTranslateErr(status)
        } else {
            SynopResult.Ok(outSlot.value?.toKString() ?: "")
        }
    } finally {
        val raw = outSlot.value
        if (raw != null) {
            synop_string_free(raw)
        }
    }
}

/**
 * iOS Kotlin/Native `actual` implementation of [SynopTranslateKmp] calling
 * `rs.synop.cinterop.synop_translate_*` (`synop/synop_c_translate.h` via `ios/synop_ffi.def`).
 */
actual object SynopTranslateKmp {
    actual fun supportedDialectsJson(): SynopResult<String> = withOwnedCString { slot ->
        synop_translate_supported_dialects_json(slot.ptr)
    }

    actual fun supportedHfFamiliesJson(): SynopResult<String> = withOwnedCString { slot ->
        synop_translate_supported_hf_families_json(slot.ptr)
    }

    actual fun ingestHfConfig(
        configJson: String,
        modelNameOpt: String?,
    ): SynopResult<String> = withOwnedCString { slot ->
        synop_translate_ingest_hf_config(configJson, modelNameOpt, slot.ptr)
    }

    actual fun purifyAndVerify(irJson: String): SynopResult<String> = withOwnedCString { slot ->
        synop_translate_purify_and_verify(irJson, slot.ptr)
    }

    actual fun transpileIr(
        irJson: String,
        targetDialect: String,
    ): SynopResult<String> = withOwnedCString { slot ->
        synop_translate_transpile_ir(irJson, targetDialect, slot.ptr)
    }

    actual fun transpileHfConfig(
        configJson: String,
        targetDialect: String,
        modelNameOpt: String?,
    ): SynopResult<String> = withOwnedCString { slot ->
        synop_translate_transpile_hf_config(configJson, targetDialect, modelNameOpt, slot.ptr)
    }

    actual fun weaveAll(irJson: String): SynopResult<String> = withOwnedCString { slot ->
        synop_translate_weave_all(irJson, slot.ptr)
    }

    actual fun buildWeightPlan(
        irJson: String,
        targetDialect: String,
    ): SynopResult<KmpWeightPlanResult> = memScoped {
        val planSlot = alloc<CPointerVar<ByteVar>>()
        val scriptSlot = alloc<CPointerVar<ByteVar>>()
        planSlot.value = null
        scriptSlot.value = null
        try {
            val status = synop_translate_build_weight_plan(
                irJson,
                targetDialect,
                planSlot.ptr,
                scriptSlot.ptr,
            )
            if (status != SYNOP_OK) {
                nativeTranslateErr(status)
            } else {
                SynopResult.Ok(
                    KmpWeightPlanResult(
                        planJson = planSlot.value?.toKString() ?: "",
                        pythonScript = scriptSlot.value?.toKString() ?: "",
                    ),
                )
            }
        } finally {
            planSlot.value?.let { synop_string_free(it) }
            scriptSlot.value?.let { synop_string_free(it) }
        }
    }

    actual fun transpose2dF32(
        src: FloatArray,
        rows: Int,
        cols: Int,
    ): SynopResult<FloatArray> {
        if (rows < 0 || cols < 0 || rows.toLong() * cols.toLong() != src.size.toLong()) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "src length must equal rows * cols")
        }
        val dst = FloatArray(src.size)
        val status = if (src.isEmpty()) {
            synop_translate_transpose_2d_f32(
                null,
                rows.convert<size_t>(),
                cols.convert<size_t>(),
                null,
                0.convert<size_t>(),
            )
        } else {
            src.usePinned { srcPin ->
                dst.usePinned { dstPin ->
                    synop_translate_transpose_2d_f32(
                        srcPin.addressOf(0),
                        rows.convert<size_t>(),
                        cols.convert<size_t>(),
                        dstPin.addressOf(0),
                        dst.size.convert<size_t>(),
                    )
                }
            }
        }
        return if (status != SYNOP_OK) nativeTranslateErr(status) else SynopResult.Ok(dst)
    }

    actual fun transposeOihwToHwioF32(
        src: FloatArray,
        o: Int,
        i: Int,
        kh: Int,
        kw: Int,
    ): SynopResult<FloatArray> {
        if (o < 0 || i < 0 || kh < 0 || kw < 0 ||
            o.toLong() * i.toLong() * kh.toLong() * kw.toLong() != src.size.toLong()
        ) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "src length must equal o*i*kh*kw")
        }
        val dst = FloatArray(src.size)
        val status = if (src.isEmpty()) {
            synop_translate_transpose_oihw_to_hwio_f32(
                null,
                o.convert<size_t>(),
                i.convert<size_t>(),
                kh.convert<size_t>(),
                kw.convert<size_t>(),
                null,
                0.convert<size_t>(),
            )
        } else {
            src.usePinned { srcPin ->
                dst.usePinned { dstPin ->
                    synop_translate_transpose_oihw_to_hwio_f32(
                        srcPin.addressOf(0),
                        o.convert<size_t>(),
                        i.convert<size_t>(),
                        kh.convert<size_t>(),
                        kw.convert<size_t>(),
                        dstPin.addressOf(0),
                        dst.size.convert<size_t>(),
                    )
                }
            }
        }
        return if (status != SYNOP_OK) nativeTranslateErr(status) else SynopResult.Ok(dst)
    }

    actual fun transposeHwioToOihwF32(
        src: FloatArray,
        kh: Int,
        kw: Int,
        i: Int,
        o: Int,
    ): SynopResult<FloatArray> {
        if (kh < 0 || kw < 0 || i < 0 || o < 0 ||
            kh.toLong() * kw.toLong() * i.toLong() * o.toLong() != src.size.toLong()
        ) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "src length must equal kh*kw*i*o")
        }
        val dst = FloatArray(src.size)
        val status = if (src.isEmpty()) {
            synop_translate_transpose_hwio_to_oihw_f32(
                null,
                kh.convert<size_t>(),
                kw.convert<size_t>(),
                i.convert<size_t>(),
                o.convert<size_t>(),
                null,
                0.convert<size_t>(),
            )
        } else {
            src.usePinned { srcPin ->
                dst.usePinned { dstPin ->
                    synop_translate_transpose_hwio_to_oihw_f32(
                        srcPin.addressOf(0),
                        kh.convert<size_t>(),
                        kw.convert<size_t>(),
                        i.convert<size_t>(),
                        o.convert<size_t>(),
                        dstPin.addressOf(0),
                        dst.size.convert<size_t>(),
                    )
                }
            }
        }
        return if (status != SYNOP_OK) nativeTranslateErr(status) else SynopResult.Ok(dst)
    }

    actual fun splitFusedQkvF32(
        src: FloatArray,
        qDim: Int,
        kDim: Int,
        vDim: Int,
        inDim: Int,
    ): SynopResult<KmpSplitQkvResult> {
        if (qDim < 0 || kDim < 0 || vDim < 0 || inDim < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "QKV dimensions must be >= 0")
        }
        val qLen = qDim.toLong() * inDim.toLong()
        val kLen = kDim.toLong() * inDim.toLong()
        val vLen = vDim.toLong() * inDim.toLong()
        if (qLen + kLen + vLen != src.size.toLong()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "src length must equal (qDim + kDim + vDim) * inDim",
            )
        }
        val q = FloatArray(qLen.toInt())
        val k = FloatArray(kLen.toInt())
        val v = FloatArray(vLen.toInt())
        val status = src.usePinned { srcPin ->
            q.usePinned { qPin ->
                k.usePinned { kPin ->
                    v.usePinned { vPin ->
                        synop_translate_split_fused_qkv_f32(
                            if (src.isEmpty()) null else srcPin.addressOf(0),
                            qDim.convert<size_t>(),
                            kDim.convert<size_t>(),
                            vDim.convert<size_t>(),
                            inDim.convert<size_t>(),
                            if (q.isEmpty()) null else qPin.addressOf(0),
                            if (k.isEmpty()) null else kPin.addressOf(0),
                            if (v.isEmpty()) null else vPin.addressOf(0),
                        )
                    }
                }
            }
        }
        return if (status != SYNOP_OK) {
            nativeTranslateErr(status)
        } else {
            SynopResult.Ok(KmpSplitQkvResult(q = q, k = k, v = v))
        }
    }

    actual fun fuseQkvF32(
        q: FloatArray,
        k: FloatArray,
        v: FloatArray,
        qDim: Int,
        kDim: Int,
        vDim: Int,
        inDim: Int,
    ): SynopResult<FloatArray> {
        if (qDim < 0 || kDim < 0 || vDim < 0 || inDim < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "QKV dimensions must be >= 0")
        }
        val qLen = qDim.toLong() * inDim.toLong()
        val kLen = kDim.toLong() * inDim.toLong()
        val vLen = vDim.toLong() * inDim.toLong()
        if (q.size.toLong() != qLen || k.size.toLong() != kLen || v.size.toLong() != vLen) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "q/k/v lengths must match qDim/kDim/vDim * inDim",
            )
        }
        val dst = FloatArray((qLen + kLen + vLen).toInt())
        val status = q.usePinned { qPin ->
            k.usePinned { kPin ->
                v.usePinned { vPin ->
                    dst.usePinned { dstPin ->
                        synop_translate_fuse_qkv_f32(
                            if (q.isEmpty()) null else qPin.addressOf(0),
                            if (k.isEmpty()) null else kPin.addressOf(0),
                            if (v.isEmpty()) null else vPin.addressOf(0),
                            qDim.convert<size_t>(),
                            kDim.convert<size_t>(),
                            vDim.convert<size_t>(),
                            inDim.convert<size_t>(),
                            if (dst.isEmpty()) null else dstPin.addressOf(0),
                            dst.size.convert<size_t>(),
                        )
                    }
                }
            }
        }
        return if (status != SYNOP_OK) nativeTranslateErr(status) else SynopResult.Ok(dst)
    }

    actual fun ropeInterleavedToHalfF32(
        src: FloatArray,
        numHeads: Int,
        headDim: Int,
        inDim: Int,
    ): SynopResult<FloatArray> {
        if (numHeads < 0 || headDim < 0 || inDim < 0 ||
            numHeads.toLong() * headDim.toLong() * inDim.toLong() != src.size.toLong()
        ) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "src length must equal numHeads*headDim*inDim",
            )
        }
        val dst = FloatArray(src.size)
        val status = if (src.isEmpty()) {
            synop_translate_rope_interleaved_to_half_f32(
                null,
                numHeads.convert<size_t>(),
                headDim.convert<size_t>(),
                inDim.convert<size_t>(),
                null,
                0.convert<size_t>(),
            )
        } else {
            src.usePinned { srcPin ->
                dst.usePinned { dstPin ->
                    synop_translate_rope_interleaved_to_half_f32(
                        srcPin.addressOf(0),
                        numHeads.convert<size_t>(),
                        headDim.convert<size_t>(),
                        inDim.convert<size_t>(),
                        dstPin.addressOf(0),
                        dst.size.convert<size_t>(),
                    )
                }
            }
        }
        return if (status != SYNOP_OK) nativeTranslateErr(status) else SynopResult.Ok(dst)
    }

    actual fun ropeHalfToInterleavedF32(
        src: FloatArray,
        numHeads: Int,
        headDim: Int,
        inDim: Int,
    ): SynopResult<FloatArray> {
        if (numHeads < 0 || headDim < 0 || inDim < 0 ||
            numHeads.toLong() * headDim.toLong() * inDim.toLong() != src.size.toLong()
        ) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "src length must equal numHeads*headDim*inDim",
            )
        }
        val dst = FloatArray(src.size)
        val status = if (src.isEmpty()) {
            synop_translate_rope_half_to_interleaved_f32(
                null,
                numHeads.convert<size_t>(),
                headDim.convert<size_t>(),
                inDim.convert<size_t>(),
                null,
                0.convert<size_t>(),
            )
        } else {
            src.usePinned { srcPin ->
                dst.usePinned { dstPin ->
                    synop_translate_rope_half_to_interleaved_f32(
                        srcPin.addressOf(0),
                        numHeads.convert<size_t>(),
                        headDim.convert<size_t>(),
                        inDim.convert<size_t>(),
                        dstPin.addressOf(0),
                        dst.size.convert<size_t>(),
                    )
                }
            }
        }
        return if (status != SYNOP_OK) nativeTranslateErr(status) else SynopResult.Ok(dst)
    }

    actual fun verifyEquivalenceF32(
        sourceOut: FloatArray,
        targetOut: FloatArray,
        rtol: Double,
        atol: Double,
    ): SynopResult<KmpEquivalenceReport> = memScoped {
        if (sourceOut.size != targetOut.size) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "sourceOut length (${sourceOut.size}) != targetOut length (${targetOut.size})",
            )
        }
        val report = alloc<SynopEquivalenceReport>()
        val status = if (sourceOut.isEmpty()) {
            synop_translate_verify_equivalence_f32(
                null,
                null,
                0.convert<size_t>(),
                rtol,
                atol,
                report.ptr,
            )
        } else {
            sourceOut.usePinned { srcPin ->
                targetOut.usePinned { tgtPin ->
                    synop_translate_verify_equivalence_f32(
                        srcPin.addressOf(0),
                        tgtPin.addressOf(0),
                        sourceOut.size.convert<size_t>(),
                        rtol,
                        atol,
                        report.ptr,
                    )
                }
            }
        }
        if (status != SYNOP_OK) {
            nativeTranslateErr(status)
        } else {
            SynopResult.Ok(
                KmpEquivalenceReport(
                    passed = report.passed != 0u,
                    numElements = report.num_elements.toLong(),
                    nonFiniteCount = report.non_finite_count.toLong(),
                    maxAbsErr = report.max_abs_err,
                    maxRelErr = report.max_rel_err,
                    cosineSimilarity = report.cosine_similarity,
                ),
            )
        }
    }

    actual fun certifyModelHub(
        irJson: String,
        batchDims: LongArray,
        seed: Long,
        includeJson: Boolean,
    ): SynopResult<KmpHubCertResult> = memScoped {
        for (d in batchDims) {
            if (d < 0L) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "batchDims entries must be >= 0")
            }
        }
        val dimsBuf = if (batchDims.isEmpty()) null else allocArray<size_tVar>(batchDims.size)
        if (dimsBuf != null) {
            for (idx in batchDims.indices) {
                dimsBuf[idx] = batchDims[idx].convert<size_t>()
            }
        }
        val summary = alloc<SynopHubCertSummary>()
        val jsonSlot = if (includeJson) alloc<CPointerVar<ByteVar>>() else null
        if (jsonSlot != null) {
            jsonSlot.value = null
        }
        try {
            val status = synop_translate_certify_model_hub(
                irJson,
                dimsBuf,
                batchDims.size.convert<size_t>(),
                seed.toULong(),
                summary.ptr,
                jsonSlot?.ptr,
            )
            if (status != SYNOP_OK) {
                nativeTranslateErr(status)
            } else {
                SynopResult.Ok(
                    KmpHubCertResult(
                        certified = summary.certified != 0u,
                        allFinite = summary.all_finite != 0u,
                        gradCheckPassed = summary.grad_check_passed != 0u,
                        normHasCritical = summary.norm_has_critical != 0u,
                        dimsTestedCount = summary.dims_tested_count.toLong(),
                        gradMaxRelErr = summary.grad_max_rel_err,
                        reportJson = jsonSlot?.value?.toKString() ?: "",
                    ),
                )
            }
        } finally {
            jsonSlot?.value?.let { synop_string_free(it) }
        }
    }

    actual fun listRewriteOpsJson(): SynopResult<String> = withOwnedCString { slot ->
        synop_translate_list_rewrite_ops_json(slot.ptr)
    }

    actual fun symbolThroughHubJson(
        sourceDialect: String,
        symbol: String,
        targetDialect: String,
    ): SynopResult<String> = withOwnedCString { slot ->
        synop_translate_symbol_through_hub_json(sourceDialect, symbol, targetDialect, slot.ptr)
    }

    actual fun kwargThroughHubJson(
        sourceDialect: String,
        canonicalOp: String,
        kwarg: String,
        targetDialect: String,
    ): SynopResult<String> = withOwnedCString { slot ->
        synop_translate_kwarg_through_hub_json(
            sourceDialect,
            canonicalOp,
            kwarg,
            targetDialect,
            slot.ptr,
        )
    }
}
