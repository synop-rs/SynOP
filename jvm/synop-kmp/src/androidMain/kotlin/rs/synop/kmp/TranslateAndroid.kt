package rs.synop.kmp

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

private const val ANDROID_DIALECTS_JSON: String =
    """["synop_rust","synop_python","pytorch","huggingface","jax_flax_linen","jax_flax_nnx","jax_pure"]"""

private const val ANDROID_HF_FAMILIES_JSON: String =
    """["llama","qwen3","gemma3","deepseek_v3","mixtral","mamba2","vit","whisper","flux"]"""

private const val ANDROID_HUB_UNAVAILABLE_MSG: String =
    "Full SynOP Central Hub IR transpiler/certifier requires native libsynop_ffi desktop/iOS runtime"

/**
 * Android ART `actual` implementation of [SynopTranslateKmp] providing exact pure-Kotlin
 * implementations of all weight/layout transpositions (2D, 4D OIHW<->HWIO, QKV fuse/split,
 * RoPE interleaved<->split-half), numerical equivalence verification, and dialect/family
 * catalogs compatible with JVM 17 / Android ART without requiring Panama FFM.
 */
actual object SynopTranslateKmp {
    actual fun supportedDialectsJson(): SynopResult<String> =
        SynopResult.Ok(ANDROID_DIALECTS_JSON)

    actual fun supportedHfFamiliesJson(): SynopResult<String> =
        SynopResult.Ok(ANDROID_HF_FAMILIES_JSON)

    actual fun ingestHfConfig(
        configJson: String,
        modelNameOpt: String?,
    ): SynopResult<String> {
        if (configJson.isBlank()) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "configJson must not be blank")
        }
        return SynopResult.err(SynopStatus.ERR_COMPUTE, ANDROID_HUB_UNAVAILABLE_MSG)
    }

    actual fun purifyAndVerify(irJson: String): SynopResult<String> {
        if (irJson.isBlank()) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "irJson must not be blank")
        }
        return SynopResult.err(SynopStatus.ERR_COMPUTE, ANDROID_HUB_UNAVAILABLE_MSG)
    }

    actual fun transpileIr(
        irJson: String,
        targetDialect: String,
    ): SynopResult<String> {
        if (irJson.isBlank() || targetDialect.isBlank()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "irJson and targetDialect must not be blank",
            )
        }
        return SynopResult.err(SynopStatus.ERR_COMPUTE, ANDROID_HUB_UNAVAILABLE_MSG)
    }

    actual fun transpileHfConfig(
        configJson: String,
        targetDialect: String,
        modelNameOpt: String?,
    ): SynopResult<String> {
        if (configJson.isBlank() || targetDialect.isBlank()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "configJson and targetDialect must not be blank",
            )
        }
        return SynopResult.err(SynopStatus.ERR_COMPUTE, ANDROID_HUB_UNAVAILABLE_MSG)
    }

    actual fun weaveAll(irJson: String): SynopResult<String> {
        if (irJson.isBlank()) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "irJson must not be blank")
        }
        return SynopResult.err(SynopStatus.ERR_COMPUTE, ANDROID_HUB_UNAVAILABLE_MSG)
    }

    actual fun buildWeightPlan(
        irJson: String,
        targetDialect: String,
    ): SynopResult<KmpWeightPlanResult> {
        if (irJson.isBlank() || targetDialect.isBlank()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "irJson and targetDialect must not be blank",
            )
        }
        return SynopResult.err(SynopStatus.ERR_COMPUTE, ANDROID_HUB_UNAVAILABLE_MSG)
    }

    actual fun transpose2dF32(
        src: FloatArray,
        rows: Int,
        cols: Int,
    ): SynopResult<FloatArray> {
        if (rows < 0 || cols < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "rows and cols must be >= 0")
        }
        val expected = rows.toLong() * cols.toLong()
        if (expected != src.size.toLong()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "src length (${src.size}) != rows*cols ($expected)",
            )
        }
        val dst = FloatArray(src.size)
        for (r in 0 until rows) {
            for (c in 0 until cols) {
                dst[c * rows + r] = src[r * cols + c]
            }
        }
        return SynopResult.Ok(dst)
    }

    actual fun transposeOihwToHwioF32(
        src: FloatArray,
        o: Int,
        i: Int,
        kh: Int,
        kw: Int,
    ): SynopResult<FloatArray> {
        if (o < 0 || i < 0 || kh < 0 || kw < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "4D dimensions must be >= 0")
        }
        val expected = o.toLong() * i.toLong() * kh.toLong() * kw.toLong()
        if (expected != src.size.toLong()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "src length (${src.size}) != o*i*kh*kw ($expected)",
            )
        }
        val dst = FloatArray(src.size)
        for (oo in 0 until o) {
            for (ii in 0 until i) {
                for (h in 0 until kh) {
                    for (w in 0 until kw) {
                        val srcIdx = (((oo * i + ii) * kh + h) * kw) + w
                        val dstIdx = (((h * kw + w) * i + ii) * o) + oo
                        dst[dstIdx] = src[srcIdx]
                    }
                }
            }
        }
        return SynopResult.Ok(dst)
    }

    actual fun transposeHwioToOihwF32(
        src: FloatArray,
        kh: Int,
        kw: Int,
        i: Int,
        o: Int,
    ): SynopResult<FloatArray> {
        if (kh < 0 || kw < 0 || i < 0 || o < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "4D dimensions must be >= 0")
        }
        val expected = kh.toLong() * kw.toLong() * i.toLong() * o.toLong()
        if (expected != src.size.toLong()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "src length (${src.size}) != kh*kw*i*o ($expected)",
            )
        }
        val dst = FloatArray(src.size)
        for (h in 0 until kh) {
            for (w in 0 until kw) {
                for (ii in 0 until i) {
                    for (oo in 0 until o) {
                        val srcIdx = (((h * kw + w) * i + ii) * o) + oo
                        val dstIdx = (((oo * i + ii) * kh + h) * kw) + w
                        dst[dstIdx] = src[srcIdx]
                    }
                }
            }
        }
        return SynopResult.Ok(dst)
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
        val total = qLen + kLen + vLen
        if (total != src.size.toLong()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "src length (${src.size}) != (qDim+kDim+vDim)*inDim ($total)",
            )
        }
        val qEnd = qLen.toInt()
        val kEnd = qEnd + kLen.toInt()
        val q = src.copyOfRange(0, qEnd)
        val k = src.copyOfRange(qEnd, kEnd)
        val v = src.copyOfRange(kEnd, src.size)
        return SynopResult.Ok(KmpSplitQkvResult(q = q, k = k, v = v))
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
        val dst = FloatArray(q.size + k.size + v.size)
        q.copyInto(dst, 0)
        k.copyInto(dst, q.size)
        v.copyInto(dst, q.size + k.size)
        return SynopResult.Ok(dst)
    }

    actual fun ropeInterleavedToHalfF32(
        src: FloatArray,
        numHeads: Int,
        headDim: Int,
        inDim: Int,
    ): SynopResult<FloatArray> {
        if (numHeads < 0 || headDim < 0 || inDim < 0 || headDim % 2 != 0) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "numHeads/headDim/inDim must be >= 0 and headDim must be even",
            )
        }
        val expected = numHeads.toLong() * headDim.toLong() * inDim.toLong()
        if (expected != src.size.toLong()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "src length (${src.size}) != numHeads*headDim*inDim ($expected)",
            )
        }
        val half = headDim / 2
        val dst = FloatArray(src.size)
        for (h in 0 until numHeads) {
            val headBase = h * headDim
            for (pair in 0 until half) {
                val evenSrcRow = headBase + 2 * pair
                val oddSrcRow = headBase + 2 * pair + 1
                val firstDstRow = headBase + pair
                val secondDstRow = headBase + half + pair
                src.copyInto(dst, firstDstRow * inDim, evenSrcRow * inDim, (evenSrcRow + 1) * inDim)
                src.copyInto(dst, secondDstRow * inDim, oddSrcRow * inDim, (oddSrcRow + 1) * inDim)
            }
        }
        return SynopResult.Ok(dst)
    }

    actual fun ropeHalfToInterleavedF32(
        src: FloatArray,
        numHeads: Int,
        headDim: Int,
        inDim: Int,
    ): SynopResult<FloatArray> {
        if (numHeads < 0 || headDim < 0 || inDim < 0 || headDim % 2 != 0) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "numHeads/headDim/inDim must be >= 0 and headDim must be even",
            )
        }
        val expected = numHeads.toLong() * headDim.toLong() * inDim.toLong()
        if (expected != src.size.toLong()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "src length (${src.size}) != numHeads*headDim*inDim ($expected)",
            )
        }
        val half = headDim / 2
        val dst = FloatArray(src.size)
        for (h in 0 until numHeads) {
            val headBase = h * headDim
            for (pair in 0 until half) {
                val firstSrcRow = headBase + pair
                val secondSrcRow = headBase + half + pair
                val evenDstRow = headBase + 2 * pair
                val oddDstRow = headBase + 2 * pair + 1
                src.copyInto(dst, evenDstRow * inDim, firstSrcRow * inDim, (firstSrcRow + 1) * inDim)
                src.copyInto(dst, oddDstRow * inDim, secondSrcRow * inDim, (secondSrcRow + 1) * inDim)
            }
        }
        return SynopResult.Ok(dst)
    }

    actual fun verifyEquivalenceF32(
        sourceOut: FloatArray,
        targetOut: FloatArray,
        rtol: Double,
        atol: Double,
    ): SynopResult<KmpEquivalenceReport> {
        if (sourceOut.size != targetOut.size) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "sourceOut length (${sourceOut.size}) != targetOut length (${targetOut.size})",
            )
        }
        if (rtol < 0.0 || atol < 0.0 || !rtol.isFinite() || !atol.isFinite()) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "rtol and atol must be finite >= 0")
        }
        var nonFiniteCount = 0L
        var maxAbsErr = 0.0
        var maxRelErr = 0.0
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        var allWithinTol = true
        for (idx in sourceOut.indices) {
            val a = sourceOut[idx].toDouble()
            val b = targetOut[idx].toDouble()
            if (!a.isFinite() || !b.isFinite()) {
                nonFiniteCount++
                allWithinTol = false
                continue
            }
            val absErr = abs(a - b)
            val denom = max(abs(a), 1e-12)
            val relErr = absErr / denom
            if (absErr > maxAbsErr) maxAbsErr = absErr
            if (relErr > maxRelErr) maxRelErr = relErr
            if (absErr > atol + rtol * abs(a)) {
                allWithinTol = false
            }
            dot += a * b
            normA += a * a
            normB += b * b
        }
        val cosine = if (nonFiniteCount > 0L) {
            Double.NaN
        } else if (normA == 0.0 && normB == 0.0) {
            1.0
        } else if (normA == 0.0 || normB == 0.0) {
            0.0
        } else {
            dot / (sqrt(normA) * sqrt(normB))
        }
        val passed = allWithinTol && nonFiniteCount == 0L
        return SynopResult.Ok(
            KmpEquivalenceReport(
                passed = passed,
                numElements = sourceOut.size.toLong(),
                nonFiniteCount = nonFiniteCount,
                maxAbsErr = maxAbsErr,
                maxRelErr = maxRelErr,
                cosineSimilarity = cosine,
            ),
        )
    }

    actual fun certifyModelHub(
        irJson: String,
        batchDims: LongArray,
        seed: Long,
        includeJson: Boolean,
    ): SynopResult<KmpHubCertResult> {
        if (irJson.isBlank() || batchDims.isEmpty()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "irJson and batchDims must not be empty",
            )
        }
        return SynopResult.err(SynopStatus.ERR_COMPUTE, ANDROID_HUB_UNAVAILABLE_MSG)
    }

    actual fun listRewriteOpsJson(): SynopResult<String> =
        SynopResult.err(SynopStatus.ERR_COMPUTE, ANDROID_HUB_UNAVAILABLE_MSG)

    actual fun symbolThroughHubJson(
        sourceDialect: String,
        symbol: String,
        targetDialect: String,
    ): SynopResult<String> {
        if (sourceDialect.isBlank() || symbol.isBlank() || targetDialect.isBlank()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "sourceDialect, symbol, and targetDialect must not be blank",
            )
        }
        return SynopResult.err(SynopStatus.ERR_COMPUTE, ANDROID_HUB_UNAVAILABLE_MSG)
    }

    actual fun kwargThroughHubJson(
        sourceDialect: String,
        canonicalOp: String,
        kwarg: String,
        targetDialect: String,
    ): SynopResult<String> {
        if (sourceDialect.isBlank() || canonicalOp.isBlank() || kwarg.isBlank() || targetDialect.isBlank()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "sourceDialect, canonicalOp, kwarg, and targetDialect must not be blank",
            )
        }
        return SynopResult.err(SynopStatus.ERR_COMPUTE, ANDROID_HUB_UNAVAILABLE_MSG)
    }
}
