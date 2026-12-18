package rs.synop.kmp

import rs.synop.safety.SynopError as JavaSynopError
import rs.synop.safety.SynopResult as JavaSynopResult
import rs.synop.translate.SynopTranslate as JavaSynopTranslate

private fun JavaSynopError.toKmpTranslateError(): SynopError =
    SynopError(SynopStatus.fromCode(status().code()), message())

private fun <T, U> JavaSynopResult<T>.mapTranslate(transform: (T) -> U): SynopResult<U> =
    if (isOk) {
        SynopResult.Ok(transform(unwrap()))
    } else {
        SynopResult.Err(error().toKmpTranslateError())
    }

/**
 * JVM `actual` implementation of [SynopTranslateKmp] delegating directly to Java 23 Panama FFM
 * (`:synop-java` `rs.synop.translate.SynopTranslate`).
 */
actual object SynopTranslateKmp {
    actual fun supportedDialectsJson(): SynopResult<String> =
        JavaSynopTranslate.supportedDialectsJson().mapTranslate { it }

    actual fun supportedHfFamiliesJson(): SynopResult<String> =
        JavaSynopTranslate.supportedHfFamiliesJson().mapTranslate { it }

    actual fun ingestHfConfig(
        configJson: String,
        modelNameOpt: String?,
    ): SynopResult<String> =
        JavaSynopTranslate.ingestHfConfig(configJson, modelNameOpt).mapTranslate { it }

    actual fun purifyAndVerify(irJson: String): SynopResult<String> =
        JavaSynopTranslate.purifyAndVerify(irJson).mapTranslate { it }

    actual fun transpileIr(
        irJson: String,
        targetDialect: String,
    ): SynopResult<String> =
        JavaSynopTranslate.transpileIr(irJson, targetDialect).mapTranslate { it }

    actual fun transpileHfConfig(
        configJson: String,
        targetDialect: String,
        modelNameOpt: String?,
    ): SynopResult<String> =
        JavaSynopTranslate.transpileHfConfig(configJson, targetDialect, modelNameOpt)
            .mapTranslate { it }

    actual fun weaveAll(irJson: String): SynopResult<String> =
        JavaSynopTranslate.weaveAll(irJson).mapTranslate { it }

    actual fun buildWeightPlan(
        irJson: String,
        targetDialect: String,
    ): SynopResult<KmpWeightPlanResult> =
        JavaSynopTranslate.buildWeightPlan(irJson, targetDialect).mapTranslate { r ->
            KmpWeightPlanResult(planJson = r.planJson(), pythonScript = r.pythonScript())
        }

    actual fun transpose2dF32(
        src: FloatArray,
        rows: Int,
        cols: Int,
    ): SynopResult<FloatArray> =
        JavaSynopTranslate.transpose2dF32(src, rows, cols).mapTranslate { it }

    actual fun transposeOihwToHwioF32(
        src: FloatArray,
        o: Int,
        i: Int,
        kh: Int,
        kw: Int,
    ): SynopResult<FloatArray> =
        JavaSynopTranslate.transposeOihwToHwioF32(src, o, i, kh, kw).mapTranslate { it }

    actual fun transposeHwioToOihwF32(
        src: FloatArray,
        kh: Int,
        kw: Int,
        i: Int,
        o: Int,
    ): SynopResult<FloatArray> =
        JavaSynopTranslate.transposeHwioToOihwF32(src, kh, kw, i, o).mapTranslate { it }

    actual fun splitFusedQkvF32(
        src: FloatArray,
        qDim: Int,
        kDim: Int,
        vDim: Int,
        inDim: Int,
    ): SynopResult<KmpSplitQkvResult> =
        JavaSynopTranslate.splitFusedQkvF32(src, qDim, kDim, vDim, inDim).mapTranslate { r ->
            KmpSplitQkvResult(q = r.q(), k = r.k(), v = r.v())
        }

    actual fun fuseQkvF32(
        q: FloatArray,
        k: FloatArray,
        v: FloatArray,
        qDim: Int,
        kDim: Int,
        vDim: Int,
        inDim: Int,
    ): SynopResult<FloatArray> =
        JavaSynopTranslate.fuseQkvF32(q, k, v, qDim, kDim, vDim, inDim).mapTranslate { it }

    actual fun ropeInterleavedToHalfF32(
        src: FloatArray,
        numHeads: Int,
        headDim: Int,
        inDim: Int,
    ): SynopResult<FloatArray> =
        JavaSynopTranslate.ropeInterleavedToHalfF32(src, numHeads, headDim, inDim)
            .mapTranslate { it }

    actual fun ropeHalfToInterleavedF32(
        src: FloatArray,
        numHeads: Int,
        headDim: Int,
        inDim: Int,
    ): SynopResult<FloatArray> =
        JavaSynopTranslate.ropeHalfToInterleavedF32(src, numHeads, headDim, inDim)
            .mapTranslate { it }

    actual fun verifyEquivalenceF32(
        sourceOut: FloatArray,
        targetOut: FloatArray,
        rtol: Double,
        atol: Double,
    ): SynopResult<KmpEquivalenceReport> =
        JavaSynopTranslate.verifyEquivalenceF32(sourceOut, targetOut, rtol, atol).mapTranslate { r ->
            KmpEquivalenceReport(
                passed = r.passed(),
                numElements = r.numElements(),
                nonFiniteCount = r.nonFiniteCount(),
                maxAbsErr = r.maxAbsErr(),
                maxRelErr = r.maxRelErr(),
                cosineSimilarity = r.cosineSimilarity(),
            )
        }

    actual fun certifyModelHub(
        irJson: String,
        batchDims: LongArray,
        seed: Long,
        includeJson: Boolean,
    ): SynopResult<KmpHubCertResult> =
        JavaSynopTranslate.certifyModelHub(irJson, batchDims, seed, includeJson).mapTranslate { r ->
            KmpHubCertResult(
                certified = r.certified(),
                allFinite = r.allFinite(),
                gradCheckPassed = r.gradCheckPassed(),
                normHasCritical = r.normHasCritical(),
                dimsTestedCount = r.dimsTestedCount(),
                gradMaxRelErr = r.gradMaxRelErr(),
                reportJson = r.reportJson(),
            )
        }

    actual fun listRewriteOpsJson(): SynopResult<String> =
        JavaSynopTranslate.listRewriteOpsJson().mapTranslate { it }

    actual fun symbolThroughHubJson(
        sourceDialect: String,
        symbol: String,
        targetDialect: String,
    ): SynopResult<String> =
        JavaSynopTranslate.symbolThroughHubJson(sourceDialect, symbol, targetDialect)
            .mapTranslate { it }

    actual fun kwargThroughHubJson(
        sourceDialect: String,
        canonicalOp: String,
        kwarg: String,
        targetDialect: String,
    ): SynopResult<String> =
        JavaSynopTranslate.kwargThroughHubJson(sourceDialect, canonicalOp, kwarg, targetDialect)
            .mapTranslate { it }
}
