package rs.synop.kmp

/**
 * Numerical equivalence verification result mirroring `SynopEquivalenceReport` (48 bytes, align 8).
 */
data class KmpEquivalenceReport(
    val passed: Boolean,
    val numElements: Long,
    val nonFiniteCount: Long,
    val maxAbsErr: Double,
    val maxRelErr: Double,
    val cosineSimilarity: Double,
)

/**
 * Live Central Hub model certification result mirroring `SynopHubCertSummary` (32 bytes, align 8)
 * plus optional full RFC 8259 JSON report.
 */
data class KmpHubCertResult(
    val certified: Boolean,
    val allFinite: Boolean,
    val gradCheckPassed: Boolean,
    val normHasCritical: Boolean,
    val dimsTestedCount: Long,
    val gradMaxRelErr: Double,
    val reportJson: String,
)

/**
 * Weight remapping plan JSON and standalone Python safetensors remapping script produced by
 * `synop_translate_build_weight_plan`.
 */
data class KmpWeightPlanResult(
    val planJson: String,
    val pythonScript: String,
)

/**
 * Split `(Q, K, V)` weight projection buffers produced by `synop_translate_split_fused_qkv_f32`.
 */
data class KmpSplitQkvResult(
    val q: FloatArray,
    val k: FloatArray,
    val v: FloatArray,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is KmpSplitQkvResult) return false
        return q.contentEquals(other.q) &&
            k.contentEquals(other.k) &&
            v.contentEquals(other.v)
    }

    override fun hashCode(): Int {
        var result = q.contentHashCode()
        result = 31 * result + k.contentHashCode()
        result = 31 * result + v.contentHashCode()
        return result
    }
}

/**
 * Multiplatform Interop Axis 1 (`synop-translate`) entry point covering all 20 C99 ABI symbols
 * declared in `cpp/include/synop/synop_c_translate.h`.
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `rs.synop.translate.SynopTranslate`)
 * - `androidMain`: Android ART pure-Kotlin layout/equivalence kernels + structured fallback
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop.synop_translate_*`)
 */
expect object SynopTranslateKmp {
    fun supportedDialectsJson(): SynopResult<String>

    fun supportedHfFamiliesJson(): SynopResult<String>

    fun ingestHfConfig(
        configJson: String,
        modelNameOpt: String? = null,
    ): SynopResult<String>

    fun purifyAndVerify(irJson: String): SynopResult<String>

    fun transpileIr(
        irJson: String,
        targetDialect: String,
    ): SynopResult<String>

    fun transpileHfConfig(
        configJson: String,
        targetDialect: String,
        modelNameOpt: String? = null,
    ): SynopResult<String>

    fun weaveAll(irJson: String): SynopResult<String>

    fun buildWeightPlan(
        irJson: String,
        targetDialect: String,
    ): SynopResult<KmpWeightPlanResult>

    fun transpose2dF32(
        src: FloatArray,
        rows: Int,
        cols: Int,
    ): SynopResult<FloatArray>

    fun transposeOihwToHwioF32(
        src: FloatArray,
        o: Int,
        i: Int,
        kh: Int,
        kw: Int,
    ): SynopResult<FloatArray>

    fun transposeHwioToOihwF32(
        src: FloatArray,
        kh: Int,
        kw: Int,
        i: Int,
        o: Int,
    ): SynopResult<FloatArray>

    fun splitFusedQkvF32(
        src: FloatArray,
        qDim: Int,
        kDim: Int,
        vDim: Int,
        inDim: Int,
    ): SynopResult<KmpSplitQkvResult>

    fun fuseQkvF32(
        q: FloatArray,
        k: FloatArray,
        v: FloatArray,
        qDim: Int,
        kDim: Int,
        vDim: Int,
        inDim: Int,
    ): SynopResult<FloatArray>

    fun ropeInterleavedToHalfF32(
        src: FloatArray,
        numHeads: Int,
        headDim: Int,
        inDim: Int,
    ): SynopResult<FloatArray>

    fun ropeHalfToInterleavedF32(
        src: FloatArray,
        numHeads: Int,
        headDim: Int,
        inDim: Int,
    ): SynopResult<FloatArray>

    fun verifyEquivalenceF32(
        sourceOut: FloatArray,
        targetOut: FloatArray,
        rtol: Double = 1e-4,
        atol: Double = 1e-5,
    ): SynopResult<KmpEquivalenceReport>

    fun certifyModelHub(
        irJson: String,
        batchDims: LongArray,
        seed: Long = 1337L,
        includeJson: Boolean = true,
    ): SynopResult<KmpHubCertResult>

    fun listRewriteOpsJson(): SynopResult<String>

    fun symbolThroughHubJson(
        sourceDialect: String,
        symbol: String,
        targetDialect: String,
    ): SynopResult<String>

    fun kwargThroughHubJson(
        sourceDialect: String,
        canonicalOp: String,
        kwarg: String,
        targetDialect: String,
    ): SynopResult<String>
}
