package rs.synop.kmp

/**
 * Finite-difference stencil selector mirroring `SYNOP_FD_*` in `synop_c_diagnostics.h`.
 */
enum class FiniteDiffMethodKmp(val code: UInt) {
    FORWARD_1ST(0u),
    CENTRAL_2ND(1u),
    RICHARDSON_4TH(2u),
    ;

    companion object {
        fun fromCode(code: Int): FiniteDiffMethodKmp = when (code) {
            0 -> FORWARD_1ST
            1 -> CENTRAL_2ND
            2 -> RICHARDSON_4TH
            else -> throw IllegalArgumentException("Unknown FiniteDiffMethodKmp code: $code")
        }
    }
}

/**
 * Spectral summary of a Jacobian matrix (`SynopJacobianSpectrumInfo` + extracted singular values).
 */
data class JacobianSpectrumKmp(
    val inDim: Long,
    val outDim: Long,
    val sigmaMax: Double,
    val sigmaMin: Double,
    val conditionNumber: Double,
    val frobeniusNormSq: Double,
    val frobeniusNorm: Double,
    val meanSquaredGainChi1: Double,
    val stableRank: Double,
    val effectiveRank: Double,
    val singularValues: DoubleArray,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is JacobianSpectrumKmp) return false
        return inDim == other.inDim &&
            outDim == other.outDim &&
            sigmaMax == other.sigmaMax &&
            sigmaMin == other.sigmaMin &&
            conditionNumber == other.conditionNumber &&
            frobeniusNormSq == other.frobeniusNormSq &&
            frobeniusNorm == other.frobeniusNorm &&
            meanSquaredGainChi1 == other.meanSquaredGainChi1 &&
            stableRank == other.stableRank &&
            effectiveRank == other.effectiveRank &&
            singularValues.contentEquals(other.singularValues)
    }

    override fun hashCode(): Int {
        var result = inDim.hashCode()
        result = 31 * result + outDim.hashCode()
        result = 31 * result + sigmaMax.hashCode()
        result = 31 * result + sigmaMin.hashCode()
        result = 31 * result + conditionNumber.hashCode()
        result = 31 * result + frobeniusNormSq.hashCode()
        result = 31 * result + frobeniusNorm.hashCode()
        result = 31 * result + meanSquaredGainChi1.hashCode()
        result = 31 * result + stableRank.hashCode()
        result = 31 * result + effectiveRank.hashCode()
        result = 31 * result + singularValues.contentHashCode()
        return result
    }
}

/**
 * Scalar finite-difference gradient check summary (`SynopGradCheckInfo` + numeric gradient).
 */
data class GradCheckResultKmp(
    val numElements: Long,
    val worstIndex: Long,
    val nonFiniteCount: Long,
    val maxAbsErr: Double,
    val maxRelErr: Double,
    val meanAbsErr: Double,
    val passed: Boolean,
    val method: FiniteDiffMethodKmp,
    val numericGrad: DoubleArray,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is GradCheckResultKmp) return false
        return numElements == other.numElements &&
            worstIndex == other.worstIndex &&
            nonFiniteCount == other.nonFiniteCount &&
            maxAbsErr == other.maxAbsErr &&
            maxRelErr == other.maxRelErr &&
            meanAbsErr == other.meanAbsErr &&
            passed == other.passed &&
            method == other.method &&
            numericGrad.contentEquals(other.numericGrad)
    }

    override fun hashCode(): Int {
        var result = numElements.hashCode()
        result = 31 * result + worstIndex.hashCode()
        result = 31 * result + nonFiniteCount.hashCode()
        result = 31 * result + maxAbsErr.hashCode()
        result = 31 * result + maxRelErr.hashCode()
        result = 31 * result + meanAbsErr.hashCode()
        result = 31 * result + passed.hashCode()
        result = 31 * result + method.hashCode()
        result = 31 * result + numericGrad.contentHashCode()
        return result
    }
}

/**
 * Exact 1D/2D tensor norm, sparsity, FP8 E4M3 headroom, and spectral summary
 * (`SynopTensorNormInfo`). `spectralNorm` and `stableRank` are `-1.0` for 1D inputs.
 */
data class TensorNormMetricsKmp(
    val numel: Long,
    val nanCount: Long,
    val posInfCount: Long,
    val negInfCount: Long,
    val l1Norm: Double,
    val l2Norm: Double,
    val linfNorm: Double,
    val rmsNorm: Double,
    val crestFactor: Double,
    val zeroFraction: Double,
    val subnormalFraction: Double,
    val fp8E4m3HeadroomDb: Double,
    val spectralNorm: Double,
    val stableRank: Double,
) {
    val hasSpectralNorm: Boolean
        get() = spectralNorm >= 0.0
}

/**
 * Multiplatform Layer 3b Deep Diagnostics entry point (`synop_c_diagnostics.h`).
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `rs.synop.diagnostics.*`)
 * - `androidMain`: Android ART pure-Kotlin exact diagnostics kernels
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop.synop_diag_*`)
 */
expect object SynopDiagnostics {
    /**
     * Exact cyclic Jacobi SVD spectral analysis of a row-major `outDim x inDim` Jacobian matrix.
     */
    fun analyzeJacobianExactMatrix(
        jacRowMajor: DoubleArray,
        outDim: Int,
        inDim: Int,
    ): SynopResult<JacobianSpectrumKmp>

    /**
     * Verifies an analytic scalar gradient against finite differences
     * (`FORWARD_1ST`, `CENTRAL_2ND`, or `RICHARDSON_4TH`).
     */
    fun checkScalarGrad(
        x: DoubleArray,
        analyticGrad: DoubleArray,
        method: FiniteDiffMethodKmp = FiniteDiffMethodKmp.CENTRAL_2ND,
        eps: Double = 1e-5,
        rtol: Double = 1e-4,
        atol: Double = 1e-6,
        f: (DoubleArray) -> Double,
    ): SynopResult<GradCheckResultKmp>

    /**
     * Computes exact L1/L2/Linf/RMS/crest/sparsity/FP8-headroom norms and, when `rows > 0 && cols > 0`,
     * power-iteration 2D spectral norm and stable rank.
     */
    fun computeTensorNorms(
        data: FloatArray,
        rows: Int = 0,
        cols: Int = 0,
        powerIters: Int = 0,
    ): SynopResult<TensorNormMetricsKmp>
}
