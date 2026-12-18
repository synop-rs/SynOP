package rs.synop.kmp

import rs.synop.diagnostics.Diagnostics as JavaDiagnostics
import rs.synop.diagnostics.FiniteDiffMethod as JavaFiniteDiffMethod
import rs.synop.safety.SynopError as JavaSynopError
import rs.synop.safety.SynopResult as JavaSynopResult

private fun JavaSynopError.toKmpDiagError(): SynopError =
    SynopError(SynopStatus.fromCode(status().code()), message())

private fun <T, U> JavaSynopResult<T>.mapDiag(transform: (T) -> U): SynopResult<U> =
    if (isOk) {
        SynopResult.Ok(transform(unwrap()))
    } else {
        SynopResult.Err(error().toKmpDiagError())
    }

private fun FiniteDiffMethodKmp.toJavaMethod(): JavaFiniteDiffMethod = when (this) {
    FiniteDiffMethodKmp.FORWARD_1ST -> JavaFiniteDiffMethod.FORWARD_1ST
    FiniteDiffMethodKmp.CENTRAL_2ND -> JavaFiniteDiffMethod.CENTRAL_2ND
    FiniteDiffMethodKmp.RICHARDSON_4TH -> JavaFiniteDiffMethod.RICHARDSON_4TH
}

private fun JavaFiniteDiffMethod.toKmpMethod(): FiniteDiffMethodKmp = when (this) {
    JavaFiniteDiffMethod.FORWARD_1ST -> FiniteDiffMethodKmp.FORWARD_1ST
    JavaFiniteDiffMethod.CENTRAL_2ND -> FiniteDiffMethodKmp.CENTRAL_2ND
    JavaFiniteDiffMethod.RICHARDSON_4TH -> FiniteDiffMethodKmp.RICHARDSON_4TH
}

/**
 * JVM `actual` implementation of [SynopDiagnostics] delegating directly to Java 23 Panama FFM
 * (`:synop-java` `rs.synop.diagnostics.*`).
 */
actual object SynopDiagnostics {
    actual fun analyzeJacobianExactMatrix(
        jacRowMajor: DoubleArray,
        outDim: Int,
        inDim: Int,
    ): SynopResult<JacobianSpectrumKmp> =
        JavaDiagnostics.JacobianLens.analyzeExactMatrix(jacRowMajor, outDim, inDim).mapDiag { s ->
            JacobianSpectrumKmp(
                inDim = s.inDim(),
                outDim = s.outDim(),
                sigmaMax = s.sigmaMax(),
                sigmaMin = s.sigmaMin(),
                conditionNumber = s.conditionNumber(),
                frobeniusNormSq = s.frobeniusNormSq(),
                frobeniusNorm = s.frobeniusNorm(),
                meanSquaredGainChi1 = s.meanSquaredGainChi1(),
                stableRank = s.stableRank(),
                effectiveRank = s.effectiveRank(),
                singularValues = s.singularValues(),
            )
        }

    actual fun checkScalarGrad(
        x: DoubleArray,
        analyticGrad: DoubleArray,
        method: FiniteDiffMethodKmp,
        eps: Double,
        rtol: Double,
        atol: Double,
        f: (DoubleArray) -> Double,
    ): SynopResult<GradCheckResultKmp> =
        JavaDiagnostics.GradientChecker.checkScalar(
            x,
            analyticGrad,
            method.toJavaMethod(),
            eps,
            rtol,
            atol,
            JavaDiagnostics.ScalarFn { pt -> f(pt) },
        ).mapDiag { r ->
            GradCheckResultKmp(
                numElements = r.numElements(),
                worstIndex = r.worstIndex(),
                nonFiniteCount = r.nonFiniteCount(),
                maxAbsErr = r.maxAbsErr(),
                maxRelErr = r.maxRelErr(),
                meanAbsErr = r.meanAbsErr(),
                passed = r.passed(),
                method = r.method().toKmpMethod(),
                numericGrad = r.numericGrad(),
            )
        }

    actual fun computeTensorNorms(
        data: FloatArray,
        rows: Int,
        cols: Int,
        powerIters: Int,
    ): SynopResult<TensorNormMetricsKmp> =
        JavaDiagnostics.NormChecker.computeTensorNorms(data, rows, cols, powerIters).mapDiag { m ->
            TensorNormMetricsKmp(
                numel = m.numel(),
                nanCount = m.nanCount(),
                posInfCount = m.posInfCount(),
                negInfCount = m.negInfCount(),
                l1Norm = m.l1Norm(),
                l2Norm = m.l2Norm(),
                linfNorm = m.linfNorm(),
                rmsNorm = m.rmsNorm(),
                crestFactor = m.crestFactor(),
                zeroFraction = m.zeroFraction(),
                subnormalFraction = m.subnormalFraction(),
                fp8E4m3HeadroomDb = m.fp8E4m3HeadroomDb(),
                spectralNorm = m.spectralNorm(),
                stableRank = m.stableRank(),
            )
        }
}
