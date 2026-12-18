package rs.synop.kmp

import rs.synop.SynopRuntime as JavaRuntime
import rs.synop.core.Tensor as JavaTensor
import rs.synop.safety.DomainScalars as JavaScalars
import rs.synop.safety.SynopError as JavaSynopError
import rs.synop.safety.SynopResult as JavaSynopResult

private fun JavaSynopError.toKmpError(): SynopError =
    SynopError(SynopStatus.fromCode(status().code()), message())

private fun <T, U> JavaSynopResult<T>.toKmpResult(transform: (T) -> U): SynopResult<U> =
    if (isOk) {
        SynopResult.Ok(transform(unwrap()))
    } else {
        SynopResult.Err(error().toKmpError())
    }

private fun JavaSynopResult<Void>.toKmpUnitResult(): SynopResult<Unit> =
    if (isOk) {
        SynopResult.Ok(Unit)
    } else {
        SynopResult.Err(error().toKmpError())
    }

private fun <T> JavaSynopResult<T>.unwrapKmp(): T =
    if (isOk) {
        unwrap()
    } else {
        throw SynopException(error().toKmpError())
    }

private fun OpdMode.toJavaOpdMode(): JavaRuntime.OpdMode = when (this) {
    OpdMode.REVERSE_KL -> JavaRuntime.OpdMode.REVERSE_KL
    OpdMode.FORWARD_KL -> JavaRuntime.OpdMode.FORWARD_KL
    OpdMode.JENSEN_SHANNON -> JavaRuntime.OpdMode.JENSEN_SHANNON
}

/**
 * JVM `actual` implementation backed by Java 23 Panama FFM (`:synop-java` -> `libsynop_ffi`).
 */
actual object SynopRuntime {
    actual fun version(): String = JavaRuntime.version()

    actual fun abiVersion(): UInt = JavaRuntime.abiVersion().toUInt()

    actual fun coreOpCount(): UInt = JavaRuntime.coreOpCount().toUInt()

    actual fun targetBackends(): List<String> = JavaRuntime.targetBackends().unwrapKmp()

    actual fun validateFiniteF32(v: Float): SynopResult<FiniteF32> =
        JavaScalars.FiniteF32.tryNew(v).toKmpResult { FiniteF32(it.value()) }

    actual fun validateFiniteF64(v: Double): SynopResult<FiniteF64> =
        JavaScalars.FiniteF64.tryNew(v).toKmpResult { FiniteF64(it.value()) }

    actual fun validatePositiveF32(v: Float): SynopResult<PositiveF32> =
        JavaScalars.PositiveF32.tryNew(v).toKmpResult { PositiveF32(it.value()) }

    actual fun validateNonNegativeF32(v: Float): SynopResult<NonNegativeF32> =
        JavaScalars.NonNegativeF32.tryNew(v).toKmpResult { NonNegativeF32(it.value()) }

    actual fun validateUnitIntervalF32(v: Float): SynopResult<UnitIntervalF32> =
        JavaScalars.UnitIntervalF32.tryNew(v).toKmpResult { UnitIntervalF32(it.value()) }

    actual fun validateLogProbF32(v: Float): SynopResult<LogProbF32> =
        JavaScalars.LogProbF32.tryNew(v).toKmpResult { LogProbF32(it.value()) }

    actual fun deviceAddr(raw: ULong): SynopResult<DeviceAddr> =
        JavaScalars.DeviceAddr.tryNew(raw.toLong()).toKmpResult { DeviceAddr(it.address().toULong()) }

    actual fun numericStatusSnapshot(): SynopResult<NumericStatusInfo> =
        JavaRuntime.numericStatusSnapshot().toKmpResult { info ->
            NumericStatusInfo(
                rawBits = info.rawBits().toUInt(),
                firstOpTag = info.firstOpTag().toUInt(),
                isClean = info.isClean(),
                hasNan = info.hasNan(),
                hasPosInf = info.hasPosInf(),
                hasNegInf = info.hasNegInf(),
            )
        }

    actual fun numericStatusClear(): SynopResult<Unit> =
        JavaRuntime.numericStatusClear().toKmpUnitResult()

    actual fun grpoLoss(
        policyLogProbs: FloatArray,
        oldLogProbs: FloatArray,
        refLogProbs: FloatArray?,
        advantages: FloatArray,
        clipLow: Double,
        clipHigh: Double,
        klBeta: Double,
    ): SynopResult<GrpoLossResult> =
        JavaRuntime.grpoLoss(
            policyLogProbs,
            oldLogProbs,
            refLogProbs,
            advantages,
            clipLow,
            clipHigh,
            klBeta,
        ).toKmpResult { res ->
            GrpoLossResult(
                totalLoss = res.totalLoss(),
                policyLoss = res.policyLoss(),
                klLoss = res.klLoss(),
                clipFraction = res.clipFraction(),
                approxKl = res.approxKl(),
            )
        }

    actual fun opdDivergenceLoss(
        studentLogProbs: FloatArray,
        teacherLogProbs: FloatArray,
        mode: OpdMode,
    ): SynopResult<Double> =
        JavaRuntime.opdDivergenceLoss(
            studentLogProbs,
            teacherLogProbs,
            mode.toJavaOpdMode(),
        ).toKmpResult { it }
}

/**
 * JVM `actual` tensor backed by Panama FFM [rs.synop.core.Tensor].
 */
actual class SynopTensor internal constructor(
    internal val delegate: JavaTensor,
) : AutoCloseable {
    actual fun rank(): Int = delegate.rank().unwrapKmp().toInt()

    actual fun numel(): Long = delegate.numel().unwrapKmp()

    actual fun shape(): LongArray = delegate.shape().unwrapKmp()

    actual fun toFloatArray(): FloatArray = delegate.toF32Array().unwrapKmp()

    actual fun addFinite(other: SynopTensor): SynopResult<SynopTensor> =
        delegate.addFinite(other.delegate).toKmpResult(::SynopTensor)

    actual fun matmul(other: SynopTensor, transposeB: Boolean): SynopResult<SynopTensor> =
        delegate.matmul(other.delegate, transposeB).toKmpResult(::SynopTensor)

    actual fun applyAdditiveMask(mask: SynopTensor): SynopResult<SynopTensor> =
        delegate.applyAdditiveMask(mask.delegate).toKmpResult(::SynopTensor)

    actual fun softmaxMaskSafe(): SynopResult<SynopTensor> =
        delegate.softmaxMaskSafe().toKmpResult(::SynopTensor)

    actual fun logSoftmaxMaskSafe(): SynopResult<SynopTensor> =
        delegate.logSoftmaxMaskSafe().toKmpResult(::SynopTensor)

    actual override fun close() {
        delegate.close()
    }

    actual companion object {
        actual fun fromF32Finite(data: FloatArray, dims: LongArray): SynopResult<SynopTensor> =
            JavaTensor.fromF32Finite(data, dims).toKmpResult(::SynopTensor)

        actual fun fromF32MaskSafe(data: FloatArray, dims: LongArray): SynopResult<SynopTensor> =
            JavaTensor.fromF32MaskSafe(data, dims).toKmpResult(::SynopTensor)

        actual fun causalMaskF32(seqLen: Long): SynopResult<SynopTensor> =
            JavaTensor.causalMaskF32(seqLen).toKmpResult(::SynopTensor)

        actual fun zerosF32(dims: LongArray): SynopResult<SynopTensor> =
            JavaTensor.zerosF32(dims).toKmpResult(::SynopTensor)

        actual fun onesF32(dims: LongArray): SynopResult<SynopTensor> =
            JavaTensor.onesF32(dims).toKmpResult(::SynopTensor)
    }
}
