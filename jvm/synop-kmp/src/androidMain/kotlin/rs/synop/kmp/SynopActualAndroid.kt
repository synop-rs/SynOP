package rs.synop.kmp

import java.util.concurrent.atomic.AtomicLong
import rs.synop.jni.SynopJniBridge

/**
 * Android ART `actual` implementation delegating directly to [SynopJniBridge] (`:synop-jni`)
 * with zero-copy `DirectByteBuffer` tensor transfers.
 *
 * Wired into KMP when the Android Gradle Plugin (`androidTarget()`) and Android SDK are attached.
 * Linux-only host builds keep `jvm()` enabled in `build.gradle.kts` so `:synop-kmp:jvmTest` runs
 * without requiring an Android SDK installation.
 */
private fun jniErr(statusCode: Int): SynopResult.Err {
    val status = SynopStatus.fromCode(statusCode)
    val message = SynopJniBridge.lastErrorUtf8() ?: ""
    return SynopResult.Err(SynopError(status, message))
}

private fun checkedNumel(dims: LongArray): SynopResult<Int> {
    if (dims.isEmpty()) {
        return SynopResult.Ok(1)
    }
    var product = 1L
    for (d in dims) {
        if (d < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "negative dimension: $d")
        }
        try {
            product = Math.multiplyExact(product, d)
        } catch (_: ArithmeticException) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "tensor numel overflow")
        }
    }
    if (product > Int.MAX_VALUE) {
        return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "tensor numel exceeds DirectByteBuffer limit: $product")
    }
    return SynopResult.Ok(product.toInt())
}

private fun inferMatmulShape(lhsDims: LongArray, rhsDims: LongArray, transposeB: Boolean): LongArray {
    if (lhsDims.size < 2 || rhsDims.size < 2) {
        return longArrayOf()
    }
    val outRank = maxOf(lhsDims.size, rhsDims.size)
    val out = LongArray(outRank)
    for (i in 0 until outRank - 2) {
        val lIdx = i - (outRank - lhsDims.size)
        val rIdx = i - (outRank - rhsDims.size)
        val lDim = if (lIdx >= 0) lhsDims[lIdx] else 1L
        val rDim = if (rIdx >= 0) rhsDims[rIdx] else 1L
        out[i] = maxOf(lDim, rDim)
    }
    out[outRank - 2] = lhsDims[lhsDims.size - 2]
    out[outRank - 1] = if (transposeB) rhsDims[rhsDims.size - 2] else rhsDims[rhsDims.size - 1]
    return out
}

actual object SynopRuntime {
    actual fun version(): String = SynopJniBridge.versionUtf8()

    actual fun abiVersion(): UInt = SynopJniBridge.abiVersion().toUInt()

    actual fun coreOpCount(): UInt = SynopJniBridge.coreOpCount().toUInt()

    actual fun targetBackends(): List<String> = listOf("cpu")

    actual fun validateFiniteF32(v: Float): SynopResult<FiniteF32> {
        val status = SynopJniBridge.validateFiniteF32(v)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(FiniteF32(v))
        } else {
            jniErr(status)
        }
    }

    actual fun validateFiniteF64(v: Double): SynopResult<FiniteF64> =
        if (v.isFinite()) {
            SynopResult.Ok(FiniteF64(v))
        } else {
            SynopResult.err(SynopStatus.ERR_NON_FINITE, "non-finite f64: $v")
        }

    actual fun validatePositiveF32(v: Float): SynopResult<PositiveF32> {
        val status = SynopJniBridge.validatePositiveF32(v)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(PositiveF32(v))
        } else {
            jniErr(status)
        }
    }

    actual fun validateNonNegativeF32(v: Float): SynopResult<NonNegativeF32> {
        val finiteStatus = SynopJniBridge.validateFiniteF32(v)
        if (finiteStatus != SynopJniBridge.SYNOP_OK) {
            return jniErr(finiteStatus)
        }
        return if (v >= 0.0f) {
            SynopResult.Ok(NonNegativeF32(v))
        } else {
            SynopResult.err(SynopStatus.ERR_OUT_OF_DOMAIN, "expected non-negative f32, got $v")
        }
    }

    actual fun validateUnitIntervalF32(v: Float): SynopResult<UnitIntervalF32> {
        val status = SynopJniBridge.validateUnitIntervalF32(v)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(UnitIntervalF32(v))
        } else {
            jniErr(status)
        }
    }

    actual fun validateLogProbF32(v: Float): SynopResult<LogProbF32> {
        val status = SynopJniBridge.validateLogProbF32(v)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(LogProbF32(v))
        } else {
            jniErr(status)
        }
    }

    actual fun deviceAddr(raw: ULong): SynopResult<DeviceAddr> =
        if (SynopJniBridge.isValidDeviceAddr(raw.toLong())) {
            SynopResult.Ok(DeviceAddr(raw))
        } else {
            SynopResult.err(SynopStatus.ERR_NULL_POINTER, "device address must be non-zero")
        }

    actual fun numericStatusSnapshot(): SynopResult<NumericStatusInfo> {
        val clean = SynopJniBridge.numericStatusIsClean()
        return SynopResult.Ok(
            NumericStatusInfo(
                rawBits = if (clean) 0u else 1u,
                firstOpTag = 0u,
                isClean = clean,
                hasNan = false,
                hasPosInf = false,
                hasNegInf = false,
            )
        )
    }

    actual fun numericStatusClear(): SynopResult<Unit> {
        val status = SynopJniBridge.numericStatusClear()
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(Unit)
        } else {
            jniErr(status)
        }
    }

    actual fun grpoLoss(
        policyLogProbs: FloatArray,
        oldLogProbs: FloatArray,
        refLogProbs: FloatArray?,
        advantages: FloatArray,
        clipLow: Double,
        clipHigh: Double,
        klBeta: Double,
    ): SynopResult<GrpoLossResult> {
        val out5 = DoubleArray(5)
        val status = SynopJniBridge.rlGrpoLoss(
            policyLogProbs,
            oldLogProbs,
            refLogProbs,
            advantages,
            clipLow,
            clipHigh,
            klBeta,
            out5,
        )
        if (status != SynopJniBridge.SYNOP_OK) {
            return jniErr(status)
        }
        return SynopResult.Ok(
            GrpoLossResult(
                totalLoss = out5[0],
                policyLoss = out5[1],
                klLoss = out5[2],
                clipFraction = out5[3],
                approxKl = out5[4],
            )
        )
    }

    actual fun opdDivergenceLoss(
        studentLogProbs: FloatArray,
        teacherLogProbs: FloatArray,
        mode: OpdMode,
    ): SynopResult<Double> {
        val modeCode = when (mode) {
            OpdMode.REVERSE_KL -> SynopJniBridge.OPD_MODE_REVERSE_KL
            OpdMode.FORWARD_KL -> SynopJniBridge.OPD_MODE_FORWARD_KL
            OpdMode.JENSEN_SHANNON -> SynopJniBridge.OPD_MODE_JENSEN_SHANNON
        }
        val outLoss = DoubleArray(1)
        val status = SynopJniBridge.rlOpdDivergenceLoss(
            studentLogProbs,
            teacherLogProbs,
            modeCode,
            outLoss,
        )
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(outLoss[0])
        } else {
            jniErr(status)
        }
    }
}

actual class SynopTensor internal constructor(
    rawHandle: Long,
    private val dims: LongArray,
) : AutoCloseable {
    private val handle = AtomicLong(rawHandle)

    internal fun requireHandle(): Long {
        val h = handle.get()
        if (h == 0L) {
            throw SynopException(SynopError(SynopStatus.ERR_NULL_POINTER, "SynopTensor has been closed"))
        }
        return h
    }

    actual fun rank(): Int {
        requireHandle()
        return dims.size
    }

    actual fun numel(): Long = SynopJniBridge.tensorNumel(requireHandle())

    actual fun shape(): LongArray {
        requireHandle()
        return dims.copyOf()
    }

    actual fun toFloatArray(): FloatArray {
        val h = requireHandle()
        val n = SynopJniBridge.tensorNumel(h)
        if (n < 0L || n > Int.MAX_VALUE) {
            throw SynopException(SynopError(SynopStatus.ERR_INVALID_ARG, "invalid tensor numel: $n"))
        }
        val count = n.toInt()
        val directBuf = SynopJniBridge.allocateDirectFloatBuffer(count)
        val status = SynopJniBridge.tensorCopyToDirectF32(h, directBuf, count)
        if (status != SynopJniBridge.SYNOP_OK) {
            throw SynopException(jniErr(status).error)
        }
        return SynopJniBridge.readDirectFloatBuffer(directBuf, count)
    }

    actual fun addFinite(other: SynopTensor): SynopResult<SynopTensor> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.tensorAddFinite(requireHandle(), other.requireHandle(), outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SynopTensor(outHandle[0], dims.copyOf()))
        } else {
            jniErr(status)
        }
    }

    actual fun matmul(other: SynopTensor, transposeB: Boolean): SynopResult<SynopTensor> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.tensorMatmul(requireHandle(), other.requireHandle(), transposeB, outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SynopTensor(outHandle[0], inferMatmulShape(dims, other.dims, transposeB)))
        } else {
            jniErr(status)
        }
    }

    actual fun applyAdditiveMask(mask: SynopTensor): SynopResult<SynopTensor> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.tensorApplyAdditiveMask(requireHandle(), mask.requireHandle(), outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SynopTensor(outHandle[0], dims.copyOf()))
        } else {
            jniErr(status)
        }
    }

    actual fun softmaxMaskSafe(): SynopResult<SynopTensor> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.tensorSoftmaxMaskSafe(requireHandle(), outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SynopTensor(outHandle[0], dims.copyOf()))
        } else {
            jniErr(status)
        }
    }

    actual fun logSoftmaxMaskSafe(): SynopResult<SynopTensor> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.tensorLogSoftmaxMaskSafe(requireHandle(), outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SynopTensor(outHandle[0], dims.copyOf()))
        } else {
            jniErr(status)
        }
    }

    actual override fun close() {
        val h = handle.getAndSet(0L)
        if (h != 0L) {
            SynopJniBridge.tensorFree(h)
        }
    }

    actual companion object {
        actual fun fromF32Finite(data: FloatArray, dims: LongArray): SynopResult<SynopTensor> {
            val directBuf = SynopJniBridge.allocateDirectFloatBuffer(data)
            val outHandle = LongArray(1)
            val status = SynopJniBridge.tensorFromDirectF32Finite(directBuf, data.size, dims, outHandle)
            return if (status == SynopJniBridge.SYNOP_OK) {
                SynopResult.Ok(SynopTensor(outHandle[0], dims.copyOf()))
            } else {
                jniErr(status)
            }
        }

        actual fun fromF32MaskSafe(data: FloatArray, dims: LongArray): SynopResult<SynopTensor> {
            val directBuf = SynopJniBridge.allocateDirectFloatBuffer(data)
            val outHandle = LongArray(1)
            val status = SynopJniBridge.tensorFromDirectF32MaskSafe(directBuf, data.size, dims, outHandle)
            return if (status == SynopJniBridge.SYNOP_OK) {
                SynopResult.Ok(SynopTensor(outHandle[0], dims.copyOf()))
            } else {
                jniErr(status)
            }
        }

        actual fun causalMaskF32(seqLen: Long): SynopResult<SynopTensor> {
            val outHandle = LongArray(1)
            val status = SynopJniBridge.tensorCausalMaskF32(seqLen, outHandle)
            return if (status == SynopJniBridge.SYNOP_OK) {
                SynopResult.Ok(SynopTensor(outHandle[0], longArrayOf(seqLen, seqLen)))
            } else {
                jniErr(status)
            }
        }

        actual fun zerosF32(dims: LongArray): SynopResult<SynopTensor> =
            checkedNumel(dims).flatMap { count ->
                val directBuf = SynopJniBridge.allocateDirectFloatBuffer(count)
                val outHandle = LongArray(1)
                val status = SynopJniBridge.tensorFromDirectF32Finite(directBuf, count, dims, outHandle)
                if (status == SynopJniBridge.SYNOP_OK) {
                    SynopResult.Ok(SynopTensor(outHandle[0], dims.copyOf()))
                } else {
                    jniErr(status)
                }
            }

        actual fun onesF32(dims: LongArray): SynopResult<SynopTensor> =
            checkedNumel(dims).flatMap { count ->
                fromF32Finite(FloatArray(count) { 1.0f }, dims)
            }
    }
}
