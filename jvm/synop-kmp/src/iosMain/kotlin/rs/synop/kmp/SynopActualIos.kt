@file:OptIn(ExperimentalForeignApi::class)

package rs.synop.kmp

import kotlin.concurrent.Volatile
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.DoubleVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.FloatVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.convert
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.size_t
import platform.posix.size_tVar
import rs.synop.cinterop.SYNOP_OK
import rs.synop.cinterop.SynopGrpoLossResult
import rs.synop.cinterop.SynopNumericStatusInfo
import rs.synop.cinterop.SynopTensorHandle
import rs.synop.cinterop.synop_abi_version
import rs.synop.cinterop.synop_core_op_count
import rs.synop.cinterop.synop_is_valid_device_addr
import rs.synop.cinterop.synop_last_error_utf8
import rs.synop.cinterop.synop_numeric_status_clear
import rs.synop.cinterop.synop_numeric_status_snapshot
import rs.synop.cinterop.synop_rl_grpo_loss
import rs.synop.cinterop.synop_rl_opd_divergence_loss
import rs.synop.cinterop.synop_target_backend_at
import rs.synop.cinterop.synop_target_backends_count
import rs.synop.cinterop.synop_tensor_add_finite
import rs.synop.cinterop.synop_tensor_apply_additive_mask
import rs.synop.cinterop.synop_tensor_causal_mask_f32
import rs.synop.cinterop.synop_tensor_copy_f32
import rs.synop.cinterop.synop_tensor_free
import rs.synop.cinterop.synop_tensor_from_f32_finite
import rs.synop.cinterop.synop_tensor_from_f32_mask_safe
import rs.synop.cinterop.synop_tensor_log_softmax_mask_safe
import rs.synop.cinterop.synop_tensor_matmul
import rs.synop.cinterop.synop_tensor_numel
import rs.synop.cinterop.synop_tensor_ones_f32
import rs.synop.cinterop.synop_tensor_rank
import rs.synop.cinterop.synop_tensor_shape
import rs.synop.cinterop.synop_tensor_softmax_mask_safe
import rs.synop.cinterop.synop_tensor_zeros_f32
import rs.synop.cinterop.synop_validate_finite_f32
import rs.synop.cinterop.synop_validate_finite_f64
import rs.synop.cinterop.synop_validate_log_prob_f32
import rs.synop.cinterop.synop_validate_non_negative_f32
import rs.synop.cinterop.synop_validate_positive_f32
import rs.synop.cinterop.synop_validate_unit_interval_f32
import rs.synop.cinterop.synop_version_utf8

/**
 * iOS Kotlin/Native `actual` implementation calling `rs.synop.cinterop.*` (`synop/synop_c.h`
 * compiled via `ios/synop_ffi.def` against static `libsynop_ffi.a`).
 *
 * Ready for `iosArm64` and `iosSimulatorArm64` targets when built on macOS with Xcode.
 */
private fun nativeErr(statusCode: UInt): SynopResult.Err = memScoped {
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

actual object SynopRuntime {
    actual fun version(): String = synop_version_utf8()?.toKString() ?: ""

    actual fun abiVersion(): UInt = synop_abi_version()

    actual fun coreOpCount(): UInt = synop_core_op_count()

    actual fun targetBackends(): List<String> {
        val count = synop_target_backends_count().toInt()
        val result = ArrayList<String>(count)
        for (i in 0 until count) {
            memScoped {
                var cap = 256
                var buf = allocArray<ByteVar>(cap)
                val outLen = alloc<size_tVar>()
                var status = synop_target_backend_at(i.convert<size_t>(), buf, cap.convert<size_t>(), outLen.ptr)
                val needed = outLen.value.toInt()
                if (status != SYNOP_OK && needed + 1 > cap) {
                    cap = needed + 1
                    buf = allocArray<ByteVar>(cap)
                    status = synop_target_backend_at(i.convert<size_t>(), buf, cap.convert<size_t>(), outLen.ptr)
                }
                if (status != SYNOP_OK) {
                    throw SynopException(nativeErr(status).error)
                }
                val len = outLen.value.toInt()
                result.add(if (len > 0) buf.readBytes(len).decodeToString() else "")
            }
        }
        return result
    }

    actual fun validateFiniteF32(v: Float): SynopResult<FiniteF32> = memScoped {
        val out = alloc<FloatVar>()
        val status = synop_validate_finite_f32(v, out.ptr)
        if (status == SYNOP_OK) SynopResult.Ok(FiniteF32(out.value)) else nativeErr(status)
    }

    actual fun validateFiniteF64(v: Double): SynopResult<FiniteF64> = memScoped {
        val out = alloc<DoubleVar>()
        val status = synop_validate_finite_f64(v, out.ptr)
        if (status == SYNOP_OK) SynopResult.Ok(FiniteF64(out.value)) else nativeErr(status)
    }

    actual fun validatePositiveF32(v: Float): SynopResult<PositiveF32> = memScoped {
        val out = alloc<FloatVar>()
        val status = synop_validate_positive_f32(v, out.ptr)
        if (status == SYNOP_OK) SynopResult.Ok(PositiveF32(out.value)) else nativeErr(status)
    }

    actual fun validateNonNegativeF32(v: Float): SynopResult<NonNegativeF32> = memScoped {
        val out = alloc<FloatVar>()
        val status = synop_validate_non_negative_f32(v, out.ptr)
        if (status == SYNOP_OK) SynopResult.Ok(NonNegativeF32(out.value)) else nativeErr(status)
    }

    actual fun validateUnitIntervalF32(v: Float): SynopResult<UnitIntervalF32> = memScoped {
        val out = alloc<FloatVar>()
        val status = synop_validate_unit_interval_f32(v, out.ptr)
        if (status == SYNOP_OK) SynopResult.Ok(UnitIntervalF32(out.value)) else nativeErr(status)
    }

    actual fun validateLogProbF32(v: Float): SynopResult<LogProbF32> = memScoped {
        val out = alloc<FloatVar>()
        val status = synop_validate_log_prob_f32(v, out.ptr)
        if (status == SYNOP_OK) SynopResult.Ok(LogProbF32(out.value)) else nativeErr(status)
    }

    actual fun deviceAddr(raw: ULong): SynopResult<DeviceAddr> =
        if (synop_is_valid_device_addr(raw)) {
            SynopResult.Ok(DeviceAddr(raw))
        } else {
            SynopResult.err(SynopStatus.ERR_NULL_POINTER, "device address must be non-zero")
        }

    actual fun numericStatusSnapshot(): SynopResult<NumericStatusInfo> = memScoped {
        val out = alloc<SynopNumericStatusInfo>()
        val status = synop_numeric_status_snapshot(out.ptr)
        if (status != SYNOP_OK) {
            return@memScoped nativeErr(status)
        }
        SynopResult.Ok(
            NumericStatusInfo(
                rawBits = out.raw_bits,
                firstOpTag = out.first_op_tag,
                isClean = out.is_clean.toInt() != 0,
                hasNan = out.has_nan.toInt() != 0,
                hasPosInf = out.has_pos_inf.toInt() != 0,
                hasNegInf = out.has_neg_inf.toInt() != 0,
            )
        )
    }

    actual fun numericStatusClear(): SynopResult<Unit> {
        val status = synop_numeric_status_clear()
        return if (status == SYNOP_OK) SynopResult.Ok(Unit) else nativeErr(status)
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
        val len = policyLogProbs.size
        if (oldLogProbs.size != len || advantages.size != len || (refLogProbs != null && refLogProbs.size != len)) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "GRPO input slices must have equal length")
        }
        return memScoped {
            val out = alloc<SynopGrpoLossResult>()
            policyLogProbs.usePinned { polPin ->
                oldLogProbs.usePinned { oldPin ->
                    advantages.usePinned { advPin ->
                        val polPtr = if (policyLogProbs.isEmpty()) null else polPin.addressOf(0)
                        val oldPtr = if (oldLogProbs.isEmpty()) null else oldPin.addressOf(0)
                        val advPtr = if (advantages.isEmpty()) null else advPin.addressOf(0)
                        val status = if (refLogProbs != null) {
                            refLogProbs.usePinned { refPin ->
                                val refPtr = if (refLogProbs.isEmpty()) null else refPin.addressOf(0)
                                synop_rl_grpo_loss(
                                    polPtr,
                                    oldPtr,
                                    refPtr,
                                    advPtr,
                                    len.convert<size_t>(),
                                    clipLow,
                                    clipHigh,
                                    klBeta,
                                    out.ptr,
                                )
                            }
                        } else {
                            synop_rl_grpo_loss(
                                polPtr,
                                oldPtr,
                                null,
                                advPtr,
                                len.convert<size_t>(),
                                clipLow,
                                clipHigh,
                                klBeta,
                                out.ptr,
                            )
                        }
                        if (status != SYNOP_OK) {
                            nativeErr(status)
                        } else {
                            SynopResult.Ok(
                                GrpoLossResult(
                                    totalLoss = out.total_loss,
                                    policyLoss = out.policy_loss,
                                    klLoss = out.kl_loss,
                                    clipFraction = out.clip_fraction,
                                    approxKl = out.approx_kl,
                                )
                            )
                        }
                    }
                }
            }
        }
    }

    actual fun opdDivergenceLoss(
        studentLogProbs: FloatArray,
        teacherLogProbs: FloatArray,
        mode: OpdMode,
    ): SynopResult<Double> {
        if (studentLogProbs.size != teacherLogProbs.size) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "OPD student and teacher slices must have equal length",
            )
        }
        return memScoped {
            val outLoss = alloc<DoubleVar>()
            studentLogProbs.usePinned { stuPin ->
                teacherLogProbs.usePinned { teaPin ->
                    val stuPtr = if (studentLogProbs.isEmpty()) null else stuPin.addressOf(0)
                    val teaPtr = if (teacherLogProbs.isEmpty()) null else teaPin.addressOf(0)
                    val status = synop_rl_opd_divergence_loss(
                        stuPtr,
                        teaPtr,
                        studentLogProbs.size.convert<size_t>(),
                        mode.code,
                        outLoss.ptr,
                    )
                    if (status == SYNOP_OK) SynopResult.Ok(outLoss.value) else nativeErr(status)
                }
            }
        }
    }
}

actual class SynopTensor internal constructor(
    initialHandle: CPointer<SynopTensorHandle>,
) : AutoCloseable {
    @Volatile
    private var handle: CPointer<SynopTensorHandle>? = initialHandle

    internal fun requireHandle(): CPointer<SynopTensorHandle> =
        handle ?: throw SynopException(SynopError(SynopStatus.ERR_NULL_POINTER, "SynopTensor has been closed"))

    actual fun rank(): Int = memScoped {
        val outRank = alloc<size_tVar>()
        val status = synop_tensor_rank(requireHandle(), outRank.ptr)
        if (status != SYNOP_OK) {
            throw SynopException(nativeErr(status).error)
        }
        outRank.value.toInt()
    }

    actual fun numel(): Long = memScoped {
        val outNumel = alloc<size_tVar>()
        val status = synop_tensor_numel(requireHandle(), outNumel.ptr)
        if (status != SYNOP_OK) {
            throw SynopException(nativeErr(status).error)
        }
        outNumel.value.toLong()
    }

    actual fun shape(): LongArray = memScoped {
        val r = rank()
        val dims = LongArray(r)
        if (r == 0) {
            return@memScoped dims
        }
        val outRank = alloc<size_tVar>()
        dims.usePinned { dimsPin ->
            val status = synop_tensor_shape(
                requireHandle(),
                dimsPin.addressOf(0),
                r.convert<size_t>(),
                outRank.ptr,
            )
            if (status != SYNOP_OK) {
                throw SynopException(nativeErr(status).error)
            }
        }
        dims
    }

    actual fun toFloatArray(): FloatArray {
        val n = numel()
        if (n < 0L || n > Int.MAX_VALUE) {
            throw SynopException(SynopError(SynopStatus.ERR_INVALID_ARG, "tensor numel out of range: $n"))
        }
        val count = n.toInt()
        val out = FloatArray(count)
        if (count == 0) {
            return out
        }
        out.usePinned { outPin ->
            val status = synop_tensor_copy_f32(
                requireHandle(),
                outPin.addressOf(0),
                count.convert<size_t>(),
            )
            if (status != SYNOP_OK) {
                throw SynopException(nativeErr(status).error)
            }
        }
        return out
    }

    actual fun addFinite(other: SynopTensor): SynopResult<SynopTensor> = memScoped {
        val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
        val status = synop_tensor_add_finite(requireHandle(), other.requireHandle(), outHandle.ptr)
        wrapHandle(status, outHandle.value)
    }

    actual fun matmul(other: SynopTensor, transposeB: Boolean): SynopResult<SynopTensor> = memScoped {
        val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
        val status = synop_tensor_matmul(requireHandle(), other.requireHandle(), transposeB, outHandle.ptr)
        wrapHandle(status, outHandle.value)
    }

    actual fun applyAdditiveMask(mask: SynopTensor): SynopResult<SynopTensor> = memScoped {
        val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
        val status = synop_tensor_apply_additive_mask(requireHandle(), mask.requireHandle(), outHandle.ptr)
        wrapHandle(status, outHandle.value)
    }

    actual fun softmaxMaskSafe(): SynopResult<SynopTensor> = memScoped {
        val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
        val status = synop_tensor_softmax_mask_safe(requireHandle(), outHandle.ptr)
        wrapHandle(status, outHandle.value)
    }

    actual fun logSoftmaxMaskSafe(): SynopResult<SynopTensor> = memScoped {
        val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
        val status = synop_tensor_log_softmax_mask_safe(requireHandle(), outHandle.ptr)
        wrapHandle(status, outHandle.value)
    }

    actual override fun close() {
        val current = handle
        if (current != null) {
            handle = null
            synop_tensor_free(current)
        }
    }

    actual companion object {
        private fun wrapHandle(
            status: UInt,
            ptr: CPointer<SynopTensorHandle>?,
        ): SynopResult<SynopTensor> {
            if (status != SYNOP_OK) {
                return nativeErr(status)
            }
            if (ptr == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "native tensor handle was null")
            }
            return SynopResult.Ok(SynopTensor(ptr))
        }

        actual fun fromF32Finite(data: FloatArray, dims: LongArray): SynopResult<SynopTensor> = memScoped {
            val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
            data.usePinned { dataPin ->
                dims.usePinned { dimsPin ->
                    val status = synop_tensor_from_f32_finite(
                        if (data.isEmpty()) null else dataPin.addressOf(0),
                        data.size.convert<size_t>(),
                        if (dims.isEmpty()) null else dimsPin.addressOf(0),
                        dims.size.convert<size_t>(),
                        outHandle.ptr,
                    )
                    wrapHandle(status, outHandle.value)
                }
            }
        }

        actual fun fromF32MaskSafe(data: FloatArray, dims: LongArray): SynopResult<SynopTensor> = memScoped {
            val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
            data.usePinned { dataPin ->
                dims.usePinned { dimsPin ->
                    val status = synop_tensor_from_f32_mask_safe(
                        if (data.isEmpty()) null else dataPin.addressOf(0),
                        data.size.convert<size_t>(),
                        if (dims.isEmpty()) null else dimsPin.addressOf(0),
                        dims.size.convert<size_t>(),
                        outHandle.ptr,
                    )
                    wrapHandle(status, outHandle.value)
                }
            }
        }

        actual fun causalMaskF32(seqLen: Long): SynopResult<SynopTensor> = memScoped {
            val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
            val status = synop_tensor_causal_mask_f32(seqLen.convert<size_t>(), outHandle.ptr)
            wrapHandle(status, outHandle.value)
        }

        actual fun zerosF32(dims: LongArray): SynopResult<SynopTensor> = memScoped {
            val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
            dims.usePinned { dimsPin ->
                val status = synop_tensor_zeros_f32(
                    if (dims.isEmpty()) null else dimsPin.addressOf(0),
                    dims.size.convert<size_t>(),
                    outHandle.ptr,
                )
                wrapHandle(status, outHandle.value)
            }
        }

        actual fun onesF32(dims: LongArray): SynopResult<SynopTensor> = memScoped {
            val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
            dims.usePinned { dimsPin ->
                val status = synop_tensor_ones_f32(
                    if (dims.isEmpty()) null else dimsPin.addressOf(0),
                    dims.size.convert<size_t>(),
                    outHandle.ptr,
                )
                wrapHandle(status, outHandle.value)
            }
        }
    }
}
