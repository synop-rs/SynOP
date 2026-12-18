@file:OptIn(ExperimentalForeignApi::class)

package rs.synop.kmp

import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.DoubleVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.StableRef
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.asStableRef
import kotlinx.cinterop.convert
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.pointed
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.staticCFunction
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.size_t
import platform.posix.size_tVar
import rs.synop.cinterop.SYNOP_ERR_INVALID_ARG
import rs.synop.cinterop.SYNOP_ERR_NULL_POINTER
import rs.synop.cinterop.SYNOP_OK
import rs.synop.cinterop.SynopGradCheckInfo
import rs.synop.cinterop.SynopJacobianSpectrumInfo
import rs.synop.cinterop.SynopTensorNormInfo
import rs.synop.cinterop.synop_diag_grad_check_scalar
import rs.synop.cinterop.synop_diag_jacobian_exact_matrix
import rs.synop.cinterop.synop_diag_tensor_norms
import rs.synop.cinterop.synop_last_error_utf8

private fun nativeDiagErr(statusCode: UInt): SynopResult.Err = memScoped {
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

private class IosScalarFnBox(
    val fn: (DoubleArray) -> Double,
    var error: Throwable? = null,
)

private val iosDiagScalarCallback = staticCFunction {
        xPtr: CPointer<DoubleVar>?,
        len: size_t,
        userData: COpaquePointer?,
        outVal: CPointer<DoubleVar>? ->
    if (userData == null || outVal == null) {
        SYNOP_ERR_NULL_POINTER
    } else {
        val box = userData.asStableRef<IosScalarFnBox>().get()
        try {
            val n = len.toInt()
            val xArr = if (n == 0 || xPtr == null) {
                DoubleArray(0)
            } else {
                DoubleArray(n) { i -> xPtr[i] }
            }
            outVal.pointed.value = box.fn(xArr)
            SYNOP_OK
        } catch (t: Throwable) {
            box.error = t
            SYNOP_ERR_INVALID_ARG
        }
    }
}

/**
 * iOS Kotlin/Native `actual` implementation of [SynopDiagnostics] delegating directly to
 * `rs.synop.cinterop.synop_diag_*` (`synop/synop_c_diagnostics.h` via `ios/synop_ffi.def`).
 */
actual object SynopDiagnostics {
    actual fun analyzeJacobianExactMatrix(
        jacRowMajor: DoubleArray,
        outDim: Int,
        inDim: Int,
    ): SynopResult<JacobianSpectrumKmp> {
        if (outDim <= 0 || inDim <= 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "outDim and inDim must be > 0")
        }
        val expected = outDim.toLong() * inDim.toLong()
        if (jacRowMajor.size.toLong() != expected) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "jacRowMajor length (${jacRowMajor.size}) != outDim*inDim ($expected)",
            )
        }
        return memScoped {
            val svCap = minOf(outDim, inDim)
            val info = alloc<SynopJacobianSpectrumInfo>()
            val outSvs = allocArray<DoubleVar>(svCap)
            val outSvLen = alloc<size_tVar>()
            val status = jacRowMajor.usePinned { jacPin ->
                synop_diag_jacobian_exact_matrix(
                    jacPin.addressOf(0),
                    outDim.convert<size_t>(),
                    inDim.convert<size_t>(),
                    info.ptr,
                    outSvs,
                    svCap.convert<size_t>(),
                    outSvLen.ptr,
                )
            }
            if (status != SYNOP_OK) {
                nativeDiagErr(status)
            } else {
                val svLen = minOf(svCap, outSvLen.value.toInt())
                val svs = DoubleArray(svLen) { i -> outSvs[i] }
                SynopResult.Ok(
                    JacobianSpectrumKmp(
                        inDim = info.in_dim.toLong(),
                        outDim = info.out_dim.toLong(),
                        sigmaMax = info.sigma_max,
                        sigmaMin = info.sigma_min,
                        conditionNumber = info.condition_number,
                        frobeniusNormSq = info.frobenius_norm_sq,
                        frobeniusNorm = info.frobenius_norm,
                        meanSquaredGainChi1 = info.mean_squared_gain_chi1,
                        stableRank = info.stable_rank,
                        effectiveRank = info.effective_rank,
                        singularValues = svs,
                    ),
                )
            }
        }
    }

    actual fun checkScalarGrad(
        x: DoubleArray,
        analyticGrad: DoubleArray,
        method: FiniteDiffMethodKmp,
        eps: Double,
        rtol: Double,
        atol: Double,
        f: (DoubleArray) -> Double,
    ): SynopResult<GradCheckResultKmp> {
        if (x.size != analyticGrad.size) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "x length (${x.size}) != analyticGrad length (${analyticGrad.size})",
            )
        }
        if (x.isEmpty()) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "x must not be empty")
        }
        val box = IosScalarFnBox(f)
        val stableRef = StableRef.create(box)
        return try {
            memScoped {
                val n = x.size
                val info = alloc<SynopGradCheckInfo>()
                val numGrad = DoubleArray(n)
                val status = x.usePinned { xPin ->
                    analyticGrad.usePinned { gPin ->
                        numGrad.usePinned { ngPin ->
                            synop_diag_grad_check_scalar(
                                xPin.addressOf(0),
                                n.convert<size_t>(),
                                gPin.addressOf(0),
                                method.code,
                                eps,
                                rtol,
                                atol,
                                iosDiagScalarCallback,
                                stableRef.asCPointer(),
                                info.ptr,
                                ngPin.addressOf(0),
                            )
                        }
                    }
                }
                if (status != SYNOP_OK) {
                    val cbErr = box.error
                    if (cbErr != null) {
                        SynopResult.err(
                            SynopStatus.fromCode(status.toInt()),
                            cbErr.message ?: cbErr.toString(),
                        )
                    } else {
                        nativeDiagErr(status)
                    }
                } else {
                    SynopResult.Ok(
                        GradCheckResultKmp(
                            numElements = info.num_elements.toLong(),
                            worstIndex = info.worst_index.toLong(),
                            nonFiniteCount = info.non_finite_count.toLong(),
                            maxAbsErr = info.max_abs_err,
                            maxRelErr = info.max_rel_err,
                            meanAbsErr = info.mean_abs_err,
                            passed = info.passed.toInt() != 0,
                            method = FiniteDiffMethodKmp.fromCode(info.method.toInt()),
                            numericGrad = numGrad,
                        ),
                    )
                }
            }
        } finally {
            stableRef.dispose()
        }
    }

    actual fun computeTensorNorms(
        data: FloatArray,
        rows: Int,
        cols: Int,
        powerIters: Int,
    ): SynopResult<TensorNormMetricsKmp> = memScoped {
        val info = alloc<SynopTensorNormInfo>()
        val status = if (data.isEmpty()) {
            synop_diag_tensor_norms(
                null,
                0.convert<size_t>(),
                rows.convert<size_t>(),
                cols.convert<size_t>(),
                powerIters.convert<size_t>(),
                info.ptr,
            )
        } else {
            data.usePinned { dataPin ->
                synop_diag_tensor_norms(
                    dataPin.addressOf(0),
                    data.size.convert<size_t>(),
                    rows.convert<size_t>(),
                    cols.convert<size_t>(),
                    powerIters.convert<size_t>(),
                    info.ptr,
                )
            }
        }
        if (status != SYNOP_OK) {
            nativeDiagErr(status)
        } else {
            SynopResult.Ok(
                TensorNormMetricsKmp(
                    numel = info.numel.toLong(),
                    nanCount = info.nan_count.toLong(),
                    posInfCount = info.pos_inf_count.toLong(),
                    negInfCount = info.neg_inf_count.toLong(),
                    l1Norm = info.l1_norm,
                    l2Norm = info.l2_norm,
                    linfNorm = info.linf_norm,
                    rmsNorm = info.rms_norm,
                    crestFactor = info.crest_factor,
                    zeroFraction = info.zero_fraction,
                    subnormalFraction = info.subnormal_fraction,
                    fp8E4m3HeadroomDb = info.fp8_e4m3_headroom_db,
                    spectralNorm = info.spectral_norm,
                    stableRank = info.stable_rank,
                ),
            )
        }
    }
}
