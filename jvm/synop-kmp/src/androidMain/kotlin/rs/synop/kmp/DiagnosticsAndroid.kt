package rs.synop.kmp

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

private const val DIAG_EPS_GUARD: Double = 1e-12
private const val FP8_E4M3_MAX_FINITE: Double = 448.0
private const val F32_MIN_NORMAL: Float = 1.17549435e-38f

/**
 * Android ART `actual` implementation of [SynopDiagnostics] providing exact pure-Kotlin
 * implementations of cyclic Jacobi SVD, Forward/Central/Richardson finite differences, and
 * 1D/2D tensor norms compatible with JVM 17 / Android ART without requiring Panama FFM.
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
        val expectedLong = outDim.toLong() * inDim.toLong()
        if (expectedLong != jacRowMajor.size.toLong()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "jacRowMajor length (${jacRowMajor.size}) != outDim*inDim ($expectedLong)",
            )
        }
        for (v in jacRowMajor) {
            if (!v.isFinite()) {
                return SynopResult.err(SynopStatus.ERR_NON_FINITE, "Jacobian contains non-finite value")
            }
        }

        // Form smaller symmetric Gram matrix G = J^T J (inDim <= outDim) or J J^T (outDim < inDim)
        val k = min(outDim, inDim)
        val gram = DoubleArray(k * k)
        if (inDim <= outDim) {
            for (i in 0 until inDim) {
                for (j in i until inDim) {
                    var acc = 0.0
                    for (r in 0 until outDim) {
                        acc += jacRowMajor[r * inDim + i] * jacRowMajor[r * inDim + j]
                    }
                    gram[i * k + j] = acc
                    gram[j * k + i] = acc
                }
            }
        } else {
            for (i in 0 until outDim) {
                for (j in i until outDim) {
                    var acc = 0.0
                    val rowI = i * inDim
                    val rowJ = j * inDim
                    for (c in 0 until inDim) {
                        acc += jacRowMajor[rowI + c] * jacRowMajor[rowJ + c]
                    }
                    gram[i * k + j] = acc
                    gram[j * k + i] = acc
                }
            }
        }

        // Cyclic Jacobi eigendecomposition of symmetric k x k Gram matrix
        val maxSweeps = 64
        for (sweep in 0 until maxSweeps) {
            var maxOffDiag = 0.0
            for (p in 0 until k) {
                for (q in (p + 1) until k) {
                    val apq = gram[p * k + q]
                    val absApq = abs(apq)
                    if (absApq > maxOffDiag) {
                        maxOffDiag = absApq
                    }
                    if (absApq <= 1e-15) continue
                    val app = gram[p * k + p]
                    val aqq = gram[q * k + q]
                    val theta = 0.5 * atan2(2.0 * apq, aqq - app)
                    val c = cos(theta)
                    val s = sin(theta)

                    for (r in 0 until k) {
                        if (r == p || r == q) continue
                        val arp = gram[r * k + p]
                        val arq = gram[r * k + q]
                        val newRp = c * arp - s * arq
                        val newRq = s * arp + c * arq
                        gram[r * k + p] = newRp
                        gram[p * k + r] = newRp
                        gram[r * k + q] = newRq
                        gram[q * k + r] = newRq
                    }
                    gram[p * k + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
                    gram[q * k + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
                    gram[p * k + q] = 0.0
                    gram[q * k + p] = 0.0
                }
            }
            if (maxOffDiag <= 1e-14) break
        }

        val svs = DoubleArray(k) { i ->
            val eig = gram[i * k + i]
            if (eig > 0.0) sqrt(eig) else 0.0
        }
        svs.sortDescending()

        var frobSq = 0.0
        for (v in jacRowMajor) {
            frobSq += v * v
        }
        val frob = sqrt(frobSq)
        val sigmaMax = svs[0]
        val sigmaMin = svs[k - 1]
        val cond = if (sigmaMin > DIAG_EPS_GUARD) sigmaMax / sigmaMin else Double.POSITIVE_INFINITY
        val chi1 = frobSq / outDim.toDouble()
        val stableRank = if (sigmaMax > DIAG_EPS_GUARD) frobSq / (sigmaMax * sigmaMax) else 0.0

        var entropy = 0.0
        if (frobSq > DIAG_EPS_GUARD) {
            for (sv in svs) {
                val p = (sv * sv) / frobSq
                if (p > 0.0) {
                    entropy -= p * ln(p)
                }
            }
        }
        val effectiveRank = if (frobSq > DIAG_EPS_GUARD) exp(entropy) else 0.0

        return SynopResult.Ok(
            JacobianSpectrumKmp(
                inDim = inDim.toLong(),
                outDim = outDim.toLong(),
                sigmaMax = sigmaMax,
                sigmaMin = sigmaMin,
                conditionNumber = cond,
                frobeniusNormSq = frobSq,
                frobeniusNorm = frob,
                meanSquaredGainChi1 = chi1,
                stableRank = stableRank,
                effectiveRank = effectiveRank,
                singularValues = svs,
            ),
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
        if (!eps.isFinite() || eps <= 0.0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "eps must be finite and > 0")
        }
        if (!rtol.isFinite() || rtol < 0.0 || !atol.isFinite() || atol < 0.0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "rtol and atol must be finite and >= 0")
        }

        val n = x.size
        val numeric = DoubleArray(n)
        val probe = x.copyOf()
        val f0 = if (method == FiniteDiffMethodKmp.FORWARD_1ST) f(probe) else 0.0

        for (i in 0 until n) {
            val xi = x[i]
            numeric[i] = when (method) {
                FiniteDiffMethodKmp.FORWARD_1ST -> {
                    probe[i] = xi + eps
                    val fp = f(probe)
                    probe[i] = xi
                    (fp - f0) / eps
                }
                FiniteDiffMethodKmp.CENTRAL_2ND -> {
                    probe[i] = xi + eps
                    val fp = f(probe)
                    probe[i] = xi - eps
                    val fm = f(probe)
                    probe[i] = xi
                    (fp - fm) / (2.0 * eps)
                }
                FiniteDiffMethodKmp.RICHARDSON_4TH -> {
                    val h2 = 0.5 * eps
                    probe[i] = xi + h2
                    val fpHalf = f(probe)
                    probe[i] = xi - h2
                    val fmHalf = f(probe)
                    probe[i] = xi + eps
                    val fp = f(probe)
                    probe[i] = xi - eps
                    val fm = f(probe)
                    probe[i] = xi
                    val dHalf = (fpHalf - fmHalf) / eps
                    val dFull = (fp - fm) / (2.0 * eps)
                    (4.0 * dHalf - dFull) / 3.0
                }
            }
        }

        var worstIdx = 0L
        var nonFiniteCount = 0L
        var maxAbsErr = 0.0
        var maxRelErr = 0.0
        var sumAbsErr = 0.0
        var passed = true

        for (i in 0 until n) {
            val a = analyticGrad[i]
            val num = numeric[i]
            if (!a.isFinite() || !num.isFinite()) {
                nonFiniteCount++
                passed = false
                continue
            }
            val absErr = abs(a - num)
            val denom = max(max(abs(a), abs(num)), DIAG_EPS_GUARD)
            val relErr = absErr / denom
            sumAbsErr += absErr
            if (absErr > maxAbsErr) {
                maxAbsErr = absErr
                worstIdx = i.toLong()
            }
            if (relErr > maxRelErr) {
                maxRelErr = relErr
            }
            if (absErr > atol + rtol * max(abs(a), abs(num))) {
                passed = false
            }
        }

        val finiteCount = n.toLong() - nonFiniteCount
        val meanAbsErr = if (finiteCount > 0L) sumAbsErr / finiteCount.toDouble() else Double.NaN

        return SynopResult.Ok(
            GradCheckResultKmp(
                numElements = n.toLong(),
                worstIndex = worstIdx,
                nonFiniteCount = nonFiniteCount,
                maxAbsErr = maxAbsErr,
                maxRelErr = maxRelErr,
                meanAbsErr = meanAbsErr,
                passed = passed,
                method = method,
                numericGrad = numeric,
            ),
        )
    }

    actual fun computeTensorNorms(
        data: FloatArray,
        rows: Int,
        cols: Int,
        powerIters: Int,
    ): SynopResult<TensorNormMetricsKmp> {
        val is2d = if (rows > 0 && cols > 0) {
            val expected = rows.toLong() * cols.toLong()
            if (expected != data.size.toLong()) {
                return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "matrix shape ${rows}x$cols ($expected) != len (${data.size})",
                )
            }
            true
        } else if (rows > 0 || cols > 0) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "both rows and cols must be > 0 or both 0 (got rows=$rows, cols=$cols)",
            )
        } else {
            false
        }

        val numel = data.size.toLong()
        var nanCount = 0L
        var posInfCount = 0L
        var negInfCount = 0L
        var zeroCount = 0L
        var subnormalCount = 0L
        var l1 = 0.0
        var l2Sq = 0.0
        var linf = 0.0

        for (v in data) {
            when {
                v.isNaN() -> nanCount++
                v == Float.POSITIVE_INFINITY -> posInfCount++
                v == Float.NEGATIVE_INFINITY -> negInfCount++
                else -> {
                    val av = abs(v)
                    if (av == 0.0f) {
                        zeroCount++
                    } else if (av < F32_MIN_NORMAL) {
                        subnormalCount++
                    }
                    val dv = av.toDouble()
                    l1 += dv
                    l2Sq += dv * dv
                    if (dv > linf) {
                        linf = dv
                    }
                }
            }
        }

        val l2 = sqrt(l2Sq)
        val finiteCount = numel - nanCount - posInfCount - negInfCount
        val rms = if (finiteCount > 0L) sqrt(l2Sq / finiteCount.toDouble()) else 0.0
        val crest = if (rms > DIAG_EPS_GUARD) linf / rms else 0.0
        val zeroFrac = if (numel > 0L) zeroCount.toDouble() / numel.toDouble() else 0.0
        val subnormalFrac = if (numel > 0L) subnormalCount.toDouble() / numel.toDouble() else 0.0
        val fp8Denom = max(linf, DIAG_EPS_GUARD)
        val fp8HeadroomDb = 20.0 * log10(FP8_E4M3_MAX_FINITE / fp8Denom)

        var spectralNorm = -1.0
        var stableRank = -1.0
        if (is2d && nanCount == 0L && posInfCount == 0L && negInfCount == 0L) {
            val iters = if (powerIters > 0) powerIters else 20
            val v = DoubleArray(cols) { idx -> 1.0 + 0.1 * ((idx % 7) + 1) }
            val u = DoubleArray(rows)
            var vNorm = 0.0
            for (x in v) vNorm += x * x
            vNorm = sqrt(vNorm)
            if (vNorm > 0.0) {
                for (i in 0 until cols) v[i] /= vNorm
            }

            var sigma = 0.0
            for (iter in 0 until iters) {
                var uNormSq = 0.0
                for (r in 0 until rows) {
                    var acc = 0.0
                    val base = r * cols
                    for (c in 0 until cols) {
                        acc += data[base + c].toDouble() * v[c]
                    }
                    u[r] = acc
                    uNormSq += acc * acc
                }
                val uNorm = sqrt(uNormSq)
                if (uNorm <= DIAG_EPS_GUARD) {
                    sigma = 0.0
                    break
                }
                for (r in 0 until rows) u[r] /= uNorm

                var vNormSq = 0.0
                for (c in 0 until cols) {
                    var acc = 0.0
                    for (r in 0 until rows) {
                        acc += data[r * cols + c].toDouble() * u[r]
                    }
                    v[c] = acc
                    vNormSq += acc * acc
                }
                val newVNorm = sqrt(vNormSq)
                sigma = newVNorm
                if (newVNorm <= DIAG_EPS_GUARD) break
                for (c in 0 until cols) v[c] /= newVNorm
            }
            spectralNorm = sigma
            stableRank = if (sigma > DIAG_EPS_GUARD) l2Sq / (sigma * sigma) else 0.0
        }

        return SynopResult.Ok(
            TensorNormMetricsKmp(
                numel = numel,
                nanCount = nanCount,
                posInfCount = posInfCount,
                negInfCount = negInfCount,
                l1Norm = l1,
                l2Norm = l2,
                linfNorm = linf,
                rmsNorm = rms,
                crestFactor = crest,
                zeroFraction = zeroFrac,
                subnormalFraction = subnormalFrac,
                fp8E4m3HeadroomDb = fp8HeadroomDb,
                spectralNorm = spectralNorm,
                stableRank = stableRank,
            ),
        )
    }
}
