package rs.synop.kmp

import rs.synop.jni.SynopJniBridge

private fun jniLayer1And2Err(statusCode: Int): SynopResult.Err {
    val status = SynopStatus.fromCode(statusCode)
    val message = SynopJniBridge.lastErrorUtf8() ?: ""
    return SynopResult.Err(SynopError(status, message))
}

/**
 * Android ART `actual` implementation for Stage 2 Layer 1 Compute (`synop-compute`)
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopCompute {
    actual fun rmsNorm(x: SynopTensor, weight: SynopTensor, eps: Float): SynopResult<SynopTensor> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.computeRmsNorm(x.requireHandle(), weight.requireHandle(), eps, outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SynopTensor(outHandle[0], x.shape()))
        } else {
            jniLayer1And2Err(status)
        }
    }

    actual fun silu(x: SynopTensor): SynopResult<SynopTensor> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.computeSilu(x.requireHandle(), outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SynopTensor(outHandle[0], x.shape()))
        } else {
            jniLayer1And2Err(status)
        }
    }

    actual fun gelu(x: SynopTensor): SynopResult<SynopTensor> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.computeGelu(x.requireHandle(), outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SynopTensor(outHandle[0], x.shape()))
        } else {
            jniLayer1And2Err(status)
        }
    }

    actual fun flashAttnResolveVersion(
        smMajor: Int,
        smMinor: Int,
        requestedVersion: String?,
    ): SynopResult<String> {
        if (smMajor < 0 || smMinor < 0) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "SM version must be non-negative: $smMajor.$smMinor",
            )
        }
        val resolved = SynopJniBridge.computeFlashAttnResolveVersion(smMajor, smMinor, requestedVersion)
        return if (resolved.isNullOrEmpty()) {
            val errCode = SynopJniBridge.lastErrorCode()
            if (errCode != SynopJniBridge.SYNOP_OK) {
                jniLayer1And2Err(errCode)
            } else {
                SynopResult.err(SynopStatus.ERR_INVALID_ARG, "failed to resolve FlashAttention version")
            }
        } else {
            SynopResult.Ok(resolved)
        }
    }
}

/**
 * Android ART `actual` implementation for Stage 2 Layer 2 Linear Algebra (`synop-tensor`)
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopLinalg {
    actual fun cholesky(a: SynopTensor): SynopResult<SynopTensor> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.linalgCholesky(a.requireHandle(), outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SynopTensor(outHandle[0], a.shape()))
        } else {
            jniLayer1And2Err(status)
        }
    }

    actual fun solve(a: SynopTensor, b: SynopTensor): SynopResult<SynopTensor> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.linalgSolve(a.requireHandle(), b.requireHandle(), outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SynopTensor(outHandle[0], b.shape()))
        } else {
            jniLayer1And2Err(status)
        }
    }

    actual fun slogdet(a: SynopTensor): SynopResult<SlogdetResult> {
        val outSignLogabsdet = DoubleArray(2)
        val status = SynopJniBridge.linalgSlogdet(a.requireHandle(), outSignLogabsdet)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SlogdetResult(sign = outSignLogabsdet[0], logabsdet = outSignLogabsdet[1]))
        } else {
            jniLayer1And2Err(status)
        }
    }
}

/**
 * Android ART `actual` implementation for Stage 2 Layer 2 Checkpoint & Tensor I/O (`synop-io`)
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopIo {
    actual fun safetensorsRoundtrip(name: String, tensor: SynopTensor): SynopResult<SynopTensor> {
        val bytes = SynopJniBridge.ioSafetensorsSerializeSingle(name, tensor.requireHandle())
            ?: run {
                val errCode = SynopJniBridge.lastErrorCode()
                return if (errCode != SynopJniBridge.SYNOP_OK) {
                    jniLayer1And2Err(errCode)
                } else {
                    SynopResult.err(SynopStatus.ERR_INVALID_ARG, "safetensors serialization returned null")
                }
            }
        val verifyStatus = SynopJniBridge.ioSafetensorsVerifyRoundtrip(bytes)
        if (verifyStatus != SynopJniBridge.SYNOP_OK) {
            return jniLayer1And2Err(verifyStatus)
        }
        val outHandle = LongArray(1)
        val deserStatus = SynopJniBridge.ioSafetensorsDeserializeSingle(bytes, name, outHandle)
        return if (deserStatus == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(SynopTensor(outHandle[0], tensor.shape()))
        } else {
            jniLayer1And2Err(deserStatus)
        }
    }
}

/**
 * Android ART `actual` implementation for Stage 2 Layer 1 & Layer 2 capability catalogs
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopLayer1And2Catalog {
    actual fun catalogCounts(): SynopResult<Layer1And2CatalogCounts> {
        val computeCat = IntArray(SynopJniBridge.COMPUTE_KERNEL_CATALOG_LEN)
        val computeSt = SynopJniBridge.computeKernelCatalogCounts(computeCat)
        if (computeSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer1And2Err(computeSt)
        }

        val distCat = IntArray(SynopJniBridge.DIST_RUNTIME_CATALOG_LEN)
        val distSt = SynopJniBridge.distCatalogCounts(distCat)
        if (distSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer1And2Err(distSt)
        }

        val graphCat = IntArray(SynopJniBridge.GRAPH_COMPILER_CATALOG_LEN)
        val graphSt = SynopJniBridge.graphCatalogCounts(graphCat)
        if (graphSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer1And2Err(graphSt)
        }

        val tensorCat = IntArray(SynopJniBridge.TENSOR_BACKEND_CATALOG_LEN)
        val tensorSt = SynopJniBridge.tensorCatalogCounts(tensorCat)
        if (tensorSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer1And2Err(tensorSt)
        }

        val ioCat = IntArray(SynopJniBridge.IO_FORMAT_CATALOG_LEN)
        val ioSt = SynopJniBridge.ioCatalogCounts(ioCat)
        if (ioSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer1And2Err(ioSt)
        }

        return SynopResult.Ok(
            Layer1And2CatalogCounts(
                computeSymbolCount = computeCat[0],
                distSymbolCount = distCat[0],
                graphSymbolCount = graphCat[0],
                tensorSymbolCount = tensorCat[4],
                ioSymbolCount = ioCat[14],
            )
        )
    }
}
