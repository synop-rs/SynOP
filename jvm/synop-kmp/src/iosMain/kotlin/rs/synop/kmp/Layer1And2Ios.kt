@file:OptIn(ExperimentalForeignApi::class)

package rs.synop.kmp

import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.UByteVar
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.convert
import kotlinx.cinterop.cstr
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.set
import kotlinx.cinterop.value
import platform.posix.size_t
import platform.posix.size_tVar
import rs.synop.cinterop.SYNOP_ACT_GELU
import rs.synop.cinterop.SYNOP_ACT_SILU
import rs.synop.cinterop.SYNOP_OK
import rs.synop.cinterop.SynopComputeKernelCatalog
import rs.synop.cinterop.SynopDistRuntimeCatalog
import rs.synop.cinterop.SynopGraphCompilerCatalog
import rs.synop.cinterop.SynopIoFormatCatalog
import rs.synop.cinterop.SynopSafetensorsBundleHandle
import rs.synop.cinterop.SynopSlogdetResult
import rs.synop.cinterop.SynopTensorBackendCatalog
import rs.synop.cinterop.SynopTensorHandle
import rs.synop.cinterop.synop_compute_activation
import rs.synop.cinterop.synop_compute_kernel_catalog
import rs.synop.cinterop.synop_compute_resolve_flash_attn_version
import rs.synop.cinterop.synop_compute_rmsnorm
import rs.synop.cinterop.synop_dist_runtime_catalog
import rs.synop.cinterop.synop_graph_compiler_catalog
import rs.synop.cinterop.synop_io_bundle_free
import rs.synop.cinterop.synop_io_bundle_get_tensor
import rs.synop.cinterop.synop_io_deserialize_safetensors
import rs.synop.cinterop.synop_io_format_catalog
import rs.synop.cinterop.synop_io_serialize_safetensors
import rs.synop.cinterop.synop_last_error_utf8
import rs.synop.cinterop.synop_linalg_cholesky
import rs.synop.cinterop.synop_linalg_slogdet
import rs.synop.cinterop.synop_linalg_solve
import rs.synop.cinterop.synop_tensor_backend_catalog

private fun nativeLayer1And2Err(statusCode: UInt): SynopResult.Err = memScoped {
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

private fun wrapLayer1And2Tensor(
    status: UInt,
    ptr: CPointer<SynopTensorHandle>?,
): SynopResult<SynopTensor> {
    if (status != SYNOP_OK) {
        return nativeLayer1And2Err(status)
    }
    if (ptr == null) {
        return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "native tensor handle was null")
    }
    return SynopResult.Ok(SynopTensor(ptr))
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 2 Layer 1 Compute (`synop-compute`)
 * calling `rs.synop.cinterop.*` (`synop/synop_c_compute.h` via `ios/synop_ffi.def`).
 */
actual object SynopCompute {
    actual fun rmsNorm(x: SynopTensor, weight: SynopTensor, eps: Float): SynopResult<SynopTensor> = memScoped {
        val outY = alloc<CPointerVar<SynopTensorHandle>>()
        val status = synop_compute_rmsnorm(x.requireHandle(), weight.requireHandle(), eps, outY.ptr, null)
        wrapLayer1And2Tensor(status, outY.value)
    }

    actual fun silu(x: SynopTensor): SynopResult<SynopTensor> = memScoped {
        val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
        val status = synop_compute_activation(x.requireHandle(), SYNOP_ACT_SILU, 0.0f, 0.0f, outHandle.ptr)
        wrapLayer1And2Tensor(status, outHandle.value)
    }

    actual fun gelu(x: SynopTensor): SynopResult<SynopTensor> = memScoped {
        val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
        val status = synop_compute_activation(x.requireHandle(), SYNOP_ACT_GELU, 0.0f, 0.0f, outHandle.ptr)
        wrapLayer1And2Tensor(status, outHandle.value)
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
        return memScoped {
            var cap = 64
            var buf = allocArray<ByteVar>(cap)
            val outLen = alloc<size_tVar>()
            var status = synop_compute_resolve_flash_attn_version(
                smMajor.toUInt(),
                smMinor.toUInt(),
                requestedVersion,
                buf,
                cap.convert<size_t>(),
                outLen.ptr,
            )
            val needed = outLen.value.toInt()
            if (status != SYNOP_OK && needed + 1 > cap) {
                cap = needed + 1
                buf = allocArray<ByteVar>(cap)
                status = synop_compute_resolve_flash_attn_version(
                    smMajor.toUInt(),
                    smMinor.toUInt(),
                    requestedVersion,
                    buf,
                    cap.convert<size_t>(),
                    outLen.ptr,
                )
            }
            if (status != SYNOP_OK) {
                nativeLayer1And2Err(status)
            } else {
                val len = outLen.value.toInt()
                SynopResult.Ok(if (len > 0) buf.readBytes(len).decodeToString() else "")
            }
        }
    }
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 2 Layer 2 Linear Algebra (`synop-tensor`)
 * calling `rs.synop.cinterop.*` (`synop/synop_c_tensor.h` via `ios/synop_ffi.def`).
 */
actual object SynopLinalg {
    actual fun cholesky(a: SynopTensor): SynopResult<SynopTensor> = memScoped {
        val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
        val status = synop_linalg_cholesky(a.requireHandle(), false, outHandle.ptr)
        wrapLayer1And2Tensor(status, outHandle.value)
    }

    actual fun solve(a: SynopTensor, b: SynopTensor): SynopResult<SynopTensor> = memScoped {
        val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
        val status = synop_linalg_solve(a.requireHandle(), b.requireHandle(), outHandle.ptr)
        wrapLayer1And2Tensor(status, outHandle.value)
    }

    actual fun slogdet(a: SynopTensor): SynopResult<SlogdetResult> = memScoped {
        val out = alloc<SynopSlogdetResult>()
        val status = synop_linalg_slogdet(a.requireHandle(), out.ptr)
        if (status != SYNOP_OK) {
            nativeLayer1And2Err(status)
        } else {
            SynopResult.Ok(SlogdetResult(sign = out.sign, logabsdet = out.logabsdet))
        }
    }
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 2 Layer 2 Checkpoint & Tensor I/O (`synop-io`)
 * calling `rs.synop.cinterop.*` (`synop/synop_c_io.h` via `ios/synop_ffi.def`).
 */
actual object SynopIo {
    actual fun safetensorsRoundtrip(name: String, tensor: SynopTensor): SynopResult<SynopTensor> = memScoped {
        val namesArr = allocArray<CPointerVar<ByteVar>>(1)
        namesArr[0] = name.cstr.ptr
        val tensorsArr = allocArray<CPointerVar<SynopTensorHandle>>(1)
        tensorsArr[0] = tensor.requireHandle()

        val outLen = alloc<size_tVar>()
        val probeStatus = synop_io_serialize_safetensors(
            namesArr,
            tensorsArr,
            1.convert<size_t>(),
            null,
            null,
            0.convert<size_t>(),
            null,
            0.convert<size_t>(),
            outLen.ptr,
        )
        if (probeStatus != SYNOP_OK) {
            return@memScoped nativeLayer1And2Err(probeStatus)
        }
        val reqLen = outLen.value.toLong()
        if (reqLen <= 0L || reqLen > Int.MAX_VALUE) {
            return@memScoped SynopResult.err(SynopStatus.ERR_INVALID_ARG, "invalid safetensors length: $reqLen")
        }
        val buf = allocArray<UByteVar>(reqLen.toInt())
        val serStatus = synop_io_serialize_safetensors(
            namesArr,
            tensorsArr,
            1.convert<size_t>(),
            null,
            null,
            0.convert<size_t>(),
            buf,
            reqLen.convert<size_t>(),
            outLen.ptr,
        )
        if (serStatus != SYNOP_OK) {
            return@memScoped nativeLayer1And2Err(serStatus)
        }

        val outBundle = alloc<CPointerVar<SynopSafetensorsBundleHandle>>()
        val deserStatus = synop_io_deserialize_safetensors(buf, outLen.value, outBundle.ptr)
        if (deserStatus != SYNOP_OK) {
            return@memScoped nativeLayer1And2Err(deserStatus)
        }
        val bundle = outBundle.value
            ?: return@memScoped SynopResult.err(SynopStatus.ERR_NULL_POINTER, "native safetensors bundle was null")
        try {
            val outTensor = alloc<CPointerVar<SynopTensorHandle>>()
            val getStatus = synop_io_bundle_get_tensor(bundle, name, outTensor.ptr)
            wrapLayer1And2Tensor(getStatus, outTensor.value)
        } finally {
            synop_io_bundle_free(bundle)
        }
    }
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 2 Layer 1 & Layer 2 capability catalogs
 * calling `rs.synop.cinterop.*` (`synop_c_{compute,dist,graph,tensor,io}.h`).
 */
actual object SynopLayer1And2Catalog {
    actual fun catalogCounts(): SynopResult<Layer1And2CatalogCounts> = memScoped {
        val computeCat = alloc<SynopComputeKernelCatalog>()
        val computeSt = synop_compute_kernel_catalog(computeCat.ptr)
        if (computeSt != SYNOP_OK) {
            return@memScoped nativeLayer1And2Err(computeSt)
        }

        val distCat = alloc<SynopDistRuntimeCatalog>()
        val distSt = synop_dist_runtime_catalog(distCat.ptr)
        if (distSt != SYNOP_OK) {
            return@memScoped nativeLayer1And2Err(distSt)
        }

        val graphCat = alloc<SynopGraphCompilerCatalog>()
        val graphSt = synop_graph_compiler_catalog(graphCat.ptr)
        if (graphSt != SYNOP_OK) {
            return@memScoped nativeLayer1And2Err(graphSt)
        }

        val tensorCat = alloc<SynopTensorBackendCatalog>()
        val tensorSt = synop_tensor_backend_catalog(tensorCat.ptr)
        if (tensorSt != SYNOP_OK) {
            return@memScoped nativeLayer1And2Err(tensorSt)
        }

        val ioCat = alloc<SynopIoFormatCatalog>()
        val ioSt = synop_io_format_catalog(ioCat.ptr)
        if (ioSt != SYNOP_OK) {
            return@memScoped nativeLayer1And2Err(ioSt)
        }

        SynopResult.Ok(
            Layer1And2CatalogCounts(
                computeSymbolCount = computeCat.pub_use_symbol_count.toInt(),
                distSymbolCount = distCat.pub_use_symbol_count.toInt(),
                graphSymbolCount = graphCat.pub_use_symbol_count.toInt(),
                tensorSymbolCount = tensorCat.pub_use_symbol_count.toInt(),
                ioSymbolCount = ioCat.pub_use_symbol_count.toInt(),
            )
        )
    }
}
