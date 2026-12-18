package rs.synop.kmp

import rs.synop.compute.Compute as JavaCompute
import rs.synop.compute.ComputeOps.ActivationOp as JavaActivationOp
import rs.synop.dist.Dist as JavaDist
import rs.synop.graph.Graph as JavaGraph
import rs.synop.io.SynopIo as JavaSynopIo
import rs.synop.linalg.Linalg as JavaLinalg
import rs.synop.safety.SynopError as JavaSynopError
import rs.synop.safety.SynopResult as JavaSynopResult

private fun JavaSynopError.toKmpLayer1And2Error(): SynopError =
    SynopError(SynopStatus.fromCode(status().code()), message())

private fun <T, U> JavaSynopResult<T>.mapLayer1And2(transform: (T) -> U): SynopResult<U> =
    if (isOk) {
        SynopResult.Ok(transform(unwrap()))
    } else {
        SynopResult.Err(error().toKmpLayer1And2Error())
    }

/**
 * JVM `actual` implementation for Stage 2 Layer 1 Compute (`synop-compute`)
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
 */
actual object SynopCompute {
    actual fun rmsNorm(x: SynopTensor, weight: SynopTensor, eps: Float): SynopResult<SynopTensor> =
        JavaCompute.rmsnorm(x.delegate, weight.delegate, eps).mapLayer1And2 { out ->
            out.rstd()?.close()
            SynopTensor(out.y())
        }

    actual fun silu(x: SynopTensor): SynopResult<SynopTensor> =
        JavaCompute.activation(x.delegate, JavaActivationOp.SILU).mapLayer1And2(::SynopTensor)

    actual fun gelu(x: SynopTensor): SynopResult<SynopTensor> =
        JavaCompute.activation(x.delegate, JavaActivationOp.GELU).mapLayer1And2(::SynopTensor)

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
        return JavaCompute.resolveFlashAttnVersion(smMajor, smMinor, requestedVersion).mapLayer1And2 { it }
    }
}

/**
 * JVM `actual` implementation for Stage 2 Layer 2 Linear Algebra (`synop-tensor`)
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
 */
actual object SynopLinalg {
    actual fun cholesky(a: SynopTensor): SynopResult<SynopTensor> =
        JavaLinalg.cholesky(a.delegate).mapLayer1And2(::SynopTensor)

    actual fun solve(a: SynopTensor, b: SynopTensor): SynopResult<SynopTensor> =
        JavaLinalg.solve(a.delegate, b.delegate).mapLayer1And2(::SynopTensor)

    actual fun slogdet(a: SynopTensor): SynopResult<SlogdetResult> =
        JavaLinalg.slogdet(a.delegate).mapLayer1And2 { res ->
            SlogdetResult(sign = res.sign(), logabsdet = res.logabsdet())
        }
}

/**
 * JVM `actual` implementation for Stage 2 Layer 2 Checkpoint & Tensor I/O (`synop-io`)
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
 */
actual object SynopIo {
    actual fun safetensorsRoundtrip(name: String, tensor: SynopTensor): SynopResult<SynopTensor> {
        val serRes = JavaSynopIo.serializeSafetensors(arrayOf(name), arrayOf(tensor.delegate), null, null)
        if (!serRes.isOk) {
            return SynopResult.Err(serRes.error().toKmpLayer1And2Error())
        }
        val bundleRes = JavaSynopIo.deserializeSafetensors(serRes.unwrap())
        if (!bundleRes.isOk) {
            return SynopResult.Err(bundleRes.error().toKmpLayer1And2Error())
        }
        return bundleRes.unwrap().use { bundle ->
            bundle.getTensor(name).mapLayer1And2(::SynopTensor)
        }
    }
}

/**
 * JVM `actual` implementation for Stage 2 Layer 1 & Layer 2 capability catalogs
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
 */
actual object SynopLayer1And2Catalog {
    actual fun catalogCounts(): SynopResult<Layer1And2CatalogCounts> {
        val computeRes = JavaCompute.kernelCatalog()
        if (!computeRes.isOk) {
            return SynopResult.Err(computeRes.error().toKmpLayer1And2Error())
        }
        val distRes = JavaDist.runtimeCatalog()
        if (!distRes.isOk) {
            return SynopResult.Err(distRes.error().toKmpLayer1And2Error())
        }
        val graphRes = JavaGraph.compilerCatalog()
        if (!graphRes.isOk) {
            return SynopResult.Err(graphRes.error().toKmpLayer1And2Error())
        }
        val tensorRes = JavaLinalg.backendCatalog()
        if (!tensorRes.isOk) {
            return SynopResult.Err(tensorRes.error().toKmpLayer1And2Error())
        }
        val ioRes = JavaSynopIo.formatCatalog()
        if (!ioRes.isOk) {
            return SynopResult.Err(ioRes.error().toKmpLayer1And2Error())
        }
        return SynopResult.Ok(
            Layer1And2CatalogCounts(
                computeSymbolCount = computeRes.unwrap().pubUseSymbolCount(),
                distSymbolCount = distRes.unwrap().pubUseSymbolCount(),
                graphSymbolCount = graphRes.unwrap().pubUseSymbolCount(),
                tensorSymbolCount = tensorRes.unwrap().pubUseSymbolCount(),
                ioSymbolCount = ioRes.unwrap().pubUseSymbolCount(),
            )
        )
    }
}
