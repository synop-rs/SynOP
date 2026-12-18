package rs.synop.kmp

import rs.synop.framework.Framework as JavaFramework
import rs.synop.model.Model as JavaModel
import rs.synop.rl.Rl as JavaRl
import rs.synop.rl.UniformReplayBuffer as JavaUniformReplayBuffer
import rs.synop.safety.SynopError as JavaSynopError
import rs.synop.safety.SynopResult as JavaSynopResult
import rs.synop.serve.Serve as JavaServe
import rs.synop.serve.StatelessTokenSampler as JavaStatelessTokenSampler

private fun JavaSynopError.toKmpLayer4To6Error(): SynopError =
    SynopError(SynopStatus.fromCode(status().code()), message())

private fun <T, U> JavaSynopResult<T>.mapLayer4To6(transform: (T) -> U): SynopResult<U> =
    if (isOk) {
        SynopResult.Ok(transform(unwrap()))
    } else {
        SynopResult.Err(error().toKmpLayer4To6Error())
    }

private fun JavaSynopResult<Void>.toKmpLayer4To6Unit(): SynopResult<Unit> =
    if (isOk) {
        SynopResult.Ok(Unit)
    } else {
        SynopResult.Err(error().toKmpLayer4To6Error())
    }

/**
 * JVM `actual` implementation for Stage 4 Layer 4 model architecture introspection (`synop-model`)
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
 */
actual object SynopModelMobile {
    actual fun architectureFamilyCount(): Int {
        val res = JavaModel.builtinRecipeCount()
        if (!res.isOk) {
            throw SynopException(res.error().toKmpLayer4To6Error())
        }
        return res.unwrap().toInt()
    }
}

/**
 * JVM `actual` implementation for Stage 4 Layer 5 token sampling (`synop-serve`)
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
 */
actual object SynopServeMobile {
    actual fun sampleGreedyToken(logits: FloatArray): SynopResult<Int> {
        if (logits.isEmpty()) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "logits must not be empty")
        }
        val paramsRes = JavaServe.samplingParamsGreedy(1)
        if (!paramsRes.isOk) {
            return SynopResult.Err(paramsRes.error().toKmpLayer4To6Error())
        }
        val samplerRes = JavaStatelessTokenSampler.create(0L)
        if (!samplerRes.isOk) {
            return SynopResult.Err(samplerRes.error().toKmpLayer4To6Error())
        }
        return samplerRes.unwrap().use { sampler ->
            sampler.step(logits, paramsRes.unwrap()).mapLayer4To6 { it.tokenId() }
        }
    }
}

/**
 * JVM `actual` implementation for Stage 4 Layer 6 RL advantage estimation (`synop-rl`)
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
 */
actual object SynopRlMobile {
    actual fun grpoAdvantages(
        groupIds: LongArray,
        rewards: FloatArray,
        scaleByStd: Boolean,
        eps: Double,
    ): SynopResult<FloatArray> {
        if (groupIds.size != rewards.size) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "groupIds length (${groupIds.size}) must equal rewards length (${rewards.size})",
            )
        }
        if (rewards.isEmpty()) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "grpoAdvantages inputs must not be empty",
            )
        }
        return JavaRl.grpoAdvantages(groupIds, rewards, scaleByStd, eps).mapLayer4To6 { it }
    }
}

/**
 * JVM `actual` implementation of [SynopUniformReplayBuffer] backed by
 * Java 23 Panama FFM [JavaUniformReplayBuffer] (`:synop-java`).
 */
actual class SynopUniformReplayBuffer internal constructor(
    internal val delegate: JavaUniformReplayBuffer,
) : AutoCloseable {
    actual fun push(
        obs: FloatArray,
        action: FloatArray,
        reward: Float,
        nextObs: FloatArray,
        terminated: Boolean,
        truncated: Boolean,
    ): SynopResult<Unit> =
        delegate.push(obs, action, reward, nextObs, terminated, truncated, 0.0f, 0.0f)
            .toKmpLayer4To6Unit()

    actual fun size(): Long {
        val res = delegate.len()
        if (!res.isOk) {
            throw SynopException(res.error().toKmpLayer4To6Error())
        }
        return res.unwrap()
    }

    actual override fun close() {
        delegate.close()
    }

    actual companion object {
        actual fun create(capacity: Long): SynopResult<SynopUniformReplayBuffer> {
            if (capacity <= 0L) {
                return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "capacity must be positive: $capacity",
                )
            }
            return JavaUniformReplayBuffer.create(capacity, 42L)
                .mapLayer4To6(::SynopUniformReplayBuffer)
        }
    }
}

/**
 * JVM `actual` implementation for Stage 4 Layer 4–6 capability catalogs
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
 */
actual object SynopLayer4To6Catalog {
    actual fun catalogCounts(): SynopResult<Layer4To6CatalogCounts> {
        val modelRes = JavaModel.catalog()
        if (!modelRes.isOk) {
            return SynopResult.Err(modelRes.error().toKmpLayer4To6Error())
        }
        val serveRes = JavaServe.catalog()
        if (!serveRes.isOk) {
            return SynopResult.Err(serveRes.error().toKmpLayer4To6Error())
        }
        val frameworkRes = JavaFramework.runtimeCatalog()
        if (!frameworkRes.isOk) {
            return SynopResult.Err(frameworkRes.error().toKmpLayer4To6Error())
        }
        val rlRes = JavaRl.catalog()
        if (!rlRes.isOk) {
            return SynopResult.Err(rlRes.error().toKmpLayer4To6Error())
        }
        return SynopResult.Ok(
            Layer4To6CatalogCounts(
                modelSymbolCount = modelRes.unwrap().exportedSymbolCount(),
                serveSymbolCount = serveRes.unwrap().pubUseSymbolCount(),
                frameworkSymbolCount = frameworkRes.unwrap().pubUseSymbolCount(),
                rlSymbolCount = rlRes.unwrap().rlPubUseSymbolCount(),
            ),
        )
    }
}
