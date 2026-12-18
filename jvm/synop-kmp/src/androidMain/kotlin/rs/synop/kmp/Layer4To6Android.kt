package rs.synop.kmp

import java.util.concurrent.atomic.AtomicLong
import rs.synop.jni.SynopJniBridge

private fun jniLayer4To6Err(statusCode: Int): SynopResult.Err {
    val status = SynopStatus.fromCode(statusCode)
    val message = SynopJniBridge.lastErrorUtf8() ?: ""
    return SynopResult.Err(SynopError(status, message))
}

/**
 * Android ART `actual` implementation for Stage 4 Layer 4 model architecture introspection
 * (`synop-model`) delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopModelMobile {
    actual fun architectureFamilyCount(): Int {
        val count = SynopJniBridge.modelArchitectureFamilyCount()
        if (count < 0) {
            val errCode = SynopJniBridge.lastErrorCode()
            val status = if (errCode == SynopJniBridge.SYNOP_OK) {
                SynopJniBridge.SYNOP_ERR_COMPUTE
            } else {
                errCode
            }
            throw SynopException(jniLayer4To6Err(status).error)
        }
        return count
    }
}

/**
 * Android ART `actual` implementation for Stage 4 Layer 5 token sampling (`synop-serve`)
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopServeMobile {
    actual fun sampleGreedyToken(logits: FloatArray): SynopResult<Int> {
        if (logits.isEmpty()) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "logits must not be empty")
        }
        val tokenOrErr = SynopJniBridge.serveSampleGreedyToken(logits)
        return if (tokenOrErr >= 0) {
            SynopResult.Ok(tokenOrErr)
        } else {
            jniLayer4To6Err(-tokenOrErr)
        }
    }
}

/**
 * Android ART `actual` implementation for Stage 4 Layer 6 RL advantage estimation (`synop-rl`)
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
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
        val outAdv = FloatArray(rewards.size)
        val status = SynopJniBridge.rlGrpoAdvantages(groupIds, rewards, scaleByStd, eps, outAdv)
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(outAdv)
        } else {
            jniLayer4To6Err(status)
        }
    }
}

/**
 * Android ART `actual` implementation of [SynopUniformReplayBuffer] delegating directly to
 * [SynopJniBridge] (`:synop-jni`).
 */
actual class SynopUniformReplayBuffer internal constructor(
    rawHandle: Long,
) : AutoCloseable {
    private val handle = AtomicLong(rawHandle)

    private fun requireHandle(): Long {
        val h = handle.get()
        if (h == 0L) {
            throw SynopException(
                SynopError(SynopStatus.ERR_NULL_POINTER, "SynopUniformReplayBuffer has been closed"),
            )
        }
        return h
    }

    actual fun push(
        obs: FloatArray,
        action: FloatArray,
        reward: Float,
        nextObs: FloatArray,
        terminated: Boolean,
        truncated: Boolean,
    ): SynopResult<Unit> {
        val h = handle.get()
        if (h == 0L) {
            return SynopResult.err(
                SynopStatus.ERR_NULL_POINTER,
                "SynopUniformReplayBuffer has been closed",
            )
        }
        val status = SynopJniBridge.rlUniformReplayPush(
            h,
            obs,
            action,
            reward,
            nextObs,
            terminated,
            truncated,
        )
        return if (status == SynopJniBridge.SYNOP_OK) {
            SynopResult.Ok(Unit)
        } else {
            jniLayer4To6Err(status)
        }
    }

    actual fun size(): Long {
        val len = SynopJniBridge.rlUniformReplayLen(requireHandle())
        if (len < 0L) {
            val errCode = SynopJniBridge.lastErrorCode()
            val status = if (errCode == SynopJniBridge.SYNOP_OK) {
                SynopJniBridge.SYNOP_ERR_COMPUTE
            } else {
                errCode
            }
            throw SynopException(jniLayer4To6Err(status).error)
        }
        return len
    }

    actual override fun close() {
        val h = handle.getAndSet(0L)
        if (h != 0L) {
            SynopJniBridge.rlUniformReplayFree(h)
        }
    }

    actual companion object {
        actual fun create(capacity: Long): SynopResult<SynopUniformReplayBuffer> {
            if (capacity <= 0L) {
                return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "capacity must be positive: $capacity",
                )
            }
            val h = SynopJniBridge.rlUniformReplayCreate(capacity)
            if (h == 0L) {
                val errCode = SynopJniBridge.lastErrorCode()
                val status = if (errCode == SynopJniBridge.SYNOP_OK) {
                    SynopJniBridge.SYNOP_ERR_INVALID_ARG
                } else {
                    errCode
                }
                return jniLayer4To6Err(status)
            }
            return SynopResult.Ok(SynopUniformReplayBuffer(h))
        }
    }
}

/**
 * Android ART `actual` implementation for Stage 4 Layer 4–6 capability catalogs
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopLayer4To6Catalog {
    actual fun catalogCounts(): SynopResult<Layer4To6CatalogCounts> {
        val modelCat = IntArray(SynopJniBridge.MODEL_CATALOG_LEN)
        val modelSt = SynopJniBridge.modelCatalogCounts(modelCat)
        if (modelSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer4To6Err(modelSt)
        }

        val serveCat = IntArray(SynopJniBridge.SERVE_CATALOG_LEN)
        val serveSt = SynopJniBridge.serveCatalogCounts(serveCat)
        if (serveSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer4To6Err(serveSt)
        }

        val fwCat = IntArray(SynopJniBridge.FRAMEWORK_CATALOG_LEN)
        val fwSt = SynopJniBridge.frameworkCatalogCounts(fwCat)
        if (fwSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer4To6Err(fwSt)
        }

        val rlCat = IntArray(SynopJniBridge.RL_CATALOG_LEN)
        val rlSt = SynopJniBridge.rlCatalogCounts(rlCat)
        if (rlSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer4To6Err(rlSt)
        }

        return SynopResult.Ok(
            Layer4To6CatalogCounts(
                modelSymbolCount = modelCat[0],
                serveSymbolCount = serveCat[11],
                frameworkSymbolCount = fwCat[0],
                rlSymbolCount = rlCat[0],
            ),
        )
    }
}
