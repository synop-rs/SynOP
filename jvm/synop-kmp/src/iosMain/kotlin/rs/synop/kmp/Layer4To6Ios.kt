@file:OptIn(ExperimentalForeignApi::class)

package rs.synop.kmp

import kotlin.concurrent.Volatile
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.FloatVar
import kotlinx.cinterop.UIntVar
import kotlinx.cinterop.ULongVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.convert
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.set
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.size_t
import platform.posix.size_tVar
import rs.synop.cinterop.SYNOP_OK
import rs.synop.cinterop.SynopFrameworkCatalog
import rs.synop.cinterop.SynopModelArchitectureCatalog
import rs.synop.cinterop.SynopRlCatalog
import rs.synop.cinterop.SynopServeCatalogInfo
import rs.synop.cinterop.SynopServeSampledTokenInfo
import rs.synop.cinterop.SynopServeSamplingParams
import rs.synop.cinterop.SynopServeTokenSamplerHandle
import rs.synop.cinterop.SynopUniformReplayBufferHandle
import rs.synop.cinterop.synop_framework_runtime_catalog
import rs.synop.cinterop.synop_last_error_utf8
import rs.synop.cinterop.synop_model_architecture_catalog
import rs.synop.cinterop.synop_model_builtin_recipe_count
import rs.synop.cinterop.synop_rl_catalog
import rs.synop.cinterop.synop_rl_grpo_advantages
import rs.synop.cinterop.synop_rl_uniform_replay_free
import rs.synop.cinterop.synop_rl_uniform_replay_len
import rs.synop.cinterop.synop_rl_uniform_replay_new
import rs.synop.cinterop.synop_rl_uniform_replay_push
import rs.synop.cinterop.synop_serve_catalog
import rs.synop.cinterop.synop_serve_sampling_params_greedy
import rs.synop.cinterop.synop_serve_token_sampler_free
import rs.synop.cinterop.synop_serve_token_sampler_new
import rs.synop.cinterop.synop_serve_token_sampler_step

private fun nativeLayer4To6Err(statusCode: UInt): SynopResult.Err = memScoped {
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

/**
 * iOS Kotlin/Native `actual` implementation for Stage 4 Layer 4 model architecture introspection
 * (`synop-model`) calling `rs.synop.cinterop.*` (`synop/synop_c_model.h` via `ios/synop_ffi.def`).
 */
actual object SynopModelMobile {
    actual fun architectureFamilyCount(): Int = memScoped {
        val outCount = alloc<size_tVar>()
        val status = synop_model_builtin_recipe_count(outCount.ptr)
        if (status != SYNOP_OK) {
            throw SynopException(nativeLayer4To6Err(status).error)
        }
        outCount.value.toInt()
    }
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 4 Layer 5 token sampling (`synop-serve`)
 * calling `rs.synop.cinterop.*` (`synop/synop_c_serve.h` via `ios/synop_ffi.def`).
 */
actual object SynopServeMobile {
    actual fun sampleGreedyToken(logits: FloatArray): SynopResult<Int> {
        if (logits.isEmpty()) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "logits must not be empty")
        }
        return memScoped {
            val params = alloc<SynopServeSamplingParams>()
            val paramSt = synop_serve_sampling_params_greedy(1u, params.ptr)
            if (paramSt != SYNOP_OK) {
                return@memScoped nativeLayer4To6Err(paramSt)
            }

            val outSampler = alloc<CPointerVar<SynopServeTokenSamplerHandle>>()
            val samplerSt = synop_serve_token_sampler_new(0uL, outSampler.ptr)
            if (samplerSt != SYNOP_OK) {
                return@memScoped nativeLayer4To6Err(samplerSt)
            }
            val sampler = outSampler.value
                ?: return@memScoped SynopResult.err(
                    SynopStatus.ERR_NULL_POINTER,
                    "native token sampler handle was null",
                )

            val emptyU32 = alloc<UIntVar>()
            emptyU32.value = 0u
            val info = alloc<SynopServeSampledTokenInfo>()
            val stepSt = logits.usePinned { logitsPin ->
                synop_serve_token_sampler_step(
                    sampler,
                    logitsPin.addressOf(0),
                    logits.size.convert<size_t>(),
                    params.ptr,
                    1uL,
                    0uL,
                    0u,
                    0.0f,
                    emptyU32.ptr,
                    0.convert<size_t>(),
                    emptyU32.ptr,
                    0.convert<size_t>(),
                    null,
                    0u,
                    info.ptr,
                )
            }
            synop_serve_token_sampler_free(sampler)

            if (stepSt != SYNOP_OK) {
                nativeLayer4To6Err(stepSt)
            } else {
                SynopResult.Ok(info.token_id.toInt())
            }
        }
    }
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 4 Layer 6 RL advantage estimation (`synop-rl`)
 * calling `rs.synop.cinterop.*` (`synop/synop_c_rl.h` via `ios/synop_ffi.def`).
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
        val len = rewards.size
        if (len == 0) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "grpoAdvantages inputs must not be empty",
            )
        }
        return memScoped {
            val gidsBuf = allocArray<ULongVar>(len)
            for (i in 0 until len) {
                gidsBuf[i] = groupIds[i].toULong()
            }
            val outAdv = FloatArray(len)
            val status = rewards.usePinned { rewPin ->
                outAdv.usePinned { outPin ->
                    synop_rl_grpo_advantages(
                        gidsBuf,
                        rewPin.addressOf(0),
                        len.convert<size_t>(),
                        scaleByStd,
                        eps,
                        outPin.addressOf(0),
                    )
                }
            }
            if (status == SYNOP_OK) {
                SynopResult.Ok(outAdv)
            } else {
                nativeLayer4To6Err(status)
            }
        }
    }
}

/**
 * iOS Kotlin/Native `actual` implementation of [SynopUniformReplayBuffer] calling
 * `rs.synop.cinterop.*` (`synop/synop_c_rl.h` via `ios/synop_ffi.def`).
 */
actual class SynopUniformReplayBuffer internal constructor(
    initialHandle: CPointer<SynopUniformReplayBufferHandle>,
) : AutoCloseable {
    @Volatile
    private var handle: CPointer<SynopUniformReplayBufferHandle>? = initialHandle

    private fun requireHandle(): CPointer<SynopUniformReplayBufferHandle> =
        handle ?: throw SynopException(
            SynopError(SynopStatus.ERR_NULL_POINTER, "SynopUniformReplayBuffer has been closed"),
        )

    actual fun push(
        obs: FloatArray,
        action: FloatArray,
        reward: Float,
        nextObs: FloatArray,
        terminated: Boolean,
        truncated: Boolean,
    ): SynopResult<Unit> {
        val current = handle ?: return SynopResult.err(
            SynopStatus.ERR_NULL_POINTER,
            "SynopUniformReplayBuffer has been closed",
        )
        return memScoped {
            val emptyF32 = alloc<FloatVar>()
            emptyF32.value = 0.0f
            val status = obs.usePinned { obsPin ->
                action.usePinned { actPin ->
                    nextObs.usePinned { nextPin ->
                        synop_rl_uniform_replay_push(
                            current,
                            if (obs.isEmpty()) emptyF32.ptr else obsPin.addressOf(0),
                            obs.size.convert<size_t>(),
                            if (action.isEmpty()) emptyF32.ptr else actPin.addressOf(0),
                            action.size.convert<size_t>(),
                            reward,
                            if (nextObs.isEmpty()) emptyF32.ptr else nextPin.addressOf(0),
                            nextObs.size.convert<size_t>(),
                            terminated,
                            truncated,
                            0.0f,
                            0.0f,
                        )
                    }
                }
            }
            if (status == SYNOP_OK) {
                SynopResult.Ok(Unit)
            } else {
                nativeLayer4To6Err(status)
            }
        }
    }

    actual fun size(): Long = memScoped {
        val outLen = alloc<size_tVar>()
        val status = synop_rl_uniform_replay_len(requireHandle(), outLen.ptr)
        if (status != SYNOP_OK) {
            throw SynopException(nativeLayer4To6Err(status).error)
        }
        outLen.value.toLong()
    }

    actual override fun close() {
        val current = handle
        if (current != null) {
            handle = null
            synop_rl_uniform_replay_free(current)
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
            return memScoped {
                val outHandle = alloc<CPointerVar<SynopUniformReplayBufferHandle>>()
                val status = synop_rl_uniform_replay_new(
                    capacity.convert<size_t>(),
                    42uL,
                    outHandle.ptr,
                )
                if (status != SYNOP_OK) {
                    return@memScoped nativeLayer4To6Err(status)
                }
                val ptr = outHandle.value
                    ?: return@memScoped SynopResult.err(
                        SynopStatus.ERR_NULL_POINTER,
                        "native replay buffer handle was null",
                    )
                SynopResult.Ok(SynopUniformReplayBuffer(ptr))
            }
        }
    }
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 4 Layer 4–6 capability catalogs
 * calling `rs.synop.cinterop.*` (`synop_c_{model,serve,framework,rl}.h`).
 */
actual object SynopLayer4To6Catalog {
    actual fun catalogCounts(): SynopResult<Layer4To6CatalogCounts> = memScoped {
        val modelCat = alloc<SynopModelArchitectureCatalog>()
        val modelSt = synop_model_architecture_catalog(modelCat.ptr)
        if (modelSt != SYNOP_OK) {
            return@memScoped nativeLayer4To6Err(modelSt)
        }

        val serveCat = alloc<SynopServeCatalogInfo>()
        val serveSt = synop_serve_catalog(serveCat.ptr)
        if (serveSt != SYNOP_OK) {
            return@memScoped nativeLayer4To6Err(serveSt)
        }

        val fwCat = alloc<SynopFrameworkCatalog>()
        val fwSt = synop_framework_runtime_catalog(fwCat.ptr)
        if (fwSt != SYNOP_OK) {
            return@memScoped nativeLayer4To6Err(fwSt)
        }

        val rlCat = alloc<SynopRlCatalog>()
        val rlSt = synop_rl_catalog(rlCat.ptr)
        if (rlSt != SYNOP_OK) {
            return@memScoped nativeLayer4To6Err(rlSt)
        }

        SynopResult.Ok(
            Layer4To6CatalogCounts(
                modelSymbolCount = modelCat.exported_symbol_count.toInt(),
                serveSymbolCount = serveCat.pub_use_symbol_count.toInt(),
                frameworkSymbolCount = fwCat.pub_use_symbol_count.toInt(),
                rlSymbolCount = rlCat.rl_pub_use_symbol_count.toInt(),
            ),
        )
    }
}
