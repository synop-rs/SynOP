@file:OptIn(ExperimentalForeignApi::class)

package rs.synop.kmp

import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.convert
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.toKString
import kotlinx.cinterop.value
import platform.posix.size_t
import platform.posix.size_tVar
import rs.synop.cinterop.SYNOP_OK
import rs.synop.cinterop.SynopCpuIsaInfo
import rs.synop.cinterop.SynopDTypeCodecCatalog
import rs.synop.cinterop.SynopGpuArchProfileInfo
import rs.synop.cinterop.SynopHalAbiCatalog
import rs.synop.cinterop.SynopOpSchemaSlotCatalog
import rs.synop.cinterop.synop_dtype_codec_catalog
import rs.synop.cinterop.synop_dtype_count
import rs.synop.cinterop.synop_dtype_name_at
import rs.synop.cinterop.synop_dtype_quant_scheme_count
import rs.synop.cinterop.synop_hal_abi_catalog
import rs.synop.cinterop.synop_hal_gpu_profile_from_sm
import rs.synop.cinterop.synop_hal_probe_cpu_isa
import rs.synop.cinterop.synop_last_error_utf8
import rs.synop.cinterop.synop_opschema_slot_catalog
import rs.synop.cinterop.synop_opschema_total_defined_core_ops

private fun nativeFoundationHalErr(statusCode: UInt): SynopResult.Err = memScoped {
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
 * iOS Kotlin/Native `actual` implementation for Stage 1 Foundation (`synop-dtype` + `synop-opschema`)
 * calling `rs.synop.cinterop.*` (`synop/synop_c_foundation.h` via `ios/synop_ffi.def`).
 */
actual object SynopFoundation {
    actual fun dtypeCount(): Int = synop_dtype_count().toInt()

    actual fun quantSchemeCount(): Int = synop_dtype_quant_scheme_count().toInt()

    actual fun dtypeAllNames(): List<String> {
        val count = synop_dtype_count().toInt()
        val result = ArrayList<String>(count)
        for (i in 0 until count) {
            memScoped {
                var cap = 128
                var buf = allocArray<ByteVar>(cap)
                val outLen = alloc<size_tVar>()
                var status = synop_dtype_name_at(i.convert<size_t>(), buf, cap.convert<size_t>(), outLen.ptr)
                val needed = outLen.value.toInt()
                if (status != SYNOP_OK && needed + 1 > cap) {
                    cap = needed + 1
                    buf = allocArray<ByteVar>(cap)
                    status = synop_dtype_name_at(i.convert<size_t>(), buf, cap.convert<size_t>(), outLen.ptr)
                }
                if (status != SYNOP_OK) {
                    throw SynopException(nativeFoundationHalErr(status).error)
                }
                val len = outLen.value.toInt()
                result.add(if (len > 0) buf.readBytes(len).decodeToString() else "")
            }
        }
        return result
    }

    actual fun opCoreCount(): Int = synop_opschema_total_defined_core_ops().toInt()

    actual fun dtypeCodecSummary(): SynopResult<DTypeSummary> = memScoped {
        val cat = alloc<SynopDTypeCodecCatalog>()
        val status = synop_dtype_codec_catalog(cat.ptr)
        if (status != SYNOP_OK) {
            return@memScoped nativeFoundationHalErr(status)
        }
        SynopResult.Ok(
            DTypeSummary(
                dtypeCount = synop_dtype_count().toInt(),
                quantSchemeCount = synop_dtype_quant_scheme_count().toInt(),
                complex32Bytes = cat.complex32_bytes.toInt(),
                complex64Bytes = cat.complex64_bytes.toInt(),
                complex128Bytes = cat.complex128_bytes.toInt(),
                complex256Bytes = cat.complex256_bytes.toInt(),
                ggufQ4_0BlockBytes = cat.gguf_q4_0_block_bytes.toInt(),
                ggufQ8_0BlockBytes = cat.gguf_q8_0_block_bytes.toInt(),
                ggufQ4KBlockBytes = cat.gguf_q4_k_block_bytes.toInt(),
                ggufQ5KBlockBytes = cat.gguf_q5_k_block_bytes.toInt(),
                ggufQ6KBlockBytes = cat.gguf_q6_k_block_bytes.toInt(),
                ggufIq2XxsBlockBytes = cat.gguf_iq2_xxs_block_bytes.toInt(),
                ggufIq4NlBlockBytes = cat.gguf_iq4_nl_block_bytes.toInt(),
                dtypeTagBytes = cat.dtype_tag_bytes.toInt(),
                storageFormatTagBytes = cat.storage_format_tag_bytes.toInt(),
            )
        )
    }

    actual fun opSchemaSummary(): SynopResult<OpSchemaSummary> = memScoped {
        val cat = alloc<SynopOpSchemaSlotCatalog>()
        val status = synop_opschema_slot_catalog(cat.ptr)
        if (status != SYNOP_OK) {
            return@memScoped nativeFoundationHalErr(status)
        }
        SynopResult.Ok(
            OpSchemaSummary(
                schemaAbiVersion = cat.schema_abi_version.toInt(),
                coreOpTableLen = cat.core_op_table_len.toInt(),
                coreOpSlotsLen = cat.core_op_slots_len.toInt(),
                activeSlotCount = cat.active_slot_count.toInt(),
                pathIdBytes = cat.path_id_bytes.toInt(),
                regionIdBytes = cat.region_id_bytes.toInt(),
                shardingSpecIdBytes = cat.sharding_spec_id_bytes.toInt(),
                symDimIdBytes = cat.sym_dim_id_bytes.toInt(),
                aliasGroupIdBytes = cat.alias_group_id_bytes.toInt(),
            )
        )
    }
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 1 Layer 0 HAL (`synop-hal`)
 * calling `rs.synop.cinterop.*` (`synop/synop_c_hal.h` via `ios/synop_ffi.def`).
 */
actual object SynopHal {
    actual fun cpuIsaSummary(): SynopResult<CpuIsaSummary> = memScoped {
        val info = alloc<SynopCpuIsaInfo>()
        val status = synop_hal_probe_cpu_isa(info.ptr)
        if (status != SYNOP_OK) {
            return@memScoped nativeFoundationHalErr(status)
        }
        SynopResult.Ok(
            CpuIsaSummary(
                vectorWidthBytes = info.vector_width_bytes.toInt(),
                forcedByEnv = info.forced_by_env.toInt() != 0,
                hasFma = info.has_fma.toInt() != 0,
                hasF16c = info.has_f16c.toInt() != 0,
                detectedIsa = info.detected_isa.toKString(),
                activeIsa = info.active_isa.toKString(),
            )
        )
    }

    actual fun gpuArchSmVersion(smCode: Int): SynopResult<Int> {
        if (smCode < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "SM code must be non-negative: $smCode")
        }
        return memScoped {
            val info = alloc<SynopGpuArchProfileInfo>()
            val status = synop_hal_gpu_profile_from_sm((smCode / 10).toUInt(), (smCode % 10).toUInt(), info.ptr)
            if (status != SYNOP_OK) {
                nativeFoundationHalErr(status)
            } else {
                SynopResult.Ok(info.sm_arch.toInt())
            }
        }
    }

    actual fun gpuArchSummary(smCode: Int): SynopResult<GpuArchSummary> {
        if (smCode < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "SM code must be non-negative: $smCode")
        }
        return memScoped {
            val info = alloc<SynopGpuArchProfileInfo>()
            val status = synop_hal_gpu_profile_from_sm((smCode / 10).toUInt(), (smCode % 10).toUInt(), info.ptr)
            if (status != SYNOP_OK) {
                return@memScoped nativeFoundationHalErr(status)
            }
            SynopResult.Ok(
                GpuArchSummary(
                    smArch = info.sm_arch.toInt(),
                    maxSmemPerSmBytes = info.max_smem_per_sm_bytes.toInt(),
                    tmemBytesPerSm = info.tmem_bytes_per_sm.toInt(),
                    supportsBf16 = info.supports_bf16.toInt() != 0,
                    supportsCpAsync = info.supports_cp_async.toInt() != 0,
                    supportsTma = info.supports_tma.toInt() != 0,
                    supportsCtaClusters = info.supports_cta_clusters.toInt() != 0,
                    supportsWgmma = info.supports_wgmma.toInt() != 0,
                    supportsTcgen05Tmem = info.supports_tcgen05_tmem.toInt() != 0,
                    supportsSm120BlockScaledMma = info.supports_sm120_block_scaled_mma.toInt() != 0,
                    supportsFp8Tensorcore = info.supports_fp8_tensorcore.toInt() != 0,
                    supportsNvfp4Hw = info.supports_nvfp4_hw.toInt() != 0,
                    supportsMxfpHw = info.supports_mxfp_hw.toInt() != 0,
                    requiresArchASuffix = info.requires_arch_a_suffix.toInt() != 0,
                    family = info.family.toKString(),
                    preferredFa = info.preferred_fa.toKString(),
                )
            )
        }
    }

    actual fun halSummary(): SynopResult<HalSummary> = memScoped {
        val cat = alloc<SynopHalAbiCatalog>()
        val status = synop_hal_abi_catalog(cat.ptr)
        if (status != SYNOP_OK) {
            return@memScoped nativeFoundationHalErr(status)
        }
        SynopResult.Ok(
            HalSummary(
                pjrtBufferTypeF32 = cat.pjrt_buffer_type_f32,
                pjrtBufferTypeF16 = cat.pjrt_buffer_type_f16,
                pjrtBufferTypeBf16 = cat.pjrt_buffer_type_bf16,
                pjrtBufferTypeU8 = cat.pjrt_buffer_type_u8,
                pjrtHostSemanticsImmutable = cat.pjrt_host_semantics_immutable,
                cudaVtableBytes = cat.cuda_vtable_bytes.toInt(),
                cublasltVtableBytes = cat.cublaslt_vtable_bytes.toInt(),
                cufftVtableBytes = cat.cufft_vtable_bytes.toInt(),
                hipVtableBytes = cat.hip_vtable_bytes.toInt(),
                metalVtableBytes = cat.metal_vtable_bytes.toInt(),
                vulkanVtableBytes = cat.vulkan_vtable_bytes.toInt(),
                pjrtVtableBytes = cat.pjrt_vtable_bytes.toInt(),
                simdVtableBytes = cat.simd_vtable_bytes.toInt(),
                pubUseSymbolCount = cat.pub_use_symbol_count.toInt(),
            )
        )
    }
}
