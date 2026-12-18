@file:OptIn(ExperimentalForeignApi::class)

package rs.synop.kmp

import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.FloatVar
import kotlinx.cinterop.UIntVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.convert
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.set
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.size_t
import platform.posix.size_tVar
import rs.synop.cinterop.SYNOP_OK
import rs.synop.cinterop.SynopAudioCatalog
import rs.synop.cinterop.SynopAutogradRuntimeCatalog
import rs.synop.cinterop.SynopCameraIntrinsics
import rs.synop.cinterop.SynopInspectRuntimeCatalog
import rs.synop.cinterop.SynopNnCatalog
import rs.synop.cinterop.SynopProjectedSplatSetHandle
import rs.synop.cinterop.SynopTensorHandle
import rs.synop.cinterop.SynopThreeDCatalog
import rs.synop.cinterop.SynopVisionBox4
import rs.synop.cinterop.SynopVisionLayerCatalog
import rs.synop.cinterop.synop_3d_catalog
import rs.synop.cinterop.synop_3d_gaussian_project_splats
import rs.synop.cinterop.synop_3d_gaussian_splat_rasterize_fwd
import rs.synop.cinterop.synop_3d_projected_splats_copy_colors
import rs.synop.cinterop.synop_3d_projected_splats_copy_conics
import rs.synop.cinterop.synop_3d_projected_splats_copy_means2d
import rs.synop.cinterop.synop_3d_projected_splats_copy_opacities
import rs.synop.cinterop.synop_3d_projected_splats_count
import rs.synop.cinterop.synop_3d_projected_splats_free
import rs.synop.cinterop.synop_audio_catalog
import rs.synop.cinterop.synop_audio_log_mel_spectrogram
import rs.synop.cinterop.synop_autograd_runtime_catalog
import rs.synop.cinterop.synop_inspect_runtime_catalog
import rs.synop.cinterop.synop_last_error_utf8
import rs.synop.cinterop.synop_nn_catalog
import rs.synop.cinterop.synop_tensor_copy_f32
import rs.synop.cinterop.synop_tensor_free
import rs.synop.cinterop.synop_tensor_from_f32
import rs.synop.cinterop.synop_tensor_from_f32_finite
import rs.synop.cinterop.synop_tensor_numel
import rs.synop.cinterop.synop_tensor_zeros_f32
import rs.synop.cinterop.synop_vision_layer_catalog
import rs.synop.cinterop.synop_vision_nms_2d

private fun nativeLayer3Err(statusCode: UInt): SynopResult.Err = memScoped {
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

private fun wrapLayer3Tensor(
    status: UInt,
    ptr: CPointer<SynopTensorHandle>?,
): SynopResult<SynopTensor> {
    if (status != SYNOP_OK) {
        return nativeLayer3Err(status)
    }
    if (ptr == null) {
        return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "native tensor handle was null")
    }
    return SynopResult.Ok(SynopTensor(ptr))
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 3 Layer 3 mobile vision (`synop-vision`)
 * calling `rs.synop.cinterop.*` (`synop/synop_c_vision.h` via `ios/synop_ffi.def`).
 */
actual object SynopVisionMobile {
    actual fun argb8888ToNchwF32(
        argbPixels: IntArray,
        width: Int,
        height: Int,
    ): SynopResult<TypedTensor<FiniteState>> {
        if (width <= 0 || height <= 0) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "width and height must be positive: ${width}x${height}",
            )
        }
        val planeSizeLong = width.toLong() * height.toLong()
        if (planeSizeLong > Int.MAX_VALUE.toLong() / 3L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "image dimensions overflow f32 buffer")
        }
        val planeSize = planeSizeLong.toInt()
        if (argbPixels.size < planeSize) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "argbPixels length (${argbPixels.size}) < width*height ($planeSize)",
            )
        }
        val nchw = FloatArray(planeSize * 3)
        val inv255 = 1.0f / 255.0f
        val gOff = planeSize
        val bOff = planeSize * 2
        for (i in 0 until planeSize) {
            val px = argbPixels[i]
            nchw[i] = ((px ushr 16) and 0xFF) * inv255
            nchw[gOff + i] = ((px ushr 8) and 0xFF) * inv255
            nchw[bOff + i] = (px and 0xFF) * inv255
        }
        val dims = longArrayOf(1L, 3L, height.toLong(), width.toLong())
        return memScoped {
            val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
            nchw.usePinned { dataPin ->
                dims.usePinned { dimsPin ->
                    val status = synop_tensor_from_f32_finite(
                        dataPin.addressOf(0),
                        nchw.size.convert<size_t>(),
                        dimsPin.addressOf(0),
                        dims.size.convert<size_t>(),
                        outHandle.ptr,
                    )
                    wrapLayer3Tensor(status, outHandle.value).map(::TypedTensor)
                }
            }
        }
    }

    actual fun boxNms(
        boxesXyxy: FloatArray,
        scores: FloatArray,
        iouThreshold: Float,
    ): SynopResult<IntArray> {
        val count = scores.size
        if (boxesXyxy.size != count * 4) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "boxesXyxy length (${boxesXyxy.size}) must equal scores.size * 4 (${count * 4})",
            )
        }
        if (count == 0) {
            return SynopResult.Ok(IntArray(0))
        }
        return memScoped {
            val boxes = allocArray<SynopVisionBox4>(count)
            for (i in 0 until count) {
                val base = i * 4
                boxes[i].x1 = boxesXyxy[base]
                boxes[i].y1 = boxesXyxy[base + 1]
                boxes[i].x2 = boxesXyxy[base + 2]
                boxes[i].y2 = boxesXyxy[base + 3]
            }
            val outKeep = allocArray<UIntVar>(count)
            val outLen = alloc<size_tVar>()
            scores.usePinned { scoresPin ->
                val status = synop_vision_nms_2d(
                    boxes,
                    scoresPin.addressOf(0),
                    count.convert<size_t>(),
                    iouThreshold,
                    outKeep,
                    count.convert<size_t>(),
                    outLen.ptr,
                )
                if (status != SYNOP_OK) {
                    nativeLayer3Err(status)
                } else {
                    val kept = outLen.value.toInt()
                    SynopResult.Ok(IntArray(kept) { idx -> outKeep[idx].toInt() })
                }
            }
        }
    }
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 3 Layer 3 mobile audio (`synop-audio`)
 * calling `rs.synop.cinterop.*` (`synop/synop_c_audio.h` via `ios/synop_ffi.def`).
 */
actual object SynopAudioMobile {
    actual fun pcm16ToMonoTensorF32(
        pcmSamples: ShortArray,
        channels: Int,
    ): SynopResult<TypedTensor<FiniteState>> {
        if (channels <= 0 || pcmSamples.isEmpty() || pcmSamples.size % channels != 0) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "invalid PCM16 input: samples=${pcmSamples.size}, channels=$channels",
            )
        }
        val numFrames = pcmSamples.size / channels
        val mono = FloatArray(numFrames)
        val scale = 1.0f / (32768.0f * channels.toFloat())
        for (f in 0 until numFrames) {
            var acc = 0.0f
            val base = f * channels
            for (c in 0 until channels) {
                acc += pcmSamples[base + c].toFloat()
            }
            mono[f] = acc * scale
        }
        val dims = longArrayOf(numFrames.toLong())
        return memScoped {
            val outHandle = alloc<CPointerVar<SynopTensorHandle>>()
            mono.usePinned { dataPin ->
                dims.usePinned { dimsPin ->
                    val status = synop_tensor_from_f32_finite(
                        dataPin.addressOf(0),
                        mono.size.convert<size_t>(),
                        dimsPin.addressOf(0),
                        dims.size.convert<size_t>(),
                        outHandle.ptr,
                    )
                    wrapLayer3Tensor(status, outHandle.value).map(::TypedTensor)
                }
            }
        }
    }

    actual fun logMelSpectrogram(
        waveform: SynopTensor,
        sampleRate: Int,
        nFft: Int,
        hopLength: Int,
        nMels: Int,
    ): SynopResult<SynopTensor> {
        if (sampleRate <= 0 || nFft <= 0 || hopLength <= 0 || nMels <= 0) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "sampleRate, nFft, hopLength, and nMels must be positive",
            )
        }
        return memScoped {
            val wfHandle = waveform.requireHandle()
            val outNumel = alloc<size_tVar>()
            val numelSt = synop_tensor_numel(wfHandle, outNumel.ptr)
            if (numelSt != SYNOP_OK) {
                return@memScoped nativeLayer3Err(numelSt)
            }
            val numel = outNumel.value.toLong()
            if (numel <= 0L || numel > Int.MAX_VALUE) {
                return@memScoped SynopResult.err(SynopStatus.ERR_INVALID_ARG, "invalid waveform numel: $numel")
            }
            val buf = allocArray<FloatVar>(numel.toInt())
            val copySt = synop_tensor_copy_f32(wfHandle, buf, numel.convert<size_t>())
            if (copySt != SYNOP_OK) {
                return@memScoped nativeLayer3Err(copySt)
            }
            val outMel = alloc<CPointerVar<SynopTensorHandle>>()
            val melSt = synop_audio_log_mel_spectrogram(
                buf,
                numel.convert<size_t>(),
                sampleRate.toDouble(),
                nFft.toUInt(),
                hopLength.toUInt(),
                nMels.toUInt(),
                1e-6f,
                outMel.ptr,
            )
            wrapLayer3Tensor(melSt, outMel.value)
        }
    }
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 3 Layer 3 mobile 3D Gaussian Splatting
 * (`synop-3d`) calling `rs.synop.cinterop.*` (`synop/synop_c_three_d.h` via `ios/synop_ffi.def`).
 */
actual object SynopThreeDMobile {
    actual fun renderGaussianSplatCamera(
        means: FloatArray,
        scales: FloatArray,
        quats: FloatArray,
        opacities: FloatArray,
        colors: FloatArray,
        intrinsics: CameraIntrinsicsKmp,
        cameraPose7: FloatArray,
    ): SynopResult<SynopTensor> {
        if (intrinsics.width <= 0 || intrinsics.height <= 0) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "camera dimensions must be positive: ${intrinsics.width}x${intrinsics.height}",
            )
        }
        if (!intrinsics.near.isFinite() || !intrinsics.far.isFinite() ||
            intrinsics.near <= 0.0f || intrinsics.far <= intrinsics.near
        ) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "invalid near/far planes: near=${intrinsics.near}, far=${intrinsics.far}",
            )
        }
        val n = opacities.size
        if (n <= 0 ||
            means.size != n * 3 ||
            scales.size != n * 3 ||
            quats.size != n * 4 ||
            colors.size != n * 3
        ) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "mismatched Gaussian attribute array sizes")
        }
        if (cameraPose7.size != 7) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "cameraPose7 must have length 7 [qw, qx, qy, qz, tx, ty, tz], got ${cameraPose7.size}",
            )
        }

        return memScoped {
            val cam = alloc<SynopCameraIntrinsics>()
            cam.width = intrinsics.width.toUInt()
            cam.height = intrinsics.height.toUInt()
            cam.fx = intrinsics.fx
            cam.fy = intrinsics.fy
            cam.cx = intrinsics.cx
            cam.cy = intrinsics.cy
            val qw = cameraPose7[0]
            val qx = cameraPose7[1]
            val qy = cameraPose7[2]
            val qz = cameraPose7[3]
            cam.view_r[0] = 1.0f - 2.0f * (qy * qy + qz * qz)
            cam.view_r[1] = 2.0f * (qx * qy - qz * qw)
            cam.view_r[2] = 2.0f * (qx * qz + qy * qw)
            cam.view_r[3] = 2.0f * (qx * qy + qz * qw)
            cam.view_r[4] = 1.0f - 2.0f * (qx * qx + qz * qz)
            cam.view_r[5] = 2.0f * (qy * qz - qx * qw)
            cam.view_r[6] = 2.0f * (qx * qz - qy * qw)
            cam.view_r[7] = 2.0f * (qy * qz + qx * qw)
            cam.view_r[8] = 1.0f - 2.0f * (qx * qx + qy * qy)
            cam.view_t[0] = cameraPose7[4]
            cam.view_t[1] = cameraPose7[5]
            cam.view_t[2] = cameraPose7[6]

            val outProj = alloc<CPointerVar<SynopProjectedSplatSetHandle>>()
            val projSt = means.usePinned { mPin ->
                scales.usePinned { sPin ->
                    quats.usePinned { qPin ->
                        colors.usePinned { cPin ->
                            opacities.usePinned { oPin ->
                                synop_3d_gaussian_project_splats(
                                    mPin.addressOf(0),
                                    sPin.addressOf(0),
                                    qPin.addressOf(0),
                                    cPin.addressOf(0),
                                    oPin.addressOf(0),
                                    n.convert<size_t>(),
                                    cam.ptr,
                                    outProj.ptr,
                                )
                            }
                        }
                    }
                }
            }
            if (projSt != SYNOP_OK) {
                return@memScoped nativeLayer3Err(projSt)
            }
            val proj = outProj.value
                ?: return@memScoped SynopResult.err(SynopStatus.ERR_NULL_POINTER, "projected splat set handle was null")

            val visCountVar = alloc<size_tVar>()
            val countSt = synop_3d_projected_splats_count(proj, visCountVar.ptr)
            if (countSt != SYNOP_OK) {
                synop_3d_projected_splats_free(proj)
                return@memScoped nativeLayer3Err(countSt)
            }
            val visCount = visCountVar.value.toInt()
            if (visCount == 0) {
                synop_3d_projected_splats_free(proj)
                val imgDims = longArrayOf(intrinsics.height.toLong(), intrinsics.width.toLong(), 3L)
                val blank = alloc<CPointerVar<SynopTensorHandle>>()
                val blankSt = imgDims.usePinned { dimsPin ->
                    synop_tensor_zeros_f32(dimsPin.addressOf(0), imgDims.size.convert<size_t>(), blank.ptr)
                }
                return@memScoped wrapLayer3Tensor(blankSt, blank.value)
            }

            val m2dBuf = allocArray<FloatVar>(visCount * 2)
            val conBuf = allocArray<FloatVar>(visCount * 3)
            val colBuf = allocArray<FloatVar>(visCount * 3)
            val opaBuf = allocArray<FloatVar>(visCount)
            val outLen = alloc<size_tVar>()

            var st = synop_3d_projected_splats_copy_means2d(
                proj, m2dBuf, (visCount * 2).convert<size_t>(), outLen.ptr,
            )
            if (st == SYNOP_OK) {
                st = synop_3d_projected_splats_copy_conics(
                    proj, conBuf, (visCount * 3).convert<size_t>(), outLen.ptr,
                )
            }
            if (st == SYNOP_OK) {
                st = synop_3d_projected_splats_copy_colors(
                    proj, colBuf, (visCount * 3).convert<size_t>(), outLen.ptr,
                )
            }
            if (st == SYNOP_OK) {
                st = synop_3d_projected_splats_copy_opacities(
                    proj, opaBuf, visCount.convert<size_t>(), outLen.ptr,
                )
            }
            synop_3d_projected_splats_free(proj)
            if (st != SYNOP_OK) {
                return@memScoped nativeLayer3Err(st)
            }

            val tM2d = alloc<CPointerVar<SynopTensorHandle>>()
            val tCon = alloc<CPointerVar<SynopTensorHandle>>()
            val tCol = alloc<CPointerVar<SynopTensorHandle>>()
            val tOpa = alloc<CPointerVar<SynopTensorHandle>>()
            val d2 = longArrayOf(visCount.toLong(), 2L)
            val d3 = longArrayOf(visCount.toLong(), 3L)
            val d1 = longArrayOf(visCount.toLong())

            st = d2.usePinned { pin ->
                synop_tensor_from_f32(m2dBuf, (visCount * 2).convert<size_t>(), pin.addressOf(0), 2.convert<size_t>(), tM2d.ptr)
            }
            if (st == SYNOP_OK) {
                st = d3.usePinned { pin ->
                    synop_tensor_from_f32(conBuf, (visCount * 3).convert<size_t>(), pin.addressOf(0), 2.convert<size_t>(), tCon.ptr)
                }
            }
            if (st == SYNOP_OK) {
                st = d3.usePinned { pin ->
                    synop_tensor_from_f32(colBuf, (visCount * 3).convert<size_t>(), pin.addressOf(0), 2.convert<size_t>(), tCol.ptr)
                }
            }
            if (st == SYNOP_OK) {
                st = d1.usePinned { pin ->
                    synop_tensor_from_f32(opaBuf, visCount.convert<size_t>(), pin.addressOf(0), 1.convert<size_t>(), tOpa.ptr)
                }
            }

            val outImg = alloc<CPointerVar<SynopTensorHandle>>()
            val outTr = alloc<CPointerVar<SynopTensorHandle>>()
            val bgRgb = allocArray<FloatVar>(3)
            bgRgb[0] = 0.0f
            bgRgb[1] = 0.0f
            bgRgb[2] = 0.0f
            if (st == SYNOP_OK) {
                st = synop_3d_gaussian_splat_rasterize_fwd(
                    tM2d.value,
                    tCon.value,
                    tCol.value,
                    tOpa.value,
                    intrinsics.height.toUInt(),
                    intrinsics.width.toUInt(),
                    bgRgb,
                    outImg.ptr,
                    outTr.ptr,
                )
            }

            outTr.value?.let { synop_tensor_free(it) }
            tOpa.value?.let { synop_tensor_free(it) }
            tCol.value?.let { synop_tensor_free(it) }
            tCon.value?.let { synop_tensor_free(it) }
            tM2d.value?.let { synop_tensor_free(it) }

            wrapLayer3Tensor(st, outImg.value)
        }
    }
}

/**
 * iOS Kotlin/Native `actual` implementation for Stage 3 Layer 3 capability catalogs
 * calling `rs.synop.cinterop.*` (`synop_c_{autograd,nn,vision,audio,three_d,inspect}.h`).
 */
actual object SynopLayer3Catalog {
    actual fun catalogCounts(): SynopResult<Layer3CatalogCounts> = memScoped {
        val autogradCat = alloc<SynopAutogradRuntimeCatalog>()
        val autogradSt = synop_autograd_runtime_catalog(autogradCat.ptr)
        if (autogradSt != SYNOP_OK) {
            return@memScoped nativeLayer3Err(autogradSt)
        }

        val nnCat = alloc<SynopNnCatalog>()
        val nnSt = synop_nn_catalog(nnCat.ptr)
        if (nnSt != SYNOP_OK) {
            return@memScoped nativeLayer3Err(nnSt)
        }

        val visionCat = alloc<SynopVisionLayerCatalog>()
        val visionSt = synop_vision_layer_catalog(visionCat.ptr)
        if (visionSt != SYNOP_OK) {
            return@memScoped nativeLayer3Err(visionSt)
        }

        val audioCat = alloc<SynopAudioCatalog>()
        val audioSt = synop_audio_catalog(audioCat.ptr)
        if (audioSt != SYNOP_OK) {
            return@memScoped nativeLayer3Err(audioSt)
        }

        val threeDCat = alloc<SynopThreeDCatalog>()
        val threeDSt = synop_3d_catalog(threeDCat.ptr)
        if (threeDSt != SYNOP_OK) {
            return@memScoped nativeLayer3Err(threeDSt)
        }

        val inspectCat = alloc<SynopInspectRuntimeCatalog>()
        val inspectSt = synop_inspect_runtime_catalog(inspectCat.ptr)
        if (inspectSt != SYNOP_OK) {
            return@memScoped nativeLayer3Err(inspectSt)
        }

        SynopResult.Ok(
            Layer3CatalogCounts(
                autogradSymbolCount = autogradCat.exported_symbol_count.toInt(),
                nnSymbolCount = nnCat.pub_use_symbol_count.toInt(),
                visionSymbolCount = visionCat.pub_use_symbol_count.toInt(),
                audioSymbolCount = audioCat.pub_use_symbol_count.toInt(),
                threeDSymbolCount = threeDCat.pub_use_symbol_count.toInt(),
                inspectSymbolCount = inspectCat.exported_symbol_count.toInt(),
            ),
        )
    }
}
