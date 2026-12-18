package rs.synop.kmp

import rs.synop.jni.SynopJniBridge

private fun jniLayer3Err(statusCode: Int): SynopResult.Err {
    val status = SynopStatus.fromCode(statusCode)
    val message = SynopJniBridge.lastErrorUtf8() ?: ""
    return SynopResult.Err(SynopError(status, message))
}

/**
 * Android ART `actual` implementation for Stage 3 Layer 3 mobile vision (`synop-vision`)
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopVisionMobile {
    actual fun argb8888ToNchwF32(
        argbPixels: IntArray,
        width: Int,
        height: Int,
    ): SynopResult<TypedTensor<FiniteState>> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.visionArgb8888ToNchwF32(argbPixels, width, height, outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            val dims = longArrayOf(1L, 3L, height.toLong(), width.toLong())
            SynopResult.Ok(TypedTensor(SynopTensor(outHandle[0], dims)))
        } else {
            jniLayer3Err(status)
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
        val outIndices = IntArray(count)
        val kept = SynopJniBridge.visionBoxNms(boxesXyxy, scores, iouThreshold, outIndices)
        return if (kept >= 0) {
            SynopResult.Ok(outIndices.copyOf(kept))
        } else {
            jniLayer3Err(-kept)
        }
    }
}

/**
 * Android ART `actual` implementation for Stage 3 Layer 3 mobile audio (`synop-audio`)
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopAudioMobile {
    actual fun pcm16ToMonoTensorF32(
        pcmSamples: ShortArray,
        channels: Int,
    ): SynopResult<TypedTensor<FiniteState>> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.audioPcm16ToMonoTensorF32(pcmSamples, channels, outHandle)
        return if (status == SynopJniBridge.SYNOP_OK) {
            val numFrames = (pcmSamples.size / channels).toLong()
            SynopResult.Ok(TypedTensor(SynopTensor(outHandle[0], longArrayOf(numFrames))))
        } else {
            jniLayer3Err(status)
        }
    }

    actual fun logMelSpectrogram(
        waveform: SynopTensor,
        sampleRate: Int,
        nFft: Int,
        hopLength: Int,
        nMels: Int,
    ): SynopResult<SynopTensor> {
        val outHandle = LongArray(1)
        val status = SynopJniBridge.audioLogMelSpectrogram(
            waveform.requireHandle(),
            sampleRate,
            nFft,
            hopLength,
            nMels,
            outHandle,
        )
        return if (status == SynopJniBridge.SYNOP_OK) {
            val numel = SynopJniBridge.tensorNumel(outHandle[0])
            val numFrames = if (nMels > 0) numel / nMels.toLong() else 0L
            SynopResult.Ok(SynopTensor(outHandle[0], longArrayOf(numFrames, nMels.toLong())))
        } else {
            jniLayer3Err(status)
        }
    }
}

/**
 * Android ART `actual` implementation for Stage 3 Layer 3 mobile 3D Gaussian Splatting (`synop-3d`)
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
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
        if (!intrinsics.near.isFinite() || !intrinsics.far.isFinite() ||
            intrinsics.near <= 0.0f || intrinsics.far <= intrinsics.near
        ) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "invalid near/far planes: near=${intrinsics.near}, far=${intrinsics.far}",
            )
        }
        if (cameraPose7.size != 7) {
            return SynopResult.err(
                SynopStatus.ERR_INVALID_ARG,
                "cameraPose7 must have length 7 [qw, qx, qy, qz, tx, ty, tz], got ${cameraPose7.size}",
            )
        }
        val intrinsics9AndPose7 = floatArrayOf(
            intrinsics.fx, 0.0f, intrinsics.cx,
            0.0f, intrinsics.fy, intrinsics.cy,
            0.0f, 0.0f, 1.0f,
            cameraPose7[0], cameraPose7[1], cameraPose7[2], cameraPose7[3],
            cameraPose7[4], cameraPose7[5], cameraPose7[6],
        )
        val outHandle = LongArray(1)
        val status = SynopJniBridge.threeDCameraRender3dgs(
            means,
            scales,
            quats,
            opacities,
            colors,
            intrinsics9AndPose7,
            intrinsics.width,
            intrinsics.height,
            outHandle,
        )
        return if (status == SynopJniBridge.SYNOP_OK) {
            val dims = longArrayOf(intrinsics.height.toLong(), intrinsics.width.toLong(), 3L)
            SynopResult.Ok(SynopTensor(outHandle[0], dims))
        } else {
            jniLayer3Err(status)
        }
    }
}

/**
 * Android ART `actual` implementation for Stage 3 Layer 3 capability catalogs
 * delegating directly to [SynopJniBridge] (`:synop-jni`).
 */
actual object SynopLayer3Catalog {
    actual fun catalogCounts(): SynopResult<Layer3CatalogCounts> {
        val autogradCat = IntArray(SynopJniBridge.AUTOGRAD_RUNTIME_CATALOG_LEN)
        val autogradSt = SynopJniBridge.autogradCatalogCounts(autogradCat)
        if (autogradSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer3Err(autogradSt)
        }

        val nnCat = IntArray(SynopJniBridge.NN_CATALOG_LEN)
        val nnSt = SynopJniBridge.nnCatalogCounts(nnCat)
        if (nnSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer3Err(nnSt)
        }

        val visionCat = IntArray(SynopJniBridge.VISION_LAYER_CATALOG_LEN)
        val visionSt = SynopJniBridge.visionCatalogCounts(visionCat)
        if (visionSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer3Err(visionSt)
        }

        val audioCat = IntArray(SynopJniBridge.AUDIO_CATALOG_LEN)
        val audioSt = SynopJniBridge.audioCatalogCounts(audioCat)
        if (audioSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer3Err(audioSt)
        }

        val threeDCat = IntArray(SynopJniBridge.THREE_D_CATALOG_LEN)
        val threeDSt = SynopJniBridge.threeDCatalogCounts(threeDCat)
        if (threeDSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer3Err(threeDSt)
        }

        val inspectCat = IntArray(SynopJniBridge.INSPECT_RUNTIME_CATALOG_LEN)
        val inspectSt = SynopJniBridge.inspectCatalogCounts(inspectCat)
        if (inspectSt != SynopJniBridge.SYNOP_OK) {
            return jniLayer3Err(inspectSt)
        }

        return SynopResult.Ok(
            Layer3CatalogCounts(
                autogradSymbolCount = autogradCat[0],
                nnSymbolCount = nnCat[0],
                visionSymbolCount = visionCat[0],
                audioSymbolCount = audioCat[0],
                threeDSymbolCount = threeDCat[0],
                inspectSymbolCount = inspectCat[0],
            ),
        )
    }
}
