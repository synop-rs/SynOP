package rs.synop.kmp

import rs.synop.audio.Audio as JavaAudio
import rs.synop.autograd.Autograd as JavaAutograd
import rs.synop.core.Tensor as JavaTensor
import rs.synop.inspect.Inspect as JavaInspect
import rs.synop.nn.Nn as JavaNn
import rs.synop.safety.SynopError as JavaSynopError
import rs.synop.safety.SynopResult as JavaSynopResult
import rs.synop.threed.CameraIntrinsics as JavaCameraIntrinsics
import rs.synop.threed.ThreeD as JavaThreeD
import rs.synop.vision.Vision as JavaVision
import rs.synop.vision.VisionBox4 as JavaVisionBox4

private fun JavaSynopError.toKmpLayer3Error(): SynopError =
    SynopError(SynopStatus.fromCode(status().code()), message())

private fun <T, U> JavaSynopResult<T>.mapLayer3(transform: (T) -> U): SynopResult<U> =
    if (isOk) {
        SynopResult.Ok(transform(unwrap()))
    } else {
        SynopResult.Err(error().toKmpLayer3Error())
    }

/**
 * JVM `actual` implementation for Stage 3 Layer 3 mobile vision (`synop-vision`)
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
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
        return JavaTensor.fromF32Finite(nchw, dims).mapLayer3 { t ->
            TypedTensor(SynopTensor(t))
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
        val boxes = Array(count) { i ->
            val base = i * 4
            JavaVisionBox4(
                boxesXyxy[base],
                boxesXyxy[base + 1],
                boxesXyxy[base + 2],
                boxesXyxy[base + 3],
            )
        }
        return JavaVision.nms2d(boxes, scores, iouThreshold).mapLayer3 { it }
    }
}

/**
 * JVM `actual` implementation for Stage 3 Layer 3 mobile audio (`synop-audio`)
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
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
        return JavaTensor.fromF32Finite(mono, longArrayOf(numFrames.toLong())).mapLayer3 { t ->
            TypedTensor(SynopTensor(t))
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
        val signalRes = waveform.delegate.toF32Array()
        if (!signalRes.isOk) {
            return SynopResult.Err(signalRes.error().toKmpLayer3Error())
        }
        val signal = signalRes.unwrap()
        if (signal.isEmpty()) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "waveform tensor must not be empty")
        }
        return JavaAudio.logMelSpectrogram(
            signal,
            sampleRate.toDouble(),
            nFft,
            hopLength,
            nMels,
            1e-6f,
        ).mapLayer3(::SynopTensor)
    }
}

/**
 * JVM `actual` implementation for Stage 3 Layer 3 mobile 3D Gaussian Splatting (`synop-3d`)
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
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

        val qw = cameraPose7[0]
        val qx = cameraPose7[1]
        val qy = cameraPose7[2]
        val qz = cameraPose7[3]
        val viewR = floatArrayOf(
            1.0f - 2.0f * (qy * qy + qz * qz),
            2.0f * (qx * qy - qz * qw),
            2.0f * (qx * qz + qy * qw),
            2.0f * (qx * qy + qz * qw),
            1.0f - 2.0f * (qx * qx + qz * qz),
            2.0f * (qy * qz - qx * qw),
            2.0f * (qx * qz - qy * qw),
            2.0f * (qy * qz + qx * qw),
            1.0f - 2.0f * (qx * qx + qy * qy),
        )
        val viewT = floatArrayOf(cameraPose7[4], cameraPose7[5], cameraPose7[6])
        val cam = JavaCameraIntrinsics(
            intrinsics.width,
            intrinsics.height,
            intrinsics.fx,
            intrinsics.fy,
            intrinsics.cx,
            intrinsics.cy,
            viewR,
            viewT,
        )

        val projRes = JavaThreeD.gaussianProjectSplats(means, scales, quats, colors, opacities, n, cam)
        if (!projRes.isOk) {
            return SynopResult.Err(projRes.error().toKmpLayer3Error())
        }

        return projRes.unwrap().use { proj ->
            val countRes = proj.count()
            if (!countRes.isOk) {
                return@use SynopResult.Err(countRes.error().toKmpLayer3Error())
            }
            val visCount = countRes.unwrap()
            if (visCount == 0L) {
                return@use JavaTensor.zerosF32(
                    longArrayOf(intrinsics.height.toLong(), intrinsics.width.toLong(), 3L),
                ).mapLayer3(::SynopTensor)
            }

            val m2dRes = proj.copyMeans2d()
            if (!m2dRes.isOk) return@use SynopResult.Err(m2dRes.error().toKmpLayer3Error())
            val conRes = proj.copyConics()
            if (!conRes.isOk) return@use SynopResult.Err(conRes.error().toKmpLayer3Error())
            val colRes = proj.copyColors()
            if (!colRes.isOk) return@use SynopResult.Err(colRes.error().toKmpLayer3Error())
            val opaRes = proj.copyOpacities()
            if (!opaRes.isOk) return@use SynopResult.Err(opaRes.error().toKmpLayer3Error())

            val tM2dRes = JavaTensor.fromF32(m2dRes.unwrap(), longArrayOf(visCount, 2L))
            if (!tM2dRes.isOk) return@use SynopResult.Err(tM2dRes.error().toKmpLayer3Error())
            tM2dRes.unwrap().use { tM2d ->
                val tConRes = JavaTensor.fromF32(conRes.unwrap(), longArrayOf(visCount, 3L))
                if (!tConRes.isOk) return@use SynopResult.Err(tConRes.error().toKmpLayer3Error())
                tConRes.unwrap().use { tCon ->
                    val tColRes = JavaTensor.fromF32(colRes.unwrap(), longArrayOf(visCount, 3L))
                    if (!tColRes.isOk) return@use SynopResult.Err(tColRes.error().toKmpLayer3Error())
                    tColRes.unwrap().use { tCol ->
                        val tOpaRes = JavaTensor.fromF32(opaRes.unwrap(), longArrayOf(visCount))
                        if (!tOpaRes.isOk) return@use SynopResult.Err(tOpaRes.error().toKmpLayer3Error())
                        tOpaRes.unwrap().use { tOpa ->
                            JavaThreeD.gaussianSplatRasterizeFwd(
                                tM2d,
                                tCon,
                                tCol,
                                tOpa,
                                intrinsics.height,
                                intrinsics.width,
                                floatArrayOf(0.0f, 0.0f, 0.0f),
                            ).mapLayer3 { out ->
                                out.transmittance()?.close()
                                SynopTensor(out.image())
                            }
                        }
                    }
                }
            }
        }
    }
}

/**
 * JVM `actual` implementation for Stage 3 Layer 3 capability catalogs
 * delegating directly to Java 23 Panama FFM (`:synop-java`).
 */
actual object SynopLayer3Catalog {
    actual fun catalogCounts(): SynopResult<Layer3CatalogCounts> {
        val autogradRes = JavaAutograd.runtimeCatalog()
        if (!autogradRes.isOk) {
            return SynopResult.Err(autogradRes.error().toKmpLayer3Error())
        }
        val nnRes = JavaNn.catalog()
        if (!nnRes.isOk) {
            return SynopResult.Err(nnRes.error().toKmpLayer3Error())
        }
        val visionRes = JavaVision.layerCatalog()
        if (!visionRes.isOk) {
            return SynopResult.Err(visionRes.error().toKmpLayer3Error())
        }
        val audioRes = JavaAudio.catalog()
        if (!audioRes.isOk) {
            return SynopResult.Err(audioRes.error().toKmpLayer3Error())
        }
        val threeDRes = JavaThreeD.catalog()
        if (!threeDRes.isOk) {
            return SynopResult.Err(threeDRes.error().toKmpLayer3Error())
        }
        val inspectRes = JavaInspect.runtimeCatalog()
        if (!inspectRes.isOk) {
            return SynopResult.Err(inspectRes.error().toKmpLayer3Error())
        }
        return SynopResult.Ok(
            Layer3CatalogCounts(
                autogradSymbolCount = autogradRes.unwrap().exportedSymbolCount(),
                nnSymbolCount = nnRes.unwrap().pubUseSymbolCount(),
                visionSymbolCount = visionRes.unwrap().pubUseSymbolCount(),
                audioSymbolCount = audioRes.unwrap().pubUseSymbolCount(),
                threeDSymbolCount = threeDRes.unwrap().pubUseSymbolCount(),
                inspectSymbolCount = inspectRes.unwrap().exportedSymbolCount(),
            ),
        )
    }
}
