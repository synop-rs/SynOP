package rs.synop.kmp

/**
 * Live `pub use` / exported symbol counts across all six Layer 3 C99 capability catalogs:
 * `autograd`, `nn`, `vision`, `audio`, `three_d`, and `inspect`.
 */
data class Layer3CatalogCounts(
    val autogradSymbolCount: Int,
    val nnSymbolCount: Int,
    val visionSymbolCount: Int,
    val audioSymbolCount: Int,
    val threeDSymbolCount: Int,
    val inspectSymbolCount: Int,
)

/**
 * Pinhole camera intrinsics for mobile 3D Gaussian Splatting (`synop-3d`).
 */
data class CameraIntrinsicsKmp(
    val fx: Float,
    val fy: Float,
    val cx: Float,
    val cy: Float,
    val width: Int,
    val height: Int,
    val near: Float = 0.1f,
    val far: Float = 100f,
)

/**
 * Multiplatform Layer 3 mobile vision entry point (`synop-vision`).
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `Vision` + `Tensor`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopVisionMobile {
    /**
     * Converts packed `ARGB_8888` camera/bitmap pixels into a normalized `[1, 3, height, width]`
     * `f32` tensor in `[0, 1]` with Rust-verified [FiniteState] typestate.
     */
    fun argb8888ToNchwF32(
        argbPixels: IntArray,
        width: Int,
        height: Int,
    ): SynopResult<TypedTensor<FiniteState>>

    /**
     * Runs 2D non-maximum suppression on flattened `[x1, y1, x2, y2]` boxes and returns the kept
     * box indices sorted by descending score.
     */
    fun boxNms(
        boxesXyxy: FloatArray,
        scores: FloatArray,
        iouThreshold: Float,
    ): SynopResult<IntArray>
}

/**
 * Multiplatform Layer 3 mobile audio entry point (`synop-audio`).
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `Audio` + `Tensor`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopAudioMobile {
    /**
     * Downmixes interleaved signed 16-bit PCM microphone samples into a mono `f32` waveform tensor
     * normalized to `[-1, 1]` with Rust-verified [FiniteState] typestate.
     */
    fun pcm16ToMonoTensorF32(
        pcmSamples: ShortArray,
        channels: Int,
    ): SynopResult<TypedTensor<FiniteState>>

    /**
     * Computes a log-mel spectrogram tensor (`[numFrames, nMels]`) from a 1D waveform tensor.
     */
    fun logMelSpectrogram(
        waveform: SynopTensor,
        sampleRate: Int,
        nFft: Int,
        hopLength: Int,
        nMels: Int,
    ): SynopResult<SynopTensor>
}

/**
 * Multiplatform Layer 3 mobile 3D Gaussian Splatting entry point (`synop-3d`).
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `ThreeD`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopThreeDMobile {
    /**
     * Projects 3D Gaussians using [intrinsics] and `cameraPose7` (`[qw, qx, qy, qz, tx, ty, tz]`)
     * and rasterizes an `[height, width, 3]` RGB image tensor.
     */
    fun renderGaussianSplatCamera(
        means: FloatArray,
        scales: FloatArray,
        quats: FloatArray,
        opacities: FloatArray,
        colors: FloatArray,
        intrinsics: CameraIntrinsicsKmp,
        cameraPose7: FloatArray,
    ): SynopResult<SynopTensor>
}

/**
 * Multiplatform Layer 3 capability catalog introspection entry point
 * (`autograd`, `nn`, `vision`, `audio`, `three_d`, `inspect`).
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `Autograd`/`Nn`/`Vision`/`Audio`/`ThreeD`/`Inspect`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopLayer3Catalog {
    fun catalogCounts(): SynopResult<Layer3CatalogCounts>
}
