package rs.synop.kmp

/**
 * Sign and log-absolute-determinant pair mirroring C99 `SynopSlogdetResult`.
 */
data class SlogdetResult(
    val sign: Double,
    val logabsdet: Double,
)

/**
 * Live `pub use` parity symbol counts across Layer 1 (`compute`, `dist`, `graph`)
 * and Layer 2 (`tensor`/`linalg`, `io`) C99 capability catalogs.
 */
data class Layer1And2CatalogCounts(
    val computeSymbolCount: Int,
    val distSymbolCount: Int,
    val graphSymbolCount: Int,
    val tensorSymbolCount: Int,
    val ioSymbolCount: Int,
)

/**
 * Multiplatform Layer 1 Compute (`synop-compute`) mobile-critical kernel entry point.
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `Compute`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopCompute {
    fun rmsNorm(x: SynopTensor, weight: SynopTensor, eps: Float = 1e-5f): SynopResult<SynopTensor>
    fun silu(x: SynopTensor): SynopResult<SynopTensor>
    fun gelu(x: SynopTensor): SynopResult<SynopTensor>
    fun flashAttnResolveVersion(
        smMajor: Int,
        smMinor: Int,
        requestedVersion: String? = null,
    ): SynopResult<String>
}

/**
 * Multiplatform Layer 2 Linear Algebra (`synop-tensor` / `linalg`) entry point.
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `Linalg`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopLinalg {
    fun cholesky(a: SynopTensor): SynopResult<SynopTensor>
    fun solve(a: SynopTensor, b: SynopTensor): SynopResult<SynopTensor>
    fun slogdet(a: SynopTensor): SynopResult<SlogdetResult>
}

/**
 * Multiplatform Layer 2 Checkpoint & Tensor I/O (`synop-io`) entry point.
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `SynopIo`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopIo {
    fun safetensorsRoundtrip(name: String, tensor: SynopTensor): SynopResult<SynopTensor>
}

/**
 * Multiplatform Layer 1 & Layer 2 capability catalog introspection entry point
 * (`compute`, `dist`, `graph`, `tensor`, `io`).
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `Compute`/`Dist`/`Graph`/`Linalg`/`SynopIo`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopLayer1And2Catalog {
    fun catalogCounts(): SynopResult<Layer1And2CatalogCounts>
}
