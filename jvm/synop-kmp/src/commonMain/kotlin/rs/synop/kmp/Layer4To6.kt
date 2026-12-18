package rs.synop.kmp

/**
 * Live exported / `pub use` symbol counts across all four Layer 4–6 C99 capability catalogs:
 * `model`, `serve`, `framework`, and `rl`.
 */
data class Layer4To6CatalogCounts(
    val modelSymbolCount: Int,
    val serveSymbolCount: Int,
    val frameworkSymbolCount: Int,
    val rlSymbolCount: Int,
)

/**
 * Multiplatform Layer 4 model architecture introspection entry point (`synop-model`).
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `Model`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopModelMobile {
    /**
     * Returns the number of built-in `ModelArchitectureRecipe` families registered in Rust.
     */
    fun architectureFamilyCount(): Int
}

/**
 * Multiplatform Layer 5 inference serving token sampling entry point (`synop-serve`).
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `Serve` + `StatelessTokenSampler`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopServeMobile {
    /**
     * Greedily selects the argmax token id from a vocabulary logit slice via Rust's
     * `StatelessTokenSampler`.
     */
    fun sampleGreedyToken(logits: FloatArray): SynopResult<Int>
}

/**
 * Multiplatform Layer 6 RL advantage estimation entry point (`synop-rl`).
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `Rl`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopRlMobile {
    /**
     * Computes group-normalized GRPO advantages for parallel `groupIds` and `rewards` slices.
     */
    fun grpoAdvantages(
        groupIds: LongArray,
        rewards: FloatArray,
        scaleByStd: Boolean = true,
        eps: Double = 1e-8,
    ): SynopResult<FloatArray>
}

/**
 * RAII multiplatform handle owning a native Rust `SynopUniformReplayBufferHandle`.
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `UniformReplayBuffer`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect class SynopUniformReplayBuffer : AutoCloseable {
    /**
     * Appends a single transition `(obs, action, reward, nextObs, terminated, truncated)` to the
     * ring buffer.
     */
    fun push(
        obs: FloatArray,
        action: FloatArray,
        reward: Float,
        nextObs: FloatArray,
        terminated: Boolean,
        truncated: Boolean,
    ): SynopResult<Unit>

    /**
     * Returns the current number of stored transitions in the buffer.
     */
    fun size(): Long

    override fun close()

    companion object {
        /**
         * Allocates a new native uniform replay buffer with the given positive [capacity].
         */
        fun create(capacity: Long): SynopResult<SynopUniformReplayBuffer>
    }
}

/**
 * Multiplatform Layer 4–6 capability catalog introspection entry point
 * (`model`, `serve`, `framework`, `rl`).
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java` `Model`/`Serve`/`Framework`/`Rl`)
 * - `androidMain`: Android ART JNI (`:synop-jni` `SynopJniBridge`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopLayer4To6Catalog {
    fun catalogCounts(): SynopResult<Layer4To6CatalogCounts>
}
