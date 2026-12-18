package rs.synop.kmp

/**
 * Multiplatform runtime entry point for SynOP metadata, Rust-verified domain scalars,
 * `DeviceNumericStatus` latch inspection, and Layer 6 RL kernels.
 *
 * Platform actuals:
 * - `jvmMain`: Java 23 Panama FFM (`:synop-java`)
 * - `androidMain`: Android ART JNI (`:synop-jni`)
 * - `iosMain`: Kotlin/Native C interop (`rs.synop.cinterop`)
 */
expect object SynopRuntime {
    fun version(): String
    fun abiVersion(): UInt
    fun coreOpCount(): UInt
    fun targetBackends(): List<String>

    fun validateFiniteF32(v: Float): SynopResult<FiniteF32>
    fun validateFiniteF64(v: Double): SynopResult<FiniteF64>
    fun validatePositiveF32(v: Float): SynopResult<PositiveF32>
    fun validateNonNegativeF32(v: Float): SynopResult<NonNegativeF32>
    fun validateUnitIntervalF32(v: Float): SynopResult<UnitIntervalF32>
    fun validateLogProbF32(v: Float): SynopResult<LogProbF32>
    fun deviceAddr(raw: ULong): SynopResult<DeviceAddr>

    fun numericStatusSnapshot(): SynopResult<NumericStatusInfo>
    fun numericStatusClear(): SynopResult<Unit>

    fun grpoLoss(
        policyLogProbs: FloatArray,
        oldLogProbs: FloatArray,
        refLogProbs: FloatArray?,
        advantages: FloatArray,
        clipLow: Double = 0.2,
        clipHigh: Double = 0.2,
        klBeta: Double = 0.04,
    ): SynopResult<GrpoLossResult>

    fun opdDivergenceLoss(
        studentLogProbs: FloatArray,
        teacherLogProbs: FloatArray,
        mode: OpdMode = OpdMode.REVERSE_KL,
    ): SynopResult<Double>
}

/**
 * RAII multiplatform handle owning a native Rust `SynopTensorHandle`.
 */
expect class SynopTensor : AutoCloseable {
    fun rank(): Int
    fun numel(): Long
    fun shape(): LongArray
    fun toFloatArray(): FloatArray

    fun addFinite(other: SynopTensor): SynopResult<SynopTensor>
    fun matmul(other: SynopTensor, transposeB: Boolean = false): SynopResult<SynopTensor>
    fun applyAdditiveMask(mask: SynopTensor): SynopResult<SynopTensor>
    fun softmaxMaskSafe(): SynopResult<SynopTensor>
    fun logSoftmaxMaskSafe(): SynopResult<SynopTensor>

    override fun close()

    companion object {
        fun fromF32Finite(data: FloatArray, dims: LongArray): SynopResult<SynopTensor>
        fun fromF32MaskSafe(data: FloatArray, dims: LongArray): SynopResult<SynopTensor>
        fun causalMaskF32(seqLen: Long): SynopResult<SynopTensor>
        fun zerosF32(dims: LongArray): SynopResult<SynopTensor>
        fun onesF32(dims: LongArray): SynopResult<SynopTensor>
    }
}

/**
 * Shared commonMain phantom typestate wrapper mirroring Rust `TypedTensor<S>`.
 *
 * Enforces numeric-state transitions at compile time across JVM, Android, and iOS:
 * - `FiniteState + FiniteState -> FiniteState` via [addFinite]
 * - `FiniteState @ FiniteState -> FiniteState` via [matmul]
 * - `FiniteState + MaskSafeState -> MaskSafeState` via [applyAdditiveMask]
 * - `MaskSafeState -> FiniteState` via [softmaxMaskSafe] (`exp(-Inf) == 0.0`)
 * - `MaskSafeState -> MaskSafeState` via [logSoftmaxMaskSafe]
 */
class TypedTensor<S : NumericState> internal constructor(
    val raw: SynopTensor,
) : AutoCloseable {
    fun rank(): Int = raw.rank()

    fun numel(): Long = raw.numel()

    fun shape(): LongArray = raw.shape()

    fun toFloatArray(): FloatArray = raw.toFloatArray()

    override fun close() = raw.close()

    companion object {
        fun fromF32Finite(data: FloatArray, dims: LongArray): SynopResult<TypedTensor<FiniteState>> =
            SynopTensor.fromF32Finite(data, dims).map(::TypedTensor)

        fun fromF32MaskSafe(data: FloatArray, dims: LongArray): SynopResult<TypedTensor<MaskSafeState>> =
            SynopTensor.fromF32MaskSafe(data, dims).map(::TypedTensor)

        fun causalMaskF32(seqLen: Long): SynopResult<TypedTensor<MaskSafeState>> =
            SynopTensor.causalMaskF32(seqLen).map(::TypedTensor)

        fun zerosF32(dims: LongArray): SynopResult<TypedTensor<FiniteState>> =
            SynopTensor.zerosF32(dims).map(::TypedTensor)

        fun onesF32(dims: LongArray): SynopResult<TypedTensor<FiniteState>> =
            SynopTensor.onesF32(dims).map(::TypedTensor)

        fun fromUnverified(raw: SynopTensor): TypedTensor<UnverifiedState> =
            TypedTensor(raw)
    }
}

/** Compile-time verified `FiniteState + FiniteState -> FiniteState`. */
fun TypedTensor<FiniteState>.addFinite(
    other: TypedTensor<FiniteState>,
): SynopResult<TypedTensor<FiniteState>> =
    raw.addFinite(other.raw).map(::TypedTensor)

/** Compile-time verified `FiniteState @ FiniteState -> FiniteState`. */
fun TypedTensor<FiniteState>.matmul(
    other: TypedTensor<FiniteState>,
    transposeB: Boolean = false,
): SynopResult<TypedTensor<FiniteState>> =
    raw.matmul(other.raw, transposeB).map(::TypedTensor)

/** Compile-time verified `FiniteState + MaskSafeState -> MaskSafeState`. */
fun TypedTensor<FiniteState>.applyAdditiveMask(
    mask: TypedTensor<MaskSafeState>,
): SynopResult<TypedTensor<MaskSafeState>> =
    raw.applyAdditiveMask(mask.raw).map(::TypedTensor)

/** Purifying `MaskSafeState -> FiniteState` softmax (`exp(-Inf) == 0.0`). */
fun TypedTensor<MaskSafeState>.softmaxMaskSafe(): SynopResult<TypedTensor<FiniteState>> =
    raw.softmaxMaskSafe().map(::TypedTensor)

/** Mask-preserving `MaskSafeState -> MaskSafeState` log-softmax. */
fun TypedTensor<MaskSafeState>.logSoftmaxMaskSafe(): SynopResult<TypedTensor<MaskSafeState>> =
    raw.logSoftmaxMaskSafe().map(::TypedTensor)
