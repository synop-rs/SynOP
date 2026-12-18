package rs.synop.kmp

import kotlin.jvm.JvmInline

/**
 * Fixed-width C99 ABI status codes mirroring `SynopStatus` in `synop_c.h`.
 */
enum class SynopStatus(val code: Int) {
    OK(0),
    ERR_NULL_POINTER(1),
    ERR_INVALID_ARG(2),
    ERR_NON_FINITE(3),
    ERR_OUT_OF_DOMAIN(4),
    ERR_COMPUTE(5),
    ERR_RL(6),
    ERR_PANIC(255);

    val isOk: Boolean
        get() = this == OK

    companion object {
        fun fromCode(code: Int): SynopStatus = when (code) {
            0 -> OK
            1 -> ERR_NULL_POINTER
            2 -> ERR_INVALID_ARG
            3 -> ERR_NON_FINITE
            4 -> ERR_OUT_OF_DOMAIN
            5 -> ERR_COMPUTE
            6 -> ERR_RL
            255 -> ERR_PANIC
            else -> throw IllegalArgumentException("Unknown SynopStatus code: $code")
        }
    }
}

/**
 * Structured error captured across the Rust PanicFirewall C99 boundary.
 */
data class SynopError(
    val status: SynopStatus,
    val message: String,
)

/**
 * Unchecked exception raised by [SynopResult.unwrap] when called on [SynopResult.Err].
 */
class SynopException(val error: SynopError) : RuntimeException(
    if (error.message.isEmpty()) error.status.name else "${error.status.name}: ${error.message}"
) {
    val status: SynopStatus
        get() = error.status
}

/**
 * Exhaustive result sum type mirroring Rust `Result<T, SynopError>`.
 */
sealed interface SynopResult<out T> {
    data class Ok<out T>(val value: T) : SynopResult<T> {
        override val isOk: Boolean get() = true
        override val isErr: Boolean get() = false
        override fun unwrap(): T = value
        override fun errorOrNull(): SynopError? = null
    }

    data class Err(val error: SynopError) : SynopResult<Nothing> {
        override val isOk: Boolean get() = false
        override val isErr: Boolean get() = true
        override fun unwrap(): Nothing = throw SynopException(error)
        override fun errorOrNull(): SynopError = error
    }

    val isOk: Boolean
    val isErr: Boolean

    fun unwrap(): T

    fun errorOrNull(): SynopError?

    fun <U> map(transform: (T) -> U): SynopResult<U> = when (this) {
        is Ok -> Ok(transform(value))
        is Err -> this
    }

    fun <U> flatMap(transform: (T) -> SynopResult<U>): SynopResult<U> = when (this) {
        is Ok -> transform(value)
        is Err -> this
    }

    companion object {
        fun <T> ok(value: T): SynopResult<T> = Ok(value)

        fun err(error: SynopError): SynopResult<Nothing> = Err(error)

        fun err(status: SynopStatus, message: String): SynopResult<Nothing> =
            Err(SynopError(status, message))
    }
}

// =============================================================================
// Zero-Boxing @JvmInline Value Classes for Rust-Validated Domain Scalars
// =============================================================================

/** Proven-finite IEEE-754 `f32` (`!NaN && !±Inf`), validated via Rust FFI. */
@JvmInline
value class FiniteF32 internal constructor(val value: Float) {
    companion object {
        fun tryNew(v: Float): SynopResult<FiniteF32> = SynopRuntime.validateFiniteF32(v)
    }
}

/** Proven-finite IEEE-754 `f64` (`!NaN && !±Inf`), validated via Rust FFI. */
@JvmInline
value class FiniteF64 internal constructor(val value: Double) {
    companion object {
        fun tryNew(v: Double): SynopResult<FiniteF64> = SynopRuntime.validateFiniteF64(v)
    }
}

/** Strictly positive finite `f32` (`v > 0.0f && v.isFinite()`), validated via Rust FFI. */
@JvmInline
value class PositiveF32 internal constructor(val value: Float) {
    companion object {
        fun tryNew(v: Float): SynopResult<PositiveF32> = SynopRuntime.validatePositiveF32(v)
    }
}

/** Non-negative finite `f32` (`v >= 0.0f && v.isFinite()`), validated via Rust FFI. */
@JvmInline
value class NonNegativeF32 internal constructor(val value: Float) {
    companion object {
        fun tryNew(v: Float): SynopResult<NonNegativeF32> = SynopRuntime.validateNonNegativeF32(v)
    }
}

/** Unit-interval finite `f32` (`0.0f <= v <= 1.0f`), validated via Rust FFI. */
@JvmInline
value class UnitIntervalF32 internal constructor(val value: Float) {
    companion object {
        fun tryNew(v: Float): SynopResult<UnitIntervalF32> = SynopRuntime.validateUnitIntervalF32(v)
    }
}

/** Log-probability finite `f32` (`v <= 0.0f && v.isFinite()`), validated via Rust FFI. */
@JvmInline
value class LogProbF32 internal constructor(val value: Float) {
    companion object {
        fun tryNew(v: Float): SynopResult<LogProbF32> = SynopRuntime.validateLogProbF32(v)
    }
}

/** Non-zero hardware device address validated by Rust `synop_is_valid_device_addr`. */
@JvmInline
value class DeviceAddr internal constructor(val raw: ULong) {
    val address: ULong
        get() = raw

    companion object {
        fun tryNew(raw: ULong): SynopResult<DeviceAddr> = SynopRuntime.deviceAddr(raw)
    }
}

// =============================================================================
// POD Diagnostic & Layer 6 RL Result Models
// =============================================================================

/** Snapshot of the 4-byte `DeviceNumericStatus` latch (`SynopNumericStatusInfo`). */
data class NumericStatusInfo(
    val rawBits: UInt,
    val firstOpTag: UInt,
    val isClean: Boolean,
    val hasNan: Boolean,
    val hasPosInf: Boolean,
    val hasNegInf: Boolean,
)

/** Output metrics of `synop_rl_grpo_loss` (`SynopGrpoLossResult`). */
data class GrpoLossResult(
    val totalLoss: Double,
    val policyLoss: Double,
    val klLoss: Double,
    val clipFraction: Double,
    val approxKl: Double,
)

/** Divergence modes accepted by `synop_rl_opd_divergence_loss`. */
enum class OpdMode(val code: UInt) {
    REVERSE_KL(0u),
    FORWARD_KL(1u),
    JENSEN_SHANNON(2u),
}

// =============================================================================
// Phantom Typestate Markers for Compile-Time Tensor Numeric Safety
// =============================================================================

/** Phantom marker hierarchy for compile-time tensor numeric safety invariants. */
sealed interface NumericState

/** Every element is strictly finite (`!NaN && !±Inf`). */
data object FiniteState : NumericState

/** No `NaN` or `+Inf`; `-Inf` is permitted for additive attention masks. */
data object MaskSafeState : NumericState

/** Raw unverified ingress tensor requiring explicit verification before typed transitions. */
data object UnverifiedState : NumericState
