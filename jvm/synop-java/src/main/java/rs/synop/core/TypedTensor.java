package rs.synop.core;

import java.util.Objects;
import rs.synop.safety.SynopResult;

/**
 * Compile-time phantom typestate wrapper mirroring Rust Step 3 {@code TypedTensor<S>},
 * C++20 {@code synop::TypedTensor<State>}, and C# {@code TypedTensor<TState>}.
 *
 * <p>Valid numeric-state transitions are enforced statically by Java's type checker:
 * <ul>
 *   <li>{@code FiniteState + FiniteState -> FiniteState} via {@link #addFinite}</li>
 *   <li>{@code FiniteState + MaskSafeState -> MaskSafeState} via {@link #applyAdditiveMask}</li>
 *   <li>{@code MaskSafeState -> FiniteState} via {@link #softmaxMaskSafe}</li>
 *   <li>{@code MaskSafeState -> MaskSafeState} via {@link #logSoftmaxMaskSafe}</li>
 * </ul>
 */
public final class TypedTensor<S extends TypedTensor.NumericState> implements AutoCloseable {

    /** Phantom marker hierarchy for compile-time tensor numeric safety invariants. */
    public sealed interface NumericState permits FiniteState, MaskSafeState, UnverifiedState {}

    /** Every element is strictly finite ({@code !NaN && !±Inf}). */
    public static final class FiniteState implements NumericState {
        private FiniteState() {}
    }

    /** No {@code NaN} or {@code +Inf}; {@code -Inf} is permitted for additive attention masks. */
    public static final class MaskSafeState implements NumericState {
        private MaskSafeState() {}
    }

    /** Raw unverified ingress tensor requiring explicit verification before typed transitions. */
    public static final class UnverifiedState implements NumericState {
        private UnverifiedState() {}
    }

    private Tensor inner;

    private TypedTensor(Tensor inner) {
        this.inner = Objects.requireNonNull(inner, "inner");
    }

    /** Returns {@code true} while this typed wrapper owns a live native tensor handle. */
    public boolean isValid() {
        return inner != null && inner.isValid();
    }

    /** Borrows the underlying untyped {@link Tensor} without transferring ownership. */
    public Tensor asTensor() {
        if (inner == null) {
            throw new IllegalStateException("TypedTensor has already been closed or moved");
        }
        return inner;
    }

    /** Releases ownership of the underlying {@link Tensor} so callers can manage it directly. */
    public Tensor intoUntyped() {
        Tensor t = asTensor();
        inner = null;
        return t;
    }

    @Override
    public void close() {
        if (inner != null) {
            inner.close();
            inner = null;
        }
    }

    // =========================================================================
    // Compile-Time State-Checked Constructors & Verification Transitions
    // =========================================================================

    public static SynopResult<TypedTensor<FiniteState>> fromF32Finite(float[] data, long[] dims) {
        return Tensor.fromF32Finite(data, dims).map(TypedTensor::new);
    }

    public static SynopResult<TypedTensor<MaskSafeState>> fromF32MaskSafe(float[] data, long[] dims) {
        return Tensor.fromF32MaskSafe(data, dims).map(TypedTensor::new);
    }

    public static SynopResult<TypedTensor<MaskSafeState>> causalMaskF32(long seqLen) {
        return Tensor.causalMaskF32(seqLen).map(TypedTensor::new);
    }

    public static TypedTensor<UnverifiedState> fromUnverified(Tensor tensor) {
        return new TypedTensor<>(tensor);
    }

    /**
     * Verifies {@code unverified} as strictly {@link FiniteState}, transferring ownership on success.
     */
    public static SynopResult<TypedTensor<FiniteState>> verifyFinite(
            TypedTensor<UnverifiedState> unverified) {
        Objects.requireNonNull(unverified, "unverified");
        SynopResult<Void> check = unverified.asTensor().assertFinite();
        if (check.isErr()) {
            return SynopResult.err(check.error());
        }
        return SynopResult.ok(new TypedTensor<>(unverified.intoUntyped()));
    }

    /**
     * Verifies {@code unverified} as {@link MaskSafeState}, transferring ownership on success.
     */
    public static SynopResult<TypedTensor<MaskSafeState>> verifyMaskSafe(
            TypedTensor<UnverifiedState> unverified) {
        Objects.requireNonNull(unverified, "unverified");
        SynopResult<Void> check = unverified.asTensor().assertMaskSafe();
        if (check.isErr()) {
            return SynopResult.err(check.error());
        }
        return SynopResult.ok(new TypedTensor<>(unverified.intoUntyped()));
    }

    // =========================================================================
    // Compile-Time State-Checked Operations
    // =========================================================================

    /** {@code FiniteState + FiniteState -> FiniteState}. */
    public static SynopResult<TypedTensor<FiniteState>> addFinite(
            TypedTensor<FiniteState> lhs,
            TypedTensor<FiniteState> rhs) {
        Objects.requireNonNull(lhs, "lhs");
        Objects.requireNonNull(rhs, "rhs");
        return lhs.asTensor().addFinite(rhs.asTensor()).map(TypedTensor::new);
    }

    /** {@code FiniteState + MaskSafeState -> MaskSafeState}. */
    public static SynopResult<TypedTensor<MaskSafeState>> applyAdditiveMask(
            TypedTensor<FiniteState> scores,
            TypedTensor<MaskSafeState> mask) {
        Objects.requireNonNull(scores, "scores");
        Objects.requireNonNull(mask, "mask");
        return scores.asTensor().applyAdditiveMask(mask.asTensor()).map(TypedTensor::new);
    }

    /** Purifying {@code MaskSafeState -> FiniteState} softmax ({@code exp(-Inf) == 0.0}). */
    public static SynopResult<TypedTensor<FiniteState>> softmaxMaskSafe(
            TypedTensor<MaskSafeState> logits) {
        Objects.requireNonNull(logits, "logits");
        return logits.asTensor().softmaxMaskSafe().map(TypedTensor::new);
    }

    /** Mask-preserving {@code MaskSafeState -> MaskSafeState} log-softmax. */
    public static SynopResult<TypedTensor<MaskSafeState>> logSoftmaxMaskSafe(
            TypedTensor<MaskSafeState> logits) {
        Objects.requireNonNull(logits, "logits");
        return logits.asTensor().logSoftmaxMaskSafe().map(TypedTensor::new);
    }
}
