using System;
using SynOP.Safety;

namespace SynOP.Core
{
    public interface ITensorNumericState { }
    public readonly struct FiniteState : ITensorNumericState { }
    public readonly struct MaskSafeState : ITensorNumericState { }
    public readonly struct UnverifiedState : ITensorNumericState { }

    /// <summary>
    /// Zero-overhead compile-time phantom typestate wrapper mirroring Rust Step 3 `TypedTensor&lt;S&gt;`
    /// and C++20 `synop::TypedTensor&lt;State&gt;`.
    /// </summary>
    public struct TypedTensor<TState> : IDisposable where TState : struct, ITensorNumericState
    {
        private Tensor? _inner;

        internal TypedTensor(Tensor inner)
        {
            _inner = inner;
        }

        public bool IsValid => _inner != null && _inner.IsValid;

        public Tensor AsTensor => _inner ?? throw new ObjectDisposedException(nameof(TypedTensor<TState>));

        public Tensor IntoUntyped()
        {
            Tensor t = AsTensor;
            _inner = null;
            return t;
        }

        public void Dispose()
        {
            if (_inner != null)
            {
                _inner.Dispose();
                _inner = null;
            }
        }
    }

    /// <summary>Compile-time state-checked constructors and transitions for `TypedTensor&lt;TState&gt;`.</summary>
    public static class TypedTensorOps
    {
        public static SynopResult<TypedTensor<FiniteState>> FromF32Finite(ReadOnlySpan<float> data, ReadOnlySpan<long> dims)
        {
            SynopResult<Tensor> r = Tensor.FromF32Finite(data, dims);
            return r.IsOk
                ? SynopResult<TypedTensor<FiniteState>>.Ok(new TypedTensor<FiniteState>(r.Value))
                : SynopResult<TypedTensor<FiniteState>>.Err(r.Error);
        }

        public static SynopResult<TypedTensor<MaskSafeState>> FromF32MaskSafe(ReadOnlySpan<float> data, ReadOnlySpan<long> dims)
        {
            SynopResult<Tensor> r = Tensor.FromF32MaskSafe(data, dims);
            return r.IsOk
                ? SynopResult<TypedTensor<MaskSafeState>>.Ok(new TypedTensor<MaskSafeState>(r.Value))
                : SynopResult<TypedTensor<MaskSafeState>>.Err(r.Error);
        }

        public static SynopResult<TypedTensor<MaskSafeState>> CausalMaskF32(nuint seqLen)
        {
            SynopResult<Tensor> r = Tensor.CausalMaskF32(seqLen);
            return r.IsOk
                ? SynopResult<TypedTensor<MaskSafeState>>.Ok(new TypedTensor<MaskSafeState>(r.Value))
                : SynopResult<TypedTensor<MaskSafeState>>.Err(r.Error);
        }

        public static TypedTensor<UnverifiedState> FromUnverified(Tensor tensor)
        {
            return new TypedTensor<UnverifiedState>(tensor);
        }

        public static SynopResult<TypedTensor<FiniteState>> VerifyFinite(ref TypedTensor<UnverifiedState> unverified)
        {
            SynopUnitResult check = unverified.AsTensor.AssertFinite();
            if (check.IsErr) return SynopResult<TypedTensor<FiniteState>>.Err(check.Error);
            return SynopResult<TypedTensor<FiniteState>>.Ok(new TypedTensor<FiniteState>(unverified.IntoUntyped()));
        }

        public static SynopResult<TypedTensor<MaskSafeState>> VerifyMaskSafe(ref TypedTensor<UnverifiedState> unverified)
        {
            SynopUnitResult check = unverified.AsTensor.AssertMaskSafe();
            if (check.IsErr) return SynopResult<TypedTensor<MaskSafeState>>.Err(check.Error);
            return SynopResult<TypedTensor<MaskSafeState>>.Ok(new TypedTensor<MaskSafeState>(unverified.IntoUntyped()));
        }

        /// <summary>`Finite + Finite -> Finite`.</summary>
        public static SynopResult<TypedTensor<FiniteState>> AddFinite(
            this TypedTensor<FiniteState> lhs,
            TypedTensor<FiniteState> rhs)
        {
            SynopResult<Tensor> r = lhs.AsTensor.AddFinite(rhs.AsTensor);
            return r.IsOk
                ? SynopResult<TypedTensor<FiniteState>>.Ok(new TypedTensor<FiniteState>(r.Value))
                : SynopResult<TypedTensor<FiniteState>>.Err(r.Error);
        }

        /// <summary>`Finite + MaskSafe -> MaskSafe`.</summary>
        public static SynopResult<TypedTensor<MaskSafeState>> ApplyAdditiveMask(
            this TypedTensor<FiniteState> scores,
            TypedTensor<MaskSafeState> mask)
        {
            SynopResult<Tensor> r = scores.AsTensor.ApplyAdditiveMask(mask.AsTensor);
            return r.IsOk
                ? SynopResult<TypedTensor<MaskSafeState>>.Ok(new TypedTensor<MaskSafeState>(r.Value))
                : SynopResult<TypedTensor<MaskSafeState>>.Err(r.Error);
        }

        /// <summary>Purifying `MaskSafe -> Finite` softmax (`exp(-Inf) == 0.0`).</summary>
        public static SynopResult<TypedTensor<FiniteState>> SoftmaxMaskSafe(this TypedTensor<MaskSafeState> logits)
        {
            SynopResult<Tensor> r = logits.AsTensor.SoftmaxMaskSafe();
            return r.IsOk
                ? SynopResult<TypedTensor<FiniteState>>.Ok(new TypedTensor<FiniteState>(r.Value))
                : SynopResult<TypedTensor<FiniteState>>.Err(r.Error);
        }

        /// <summary>Mask-preserving `MaskSafe -> MaskSafe` log-softmax.</summary>
        public static SynopResult<TypedTensor<MaskSafeState>> LogSoftmaxMaskSafe(this TypedTensor<MaskSafeState> logits)
        {
            SynopResult<Tensor> r = logits.AsTensor.LogSoftmaxMaskSafe();
            return r.IsOk
                ? SynopResult<TypedTensor<MaskSafeState>>.Ok(new TypedTensor<MaskSafeState>(r.Value))
                : SynopResult<TypedTensor<MaskSafeState>>.Err(r.Error);
        }
    }
}
