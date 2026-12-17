using System;
using System.Text;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP
{
    public enum OpdMode : uint
    {
        ReverseKl = 0u,
        ForwardKl = 1u,
        JensenShannon = 2u,
    }

    public readonly struct GrpoLossResult
    {
        public readonly double TotalLoss;
        public readonly double PolicyLoss;
        public readonly double KlLoss;
        public readonly double ClipFraction;
        public readonly double ApproxKl;

        internal GrpoLossResult(SynopGrpoLossResultNative raw)
        {
            TotalLoss = raw.TotalLoss;
            PolicyLoss = raw.PolicyLoss;
            KlLoss = raw.KlLoss;
            ClipFraction = raw.ClipFraction;
            ApproxKl = raw.ApproxKl;
        }
    }

    /// <summary>Top-level metadata, SSOT ABI introspection, and Stage 0 RL smoke entrypoints.</summary>
    public static class SynopRuntime
    {
        public static unsafe string Version()
        {
            byte* ptr = NativeMethodsCore.synop_version_utf8();
            if (ptr == null) return string.Empty;
            int len = 0;
            while (ptr[len] != 0) len++;
            return Encoding.UTF8.GetString(ptr, len);
        }

        public static uint AbiVersion() => NativeMethodsCore.synop_abi_version();

        public static uint CoreOpCount() => NativeMethodsCore.synop_core_op_count();

        public static unsafe SynopResult<string[]> TargetBackends()
        {
            int count = checked((int)NativeMethodsCore.synop_target_backends_count());
            string[] backends = new string[count];
            byte* buf = stackalloc byte[64];
            for (int i = 0; i < count; i++)
            {
                nuint outLen = 0;
                uint st = NativeMethodsCore.synop_target_backend_at((nuint)i, buf, 64, &outLen);
                if (st != 0u) return SynopResult<string[]>.FromLastError(st);
                backends[i] = Encoding.UTF8.GetString(buf, checked((int)outLen));
            }
            return SynopResult<string[]>.Ok(backends);
        }

        public static unsafe SynopResult<GrpoLossResult> GrpoLoss(
            ReadOnlySpan<float> policyLogProbs,
            ReadOnlySpan<float> oldLogProbs,
            ReadOnlySpan<float> advantages,
            ReadOnlySpan<float> refLogProbs = default,
            double clipLow = 0.2,
            double clipHigh = 0.2,
            double klBeta = 0.04)
        {
            if (policyLogProbs.Length != oldLogProbs.Length || policyLogProbs.Length != advantages.Length)
            {
                return SynopResult<GrpoLossResult>.Err(SynopStatus.ErrInvalidArg, "grpo_loss span length mismatch");
            }
            if (!refLogProbs.IsEmpty && refLogProbs.Length != policyLogProbs.Length)
            {
                return SynopResult<GrpoLossResult>.Err(SynopStatus.ErrInvalidArg, "refLogProbs length mismatch");
            }

            SynopGrpoLossResultNative raw = default;
            fixed (float* pPol = policyLogProbs)
            fixed (float* pOld = oldLogProbs)
            fixed (float* pAdv = advantages)
            fixed (float* pRef = refLogProbs)
            {
                uint st = NativeMethodsCore.synop_rl_grpo_loss(
                    pPol,
                    pOld,
                    refLogProbs.IsEmpty ? null : pRef,
                    pAdv,
                    (nuint)policyLogProbs.Length,
                    clipLow,
                    clipHigh,
                    klBeta,
                    &raw);
                return st == 0u
                    ? SynopResult<GrpoLossResult>.Ok(new GrpoLossResult(raw))
                    : SynopResult<GrpoLossResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> OpdDivergenceLoss(
            ReadOnlySpan<float> studentLogProbs,
            ReadOnlySpan<float> teacherLogProbs,
            OpdMode mode = OpdMode.ReverseKl)
        {
            if (studentLogProbs.Length != teacherLogProbs.Length)
            {
                return SynopResult<double>.Err(SynopStatus.ErrInvalidArg, "opd_divergence_loss span length mismatch");
            }

            double loss = 0.0;
            fixed (float* pStu = studentLogProbs)
            fixed (float* pTch = teacherLogProbs)
            {
                uint st = NativeMethodsCore.synop_rl_opd_divergence_loss(
                    pStu,
                    pTch,
                    (nuint)studentLogProbs.Length,
                    (uint)mode,
                    &loss);
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }
    }
}
