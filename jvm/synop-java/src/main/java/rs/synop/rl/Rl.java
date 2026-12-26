package rs.synop.rl;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.List;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeRl;
import rs.synop.rl.RlEnums.DepthDistillationDivergence;
import rs.synop.rl.RlEnums.DepthDistillationMode;
import rs.synop.rl.RlEnums.DpoLossKind;
import rs.synop.rl.RlEnums.KlEstimator;
import rs.synop.rl.RlEnums.OpdDivergenceKind;
import rs.synop.rl.RlEnums.ProperScoringRule;
import rs.synop.rl.RlStructs.AlignmentSpan;
import rs.synop.rl.RlStructs.CalibratedDecisionLossOutput;
import rs.synop.rl.RlStructs.CalibratedLossResult;
import rs.synop.rl.RlStructs.DepthDistillationOutput;
import rs.synop.rl.RlStructs.DepthDistillationResult;
import rs.synop.rl.RlStructs.DiffusionDpoResult;
import rs.synop.rl.RlStructs.DiffusionDpoSummary;
import rs.synop.rl.RlStructs.FqlConfig;
import rs.synop.rl.RlStructs.FqlResult;
import rs.synop.rl.RlStructs.FqlStepOutput;
import rs.synop.rl.RlStructs.GaeResult;
import rs.synop.rl.RlStructs.GrpoGuardConfig;
import rs.synop.rl.RlStructs.GrpoGuardOutput;
import rs.synop.rl.RlStructs.GrpoGuardResult;
import rs.synop.rl.RlStructs.LossAndGrads;
import rs.synop.rl.RlStructs.LossAndTdErrors;
import rs.synop.rl.RlStructs.MeanFlowResult;
import rs.synop.rl.RlStructs.MeanFlowStepOutput;
import rs.synop.rl.RlStructs.OpdLossResult;
import rs.synop.rl.RlStructs.OpdLossSummary;
import rs.synop.rl.RlStructs.PolicyLossResult;
import rs.synop.rl.RlStructs.PolicyLossSummary;
import rs.synop.rl.RlStructs.PreferenceLossResult;
import rs.synop.rl.RlStructs.PreferenceLossSummary;
import rs.synop.rl.RlStructs.ReinFlowConfig;
import rs.synop.rl.RlStructs.ReinFlowResult;
import rs.synop.rl.RlStructs.ReinFlowStepOutput;
import rs.synop.rl.RlStructs.RlCatalog;
import rs.synop.rl.RlStructs.RolloutPrompt;
import rs.synop.rl.RlStructs.SacAlphaSummary;
import rs.synop.rl.RlStructs.ShortcutScfmResult;
import rs.synop.rl.RlStructs.ShortcutScfmStepOutput;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Pure Layer 6 Universal RL advantage estimators, loss kernels, math transforms, and runtime catalog
 * (39/39 stateless symbols from {@code synop_c_rl.h}).
 */
public final class Rl {
    private Rl() {}

    // =========================================================================
    // 1. Advantages & Returns (5 functions)
    // =========================================================================

    public static SynopResult<float[]> grpoAdvantages(
            long[] groupIds, float[] rewards, boolean scaleByStd, double eps) {
        try (Arena arena = Arena.ofConfined()) {
            long len = rewards == null ? 0L : rewards.length;
            MemorySegment gSeg = allocLongs(arena, groupIds);
            MemorySegment rSeg = allocFloats(arena, rewards);
            MemorySegment out = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_GRPO_ADVANTAGES.invokeExact(
                    gSeg, rSeg, len, scaleByStd, eps, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(len == 0L ? new float[0] : out.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> rlooAdvantages(long[] groupIds, float[] rewards) {
        try (Arena arena = Arena.ofConfined()) {
            long len = rewards == null ? 0L : rewards.length;
            MemorySegment gSeg = allocLongs(arena, groupIds);
            MemorySegment rSeg = allocFloats(arena, rewards);
            MemorySegment out = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_RLOO_ADVANTAGES.invokeExact(gSeg, rSeg, len, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(len == 0L ? new float[0] : out.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<GaeResult> gaeAdvantages(
            float[] rewards,
            float[] values,
            byte[] dones,
            float lastValue,
            double gamma,
            double gaeLambda,
            boolean normalize) {
        try (Arena arena = Arena.ofConfined()) {
            long len = rewards == null ? 0L : rewards.length;
            MemorySegment rSeg = allocFloats(arena, rewards);
            MemorySegment vSeg = allocFloats(arena, values);
            MemorySegment dSeg = allocBytes(arena, dones);
            MemorySegment outAdv = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            MemorySegment outRet = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_GAE_ADVANTAGES.invokeExact(
                    rSeg, vSeg, dSeg, len, lastValue, gamma, gaeLambda, normalize, outAdv, outRet);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GaeResult(
                    len == 0L ? new float[0] : outAdv.toArray(ValueLayout.JAVA_FLOAT),
                    len == 0L ? new float[0] : outRet.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> monteCarloReturns(
            float[] rewards, byte[] dones, double gamma) {
        try (Arena arena = Arena.ofConfined()) {
            long len = rewards == null ? 0L : rewards.length;
            MemorySegment rSeg = allocFloats(arena, rewards);
            MemorySegment dSeg = allocBytes(arena, dones);
            MemorySegment out = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_MONTE_CARLO_RETURNS.invokeExact(
                    rSeg, dSeg, len, gamma, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(len == 0L ? new float[0] : out.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> nStepTdTargets(
            float[] rewards,
            byte[] dones,
            float[] bootstrapValues,
            double gamma,
            long nStep) {
        try (Arena arena = Arena.ofConfined()) {
            long len = rewards == null ? 0L : rewards.length;
            MemorySegment rSeg = allocFloats(arena, rewards);
            MemorySegment dSeg = allocBytes(arena, dones);
            MemorySegment bSeg = allocFloats(arena, bootstrapValues);
            MemorySegment out = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_N_STEP_TD_TARGETS.invokeExact(
                    rSeg, dSeg, bSeg, len, gamma, nStep, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(len == 0L ? new float[0] : out.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 2. Policy / Preference / LLM / SFT / Reward Modeling (8 functions)
    // =========================================================================

    public static SynopResult<Double> klDivergence(
            double logPi, double logRef, KlEstimator klKind) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_KL_DIVERGENCE.invokeExact(
                    logPi, logRef, klKind.code(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<PolicyLossResult> ppoClipLoss(
            float[] newLogProbs,
            float[] oldLogProbs,
            float[] advantages,
            double clipLow,
            double clipHigh,
            double entropyCoef,
            float[] refLogProbs,
            double klCoef,
            KlEstimator klKind) {
        try (Arena arena = Arena.ofConfined()) {
            long len = newLogProbs == null ? 0L : newLogProbs.length;
            MemorySegment newSeg = allocFloats(arena, newLogProbs);
            MemorySegment oldSeg = allocFloats(arena, oldLogProbs);
            MemorySegment advSeg = allocFloats(arena, advantages);
            MemorySegment refSeg = allocFloats(arena, refLogProbs);
            MemorySegment outSum = arena.allocate(NativeRl.POLICY_LOSS_SUMMARY_LAYOUT);
            MemorySegment outGrads = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_PPO_CLIP_LOSS.invokeExact(
                    newSeg,
                    oldSeg,
                    advSeg,
                    len,
                    clipLow,
                    clipHigh,
                    entropyCoef,
                    refSeg,
                    klCoef,
                    klKind.code(),
                    outSum,
                    outGrads);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PolicyLossResult(
                    PolicyLossSummary.fromNative(outSum),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<PolicyLossResult> grpoLossEx(
            float[] newLogProbs,
            float[] oldLogProbs,
            float[] refLogProbs,
            float[] advantages,
            double clipLow,
            double clipHigh,
            double klBeta,
            KlEstimator klKind) {
        try (Arena arena = Arena.ofConfined()) {
            long len = newLogProbs == null ? 0L : newLogProbs.length;
            MemorySegment newSeg = allocFloats(arena, newLogProbs);
            MemorySegment oldSeg = allocFloats(arena, oldLogProbs);
            MemorySegment refSeg = allocFloats(arena, refLogProbs);
            MemorySegment advSeg = allocFloats(arena, advantages);
            MemorySegment outSum = arena.allocate(NativeRl.POLICY_LOSS_SUMMARY_LAYOUT);
            MemorySegment outGrads = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_GRPO_LOSS_EX.invokeExact(
                    newSeg,
                    oldSeg,
                    refSeg,
                    advSeg,
                    len,
                    clipLow,
                    clipHigh,
                    klBeta,
                    klKind.code(),
                    outSum,
                    outGrads);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PolicyLossResult(
                    PolicyLossSummary.fromNative(outSum),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LossAndGrads> sftMaskedCeLoss(
            float[] tokenLogProbs, byte[] lossMask) {
        try (Arena arena = Arena.ofConfined()) {
            long len = tokenLogProbs == null ? 0L : tokenLogProbs.length;
            MemorySegment lpSeg = allocFloats(arena, tokenLogProbs);
            MemorySegment maskSeg = allocBytes(arena, lossMask);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            MemorySegment outGrads = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_SFT_MASKED_CE_LOSS.invokeExact(
                    lpSeg, maskSeg, len, outLoss, outGrads);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossAndGrads(
                    outLoss.get(ValueLayout.JAVA_DOUBLE, 0L),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<PreferenceLossResult> dpoLoss(
            float[] policyChosenLogp,
            float[] policyRejectedLogp,
            float[] refChosenLogp,
            float[] refRejectedLogp,
            double beta,
            DpoLossKind dpoKind,
            double labelSmoothing,
            double simpoGamma) {
        try (Arena arena = Arena.ofConfined()) {
            long len = policyChosenLogp == null ? 0L : policyChosenLogp.length;
            MemorySegment pcSeg = allocFloats(arena, policyChosenLogp);
            MemorySegment prSeg = allocFloats(arena, policyRejectedLogp);
            MemorySegment rcSeg = allocFloats(arena, refChosenLogp);
            MemorySegment rrSeg = allocFloats(arena, refRejectedLogp);
            MemorySegment outSum = arena.allocate(NativeRl.PREFERENCE_LOSS_SUMMARY_LAYOUT);
            MemorySegment outCg = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            MemorySegment outRg = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_DPO_LOSS.invokeExact(
                    pcSeg,
                    prSeg,
                    rcSeg,
                    rrSeg,
                    len,
                    beta,
                    dpoKind.code(),
                    labelSmoothing,
                    simpoGamma,
                    outSum,
                    outCg,
                    outRg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PreferenceLossResult(
                    PreferenceLossSummary.fromNative(outSum),
                    len == 0L ? new float[0] : outCg.toArray(ValueLayout.JAVA_FLOAT),
                    len == 0L ? new float[0] : outRg.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LossAndGrads> ktoLoss(
            float[] policyLogp,
            float[] refLogp,
            byte[] desirable,
            double beta,
            double desirableWeight,
            double undesirableWeight) {
        try (Arena arena = Arena.ofConfined()) {
            long len = policyLogp == null ? 0L : policyLogp.length;
            MemorySegment pSeg = allocFloats(arena, policyLogp);
            MemorySegment rSeg = allocFloats(arena, refLogp);
            MemorySegment dSeg = allocBytes(arena, desirable);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            MemorySegment outGrads = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_KTO_LOSS.invokeExact(
                    pSeg, rSeg, dSeg, len, beta, desirableWeight, undesirableWeight, outLoss, outGrads);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossAndGrads(
                    outLoss.get(ValueLayout.JAVA_DOUBLE, 0L),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<PreferenceLossResult> orpoLoss(
            float[] chosenAvgLogp, float[] rejectedAvgLogp, double lam) {
        try (Arena arena = Arena.ofConfined()) {
            long len = chosenAvgLogp == null ? 0L : chosenAvgLogp.length;
            MemorySegment cSeg = allocFloats(arena, chosenAvgLogp);
            MemorySegment rSeg = allocFloats(arena, rejectedAvgLogp);
            MemorySegment outSum = arena.allocate(NativeRl.PREFERENCE_LOSS_SUMMARY_LAYOUT);
            MemorySegment outCg = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            MemorySegment outRg = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_ORPO_LOSS.invokeExact(
                    cSeg, rSeg, len, lam, outSum, outCg, outRg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PreferenceLossResult(
                    PreferenceLossSummary.fromNative(outSum),
                    len == 0L ? new float[0] : outCg.toArray(ValueLayout.JAVA_FLOAT),
                    len == 0L ? new float[0] : outRg.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<PreferenceLossResult> bradleyTerryRewardLoss(
            float[] chosenScores, float[] rejectedScores, double margin) {
        try (Arena arena = Arena.ofConfined()) {
            long len = chosenScores == null ? 0L : chosenScores.length;
            MemorySegment cSeg = allocFloats(arena, chosenScores);
            MemorySegment rSeg = allocFloats(arena, rejectedScores);
            MemorySegment outSum = arena.allocate(NativeRl.PREFERENCE_LOSS_SUMMARY_LAYOUT);
            MemorySegment outCg = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            MemorySegment outRg = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_BRADLEY_TERRY_REWARD_LOSS.invokeExact(
                    cSeg, rSeg, len, margin, outSum, outCg, outRg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PreferenceLossResult(
                    PreferenceLossSummary.fromNative(outSum),
                    len == 0L ? new float[0] : outCg.toArray(ValueLayout.JAVA_FLOAT),
                    len == 0L ? new float[0] : outRg.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 3. On-Policy Distillation (OPD / GKD) (2 functions)
    // =========================================================================

    public static SynopResult<OpdLossResult> opdDivergenceLossEx(
            float[] studentLogProbs,
            float[] teacherLogProbs,
            float[] weights,
            OpdDivergenceKind opdKind,
            double beta,
            double alpha) {
        try (Arena arena = Arena.ofConfined()) {
            long len = studentLogProbs == null ? 0L : studentLogProbs.length;
            MemorySegment sSeg = allocFloats(arena, studentLogProbs);
            MemorySegment tSeg = allocFloats(arena, teacherLogProbs);
            MemorySegment wSeg = allocFloats(arena, weights);
            MemorySegment outSum = arena.allocate(NativeRl.OPD_LOSS_SUMMARY_LAYOUT);
            MemorySegment outGrads = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_OPD_DIVERGENCE_LOSS_EX.invokeExact(
                    sSeg, tSeg, wSeg, len, opdKind.code(), beta, alpha, outSum, outGrads);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new OpdLossResult(
                    OpdLossSummary.fromNative(outSum),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> opdHybridAdvantage(
            float[] studentLogProbs,
            float[] teacherLogProbs,
            float rlAdvantage,
            double rlWeight,
            double opdWeight) {
        try (Arena arena = Arena.ofConfined()) {
            long len = studentLogProbs == null ? 0L : studentLogProbs.length;
            MemorySegment sSeg = allocFloats(arena, studentLogProbs);
            MemorySegment tSeg = allocFloats(arena, teacherLogProbs);
            MemorySegment out = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_OPD_HYBRID_ADVANTAGE.invokeExact(
                    sSeg, tSeg, len, rlAdvantage, rlWeight, opdWeight, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(len == 0L ? new float[0] : out.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 4. DMD / DMD2 & sCM (6 functions)
    // =========================================================================

    public static SynopResult<LossAndGrads> dmdScoreMatchingGrad(
            float[] xFake,
            float[] realScorePred,
            float[] fakeScorePred,
            double timestepWeight,
            boolean normalize) {
        try (Arena arena = Arena.ofConfined()) {
            long len = xFake == null ? 0L : xFake.length;
            MemorySegment xfSeg = allocFloats(arena, xFake);
            MemorySegment rsSeg = allocFloats(arena, realScorePred);
            MemorySegment fsSeg = allocFloats(arena, fakeScorePred);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            MemorySegment outGrads = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_DMD_SCORE_MATCHING_GRAD.invokeExact(
                    xfSeg, rsSeg, fsSeg, len, timestepWeight, normalize, outLoss, outGrads);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossAndGrads(
                    outLoss.get(ValueLayout.JAVA_DOUBLE, 0L),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> fakeScoreDenoisingLoss(
            float[] fakeScorePred, float[] target, double weight) {
        try (Arena arena = Arena.ofConfined()) {
            long len = fakeScorePred == null ? 0L : fakeScorePred.length;
            MemorySegment fSeg = allocFloats(arena, fakeScorePred);
            MemorySegment tSeg = allocFloats(arena, target);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_FAKE_SCORE_DENOISING_LOSS.invokeExact(
                    fSeg, tSeg, len, weight, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> dmd2GanCriticLoss(float[] realLogits, float[] fakeLogits) {
        try (Arena arena = Arena.ofConfined()) {
            long len = realLogits == null ? 0L : realLogits.length;
            MemorySegment rSeg = allocFloats(arena, realLogits);
            MemorySegment fSeg = allocFloats(arena, fakeLogits);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_DMD2_GAN_CRITIC_LOSS.invokeExact(
                    rSeg, fSeg, len, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> dmd2GanGeneratorLoss(float[] fakeLogits) {
        try (Arena arena = Arena.ofConfined()) {
            long len = fakeLogits == null ? 0L : fakeLogits.length;
            MemorySegment fSeg = allocFloats(arena, fakeLogits);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_DMD2_GAN_GENERATOR_LOSS.invokeExact(
                    fSeg, len, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LossAndGrads> dmdRegressionAnchorLoss(
            float[] xFake, float[] xAnchor, double weight) {
        try (Arena arena = Arena.ofConfined()) {
            long len = xFake == null ? 0L : xFake.length;
            MemorySegment fSeg = allocFloats(arena, xFake);
            MemorySegment aSeg = allocFloats(arena, xAnchor);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            MemorySegment outGrads = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_DMD_REGRESSION_ANCHOR_LOSS.invokeExact(
                    fSeg, aSeg, len, weight, outLoss, outGrads);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossAndGrads(
                    outLoss.get(ValueLayout.JAVA_DOUBLE, 0L),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LossAndGrads> scmConsistencyLoss(
            float[] predT, float[] targetTMinusDt, double huberC, double weight) {
        try (Arena arena = Arena.ofConfined()) {
            long len = predT == null ? 0L : predT.length;
            MemorySegment pSeg = allocFloats(arena, predT);
            MemorySegment tSeg = allocFloats(arena, targetTMinusDt);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            MemorySegment outGrads = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_SCM_CONSISTENCY_LOSS.invokeExact(
                    pSeg, tSeg, len, huberC, weight, outLoss, outGrads);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossAndGrads(
                    outLoss.get(ValueLayout.JAVA_DOUBLE, 0L),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 5. Image / Video Diffusion & Flow RL + Audio LM RL (6 functions)
    // =========================================================================

    public static SynopResult<PolicyLossResult> ddpoFlowGrpoLoss(
            float[] newStepLogProbs,
            float[] oldStepLogProbs,
            float[] refStepLogProbs,
            float[] stepWeights,
            float advantage,
            double clipLow,
            double clipHigh,
            double klBeta,
            KlEstimator klKind) {
        try (Arena arena = Arena.ofConfined()) {
            long len = newStepLogProbs == null ? 0L : newStepLogProbs.length;
            MemorySegment nSeg = allocFloats(arena, newStepLogProbs);
            MemorySegment oSeg = allocFloats(arena, oldStepLogProbs);
            MemorySegment rSeg = allocFloats(arena, refStepLogProbs);
            MemorySegment wSeg = allocFloats(arena, stepWeights);
            MemorySegment outSum = arena.allocate(NativeRl.POLICY_LOSS_SUMMARY_LAYOUT);
            MemorySegment outGrads = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_DDPO_FLOW_GRPO_LOSS.invokeExact(
                    nSeg,
                    oSeg,
                    rSeg,
                    wSeg,
                    len,
                    advantage,
                    clipLow,
                    clipHigh,
                    klBeta,
                    klKind.code(),
                    outSum,
                    outGrads);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PolicyLossResult(
                    PolicyLossSummary.fromNative(outSum),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<DiffusionDpoResult> diffusionDpoLoss(
            float[] modelPredW,
            float[] targetW,
            float[] refPredW,
            float[] modelPredL,
            float[] targetL,
            float[] refPredL,
            double beta) {
        try (Arena arena = Arena.ofConfined()) {
            long len = modelPredW == null ? 0L : modelPredW.length;
            MemorySegment mpw = allocFloats(arena, modelPredW);
            MemorySegment tw = allocFloats(arena, targetW);
            MemorySegment rpw = allocFloats(arena, refPredW);
            MemorySegment mpl = allocFloats(arena, modelPredL);
            MemorySegment tl = allocFloats(arena, targetL);
            MemorySegment rpl = allocFloats(arena, refPredL);
            MemorySegment outSum = arena.allocate(NativeRl.DIFFUSION_DPO_SUMMARY_LAYOUT);
            MemorySegment outWg = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            MemorySegment outLg = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_DIFFUSION_DPO_LOSS.invokeExact(
                    mpw, tw, rpw, mpl, tl, rpl, len, beta, outSum, outWg, outLg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DiffusionDpoResult(
                    DiffusionDpoSummary.fromNative(outSum),
                    len == 0L ? new float[0] : outWg.toArray(ValueLayout.JAVA_FLOAT),
                    len == 0L ? new float[0] : outLg.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LossAndGrads> reflDirectRewardLoss(
            float rewardScore,
            double rewardScale,
            float[] modelPred,
            float[] anchorPred,
            double anchorWeight) {
        try (Arena arena = Arena.ofConfined()) {
            long len = modelPred == null ? 0L : modelPred.length;
            MemorySegment mpSeg = allocFloats(arena, modelPred);
            MemorySegment apSeg = allocFloats(arena, anchorPred);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            MemorySegment outGrads = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_REFL_DIRECT_REWARD_LOSS.invokeExact(
                    rewardScore, rewardScale, mpSeg, apSeg, len, anchorWeight, outLoss, outGrads);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossAndGrads(
                    outLoss.get(ValueLayout.JAVA_DOUBLE, 0L),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> videoTemporalConsistencyLoss(
            float[] flatFrameLatents,
            long numFrames,
            long frameDim,
            double firstOrderWeight,
            double flickerWeight) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment fSeg = allocFloats(arena, flatFrameLatents);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_VIDEO_TEMPORAL_CONSISTENCY_LOSS.invokeExact(
                    fSeg, numFrames, frameDim, firstOrderWeight, flickerWeight, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<PolicyLossResult> rvqMultiCodebookGrpoLoss(
            float[] newTextLp,
            float[] oldTextLp,
            float[] refTextLp,
            float[][] newCodebooks,
            float[][] oldCodebooks,
            float[][] refCodebooks,
            double textWeight,
            double[] codebookWeights,
            float advantage,
            double clipLow,
            double clipHigh,
            double klBeta,
            KlEstimator klKind) {
        try (Arena arena = Arena.ofConfined()) {
            long textLen = newTextLp == null ? 0L : newTextLp.length;
            int numCb = newCodebooks == null ? 0 : newCodebooks.length;
            long[] cbLens = new long[numCb];
            long cbTotal = 0L;
            for (int i = 0; i < numCb; i++) {
                cbLens[i] = newCodebooks[i].length;
                cbTotal += cbLens[i];
            }
            float[] newCbFlat = flattenFloats(newCodebooks, (int) cbTotal);
            float[] oldCbFlat = flattenFloats(oldCodebooks, (int) cbTotal);
            float[] refCbFlat = refCodebooks == null ? null : flattenFloats(refCodebooks, (int) cbTotal);

            MemorySegment ntSeg = allocFloats(arena, newTextLp);
            MemorySegment otSeg = allocFloats(arena, oldTextLp);
            MemorySegment rtSeg = allocFloats(arena, refTextLp);
            MemorySegment ncbSeg = allocFloats(arena, newCbFlat);
            MemorySegment ocbSeg = allocFloats(arena, oldCbFlat);
            MemorySegment rcbSeg = allocFloats(arena, refCbFlat);
            MemorySegment cbLensSeg = allocLongs(arena, cbLens);
            MemorySegment cbWSeg = allocDoubles(arena, codebookWeights);
            MemorySegment outSum = arena.allocate(NativeRl.POLICY_LOSS_SUMMARY_LAYOUT);
            long totalGradsCap = textLen + cbTotal;
            MemorySegment outGrads = totalGradsCap > 0L
                    ? arena.allocate(ValueLayout.JAVA_FLOAT, totalGradsCap)
                    : MemorySegment.NULL;
            MemorySegment outGradsLen = arena.allocate(ValueLayout.JAVA_LONG);

            int status = (int) NativeRl.SYNOP_RL_RVQ_MULTI_CODEBOOK_GRPO_LOSS.invokeExact(
                    ntSeg,
                    otSeg,
                    rtSeg,
                    textLen,
                    ncbSeg,
                    ocbSeg,
                    rcbSeg,
                    cbLensSeg,
                    (long) numCb,
                    textWeight,
                    cbWSeg,
                    advantage,
                    clipLow,
                    clipHigh,
                    klBeta,
                    klKind.code(),
                    outSum,
                    outGrads,
                    totalGradsCap,
                    outGradsLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int actualLen = Math.toIntExact(outGradsLen.get(ValueLayout.JAVA_LONG, 0L));
            float[] grads = new float[actualLen];
            if (actualLen > 0) {
                MemorySegment.copy(outGrads, ValueLayout.JAVA_FLOAT, 0L, grads, 0, actualLen);
            }
            return SynopResult.ok(new PolicyLossResult(PolicyLossSummary.fromNative(outSum), grads));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> audioTextAlignmentLoss(
            AlignmentSpan[] spans, double minFramesPerTok, double maxFramesPerTok) {
        try (Arena arena = Arena.ofConfined()) {
            long count = spans == null ? 0L : spans.length;
            MemorySegment spansSeg = MemorySegment.NULL;
            if (count > 0L) {
                long stride = NativeRl.ALIGNMENT_SPAN_LAYOUT.byteSize();
                spansSeg = arena.allocate(NativeRl.ALIGNMENT_SPAN_LAYOUT, count);
                for (int i = 0; i < spans.length; i++) {
                    spans[i].writeTo(spansSeg, i * stride);
                }
            }
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_AUDIO_TEXT_ALIGNMENT_LOSS.invokeExact(
                    spansSeg, count, minFramesPerTok, maxFramesPerTok, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 6. Classic Control / Offline / World Model (DreamerV3) RL (11 functions)
    // =========================================================================

    public static SynopResult<LossAndTdErrors> sacCriticLoss(
            float[] qPred, float[] qTarget, float[] isWeights) {
        try (Arena arena = Arena.ofConfined()) {
            long len = qPred == null ? 0L : qPred.length;
            MemorySegment qpSeg = allocFloats(arena, qPred);
            MemorySegment qtSeg = allocFloats(arena, qTarget);
            MemorySegment wSeg = allocFloats(arena, isWeights);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            MemorySegment outTd = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_SAC_CRITIC_LOSS.invokeExact(
                    qpSeg, qtSeg, wSeg, len, outLoss, outTd);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossAndTdErrors(
                    outLoss.get(ValueLayout.JAVA_DOUBLE, 0L),
                    len == 0L ? new float[0] : outTd.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> sacActorLoss(
            float[] logProbs, float[] minQValues, double alpha) {
        try (Arena arena = Arena.ofConfined()) {
            long len = logProbs == null ? 0L : logProbs.length;
            MemorySegment lpSeg = allocFloats(arena, logProbs);
            MemorySegment qSeg = allocFloats(arena, minQValues);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_SAC_ACTOR_LOSS.invokeExact(
                    lpSeg, qSeg, len, alpha, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<SacAlphaSummary> sacAlphaLoss(
            double logAlpha, float[] logProbs, double targetEntropy) {
        try (Arena arena = Arena.ofConfined()) {
            long len = logProbs == null ? 0L : logProbs.length;
            MemorySegment lpSeg = allocFloats(arena, logProbs);
            MemorySegment outSum = arena.allocate(NativeRl.SAC_ALPHA_SUMMARY_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_SAC_ALPHA_LOSS.invokeExact(
                    logAlpha, lpSeg, len, targetEntropy, outSum);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(SacAlphaSummary.fromNative(outSum));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> td3ActorLoss(float[] q1Values) {
        try (Arena arena = Arena.ofConfined()) {
            long len = q1Values == null ? 0L : q1Values.length;
            MemorySegment qSeg = allocFloats(arena, q1Values);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_TD3_ACTOR_LOSS.invokeExact(qSeg, len, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<LossAndTdErrors> doubleDqnHuberLoss(
            float[] qTaken, float[] targets, float[] isWeights, double delta) {
        try (Arena arena = Arena.ofConfined()) {
            long len = qTaken == null ? 0L : qTaken.length;
            MemorySegment qtSeg = allocFloats(arena, qTaken);
            MemorySegment tgSeg = allocFloats(arena, targets);
            MemorySegment wSeg = allocFloats(arena, isWeights);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            MemorySegment outTd = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_DOUBLE_DQN_HUBER_LOSS.invokeExact(
                    qtSeg, tgSeg, wSeg, len, delta, outLoss, outTd);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LossAndTdErrors(
                    outLoss.get(ValueLayout.JAVA_DOUBLE, 0L),
                    len == 0L ? new float[0] : outTd.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> cqlConservativePenalty(
            float[] flatQAllActions,
            long numSamples,
            long numActions,
            float[] qDataset,
            double cqlAlpha) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment qAllSeg = allocFloats(arena, flatQAllActions);
            MemorySegment qDsSeg = allocFloats(arena, qDataset);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_CQL_CONSERVATIVE_PENALTY.invokeExact(
                    qAllSeg, numSamples, numActions, qDsSeg, cqlAlpha, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> iqlExpectileLoss(
            float[] qValues, float[] vValues, double tau) {
        try (Arena arena = Arena.ofConfined()) {
            long len = qValues == null ? 0L : qValues.length;
            MemorySegment qSeg = allocFloats(arena, qValues);
            MemorySegment vSeg = allocFloats(arena, vValues);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_IQL_EXPECTILE_LOSS.invokeExact(
                    qSeg, vSeg, len, tau, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> dreamerLambdaReturns(
            float[] rewards, float[] values, float[] continues, double gamma, double gaeLambda) {
        try (Arena arena = Arena.ofConfined()) {
            long len = rewards == null ? 0L : rewards.length;
            MemorySegment rSeg = allocFloats(arena, rewards);
            MemorySegment vSeg = allocFloats(arena, values);
            MemorySegment cSeg = allocFloats(arena, continues);
            MemorySegment out = len > 0L ? arena.allocate(ValueLayout.JAVA_FLOAT, len) : MemorySegment.NULL;
            int status = (int) NativeRl.SYNOP_RL_DREAMER_LAMBDA_RETURNS.invokeExact(
                    rSeg, vSeg, cSeg, len, gamma, gaeLambda, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(len == 0L ? new float[0] : out.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> worldDynamicsKlLoss(
            float[] postLogProbs, float[] priorLogProbs, double freeBits) {
        try (Arena arena = Arena.ofConfined()) {
            long len = postLogProbs == null ? 0L : postLogProbs.length;
            MemorySegment postSeg = allocFloats(arena, postLogProbs);
            MemorySegment priorSeg = allocFloats(arena, priorLogProbs);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_WORLD_DYNAMICS_KL_LOSS.invokeExact(
                    postSeg, priorSeg, len, freeBits, outLoss);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static double symlog(double x) {
        try {
            return (double) NativeRl.SYNOP_RL_SYMLOG.invokeExact(x);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static double symexp(double x) {
        try {
            return (double) NativeRl.SYNOP_RL_SYMEXP.invokeExact(x);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 8. Full 141-Symbol RL Catalog (1 function)
    // =========================================================================

    public static SynopResult<RlCatalog> catalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeRl.RL_CATALOG_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(RlCatalog.fromNative(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 11. RLCD Proper Scoring & Masked Agentic Surrogates (PPO / CISPO / GSPO)
    // =========================================================================

    public static SynopResult<CalibratedDecisionLossOutput> calibratedDecisionLoss(
            double[] candidateLogits,
            double[] refLogits,
            long targetClass,
            ProperScoringRule rule,
            double klCoef,
            double temperature) {
        if (rule == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "null rule");
        }
        if (candidateLogits != null
                && refLogits != null
                && refLogits.length != candidateLogits.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "refLogits length must match candidateLogits length");
        }
        try (Arena arena = Arena.ofConfined()) {
            long n = candidateLogits == null ? 0L : candidateLogits.length;
            MemorySegment logitsSeg = allocDoubles(arena, candidateLogits);
            MemorySegment refSeg = allocDoubles(arena, refLogits);
            MemorySegment outProbs = n > 0L
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, n)
                    : MemorySegment.NULL;
            MemorySegment outDLogits = n > 0L
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, n)
                    : MemorySegment.NULL;
            MemorySegment outResult = arena.allocate(NativeRl.RL_CALIBRATED_LOSS_RESULT_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_CALIBRATED_DECISION_LOSS.invokeExact(
                    logitsSeg,
                    refSeg,
                    n,
                    targetClass,
                    rule.code(),
                    klCoef,
                    temperature,
                    outProbs,
                    outDLogits,
                    outResult);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CalibratedDecisionLossOutput(
                    CalibratedLossResult.fromNative(outResult),
                    n == 0L ? new double[0] : outProbs.toArray(ValueLayout.JAVA_DOUBLE),
                    n == 0L ? new double[0] : outDLogits.toArray(ValueLayout.JAVA_DOUBLE)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Double> rlcdReward(
            double[] probs, long targetClass, ProperScoringRule rule) {
        if (rule == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "null rule");
        }
        try (Arena arena = Arena.ofConfined()) {
            long n = probs == null ? 0L : probs.length;
            MemorySegment probsSeg = allocDoubles(arena, probs);
            MemorySegment outReward = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_RL_RLCD_REWARD.invokeExact(
                    probsSeg, n, targetClass, rule.code(), outReward);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outReward.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<PolicyLossResult> ppoClipLossMasked(
            float[] newLogp,
            float[] oldLogp,
            float[] advantages,
            float[] mask,
            double clipEps) {
        if (newLogp != null && oldLogp != null && advantages != null && mask != null) {
            int n = newLogp.length;
            if (oldLogp.length != n || advantages.length != n || mask.length != n) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG, "ppoClipLossMasked length mismatch");
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            long len = newLogp == null ? 0L : newLogp.length;
            MemorySegment newSeg = allocFloats(arena, newLogp);
            MemorySegment oldSeg = allocFloats(arena, oldLogp);
            MemorySegment advSeg = allocFloats(arena, advantages);
            MemorySegment maskSeg = allocFloats(arena, mask);
            MemorySegment outGrads = len > 0L
                    ? arena.allocate(ValueLayout.JAVA_FLOAT, len)
                    : MemorySegment.NULL;
            MemorySegment outSum = arena.allocate(NativeRl.POLICY_LOSS_SUMMARY_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_PPO_CLIP_LOSS_MASKED.invokeExact(
                    newSeg, oldSeg, advSeg, maskSeg, len, clipEps, outGrads, outSum);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PolicyLossResult(
                    PolicyLossSummary.fromNative(outSum),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<PolicyLossResult> cispoLossMasked(
            float[] newLogp,
            float[] oldLogp,
            float[] advantages,
            float[] mask,
            double clipEpsLow,
            double clipEpsHigh) {
        if (newLogp != null && oldLogp != null && advantages != null && mask != null) {
            int n = newLogp.length;
            if (oldLogp.length != n || advantages.length != n || mask.length != n) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG, "cispoLossMasked length mismatch");
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            long len = newLogp == null ? 0L : newLogp.length;
            MemorySegment newSeg = allocFloats(arena, newLogp);
            MemorySegment oldSeg = allocFloats(arena, oldLogp);
            MemorySegment advSeg = allocFloats(arena, advantages);
            MemorySegment maskSeg = allocFloats(arena, mask);
            MemorySegment outGrads = len > 0L
                    ? arena.allocate(ValueLayout.JAVA_FLOAT, len)
                    : MemorySegment.NULL;
            MemorySegment outSum = arena.allocate(NativeRl.POLICY_LOSS_SUMMARY_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_CISPO_LOSS_MASKED.invokeExact(
                    newSeg, oldSeg, advSeg, maskSeg, len, clipEpsLow, clipEpsHigh, outGrads, outSum);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PolicyLossResult(
                    PolicyLossSummary.fromNative(outSum),
                    len == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<PolicyLossResult> gspoLossMasked(
            float[] newLogp,
            float[] oldLogp,
            float[] advantages,
            float[] mask,
            long[] seqLens,
            double clipEps) {
        if (newLogp != null && oldLogp != null && advantages != null && mask != null) {
            int n = newLogp.length;
            if (oldLogp.length != n || advantages.length != n || mask.length != n) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG, "gspoLossMasked length mismatch");
            }
            if (seqLens != null && seqLens.length > 0) {
                long total = 0L;
                for (long sl : seqLens) {
                    if (sl < 0L || sl > n - total) {
                        return SynopResult.err(
                                SynopStatus.ERR_INVALID_ARG,
                                "gspoLossMasked seqLens sum mismatch");
                    }
                    total += sl;
                }
                if (total != n) {
                    return SynopResult.err(
                            SynopStatus.ERR_INVALID_ARG,
                            "gspoLossMasked seqLens sum mismatch");
                }
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            long totalLen = newLogp == null ? 0L : newLogp.length;
            long numSeqs = seqLens == null ? 0L : seqLens.length;
            MemorySegment newSeg = allocFloats(arena, newLogp);
            MemorySegment oldSeg = allocFloats(arena, oldLogp);
            MemorySegment advSeg = allocFloats(arena, advantages);
            MemorySegment maskSeg = allocFloats(arena, mask);
            MemorySegment lensSeg = allocLongs(arena, seqLens);
            MemorySegment outGrads = totalLen > 0L
                    ? arena.allocate(ValueLayout.JAVA_FLOAT, totalLen)
                    : MemorySegment.NULL;
            MemorySegment outSum = arena.allocate(NativeRl.POLICY_LOSS_SUMMARY_LAYOUT);
            int status = (int) NativeRl.SYNOP_RL_GSPO_LOSS_MASKED.invokeExact(
                    newSeg, oldSeg, advSeg, maskSeg, lensSeg, numSeqs, clipEps, outGrads, outSum);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PolicyLossResult(
                    PolicyLossSummary.fromNative(outSum),
                    totalLen == 0L ? new float[0] : outGrads.toArray(ValueLayout.JAVA_FLOAT)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 12. Model-Agnostic Elastic Depth Distillation
    // =========================================================================

    public static SynopResult<DepthDistillationOutput> distillDepthStep(
            double[] studentLogits,
            double[] teacherLogits,
            double[] anchorLogits,
            long targetTokenOrNeg1,
            int studentDepth,
            int teacherDepth,
            int maxLoops,
            double temperature,
            DepthDistillationMode mode,
            DepthDistillationDivergence divergence,
            double klWeight,
            double ceWeight,
            double anchorKlWeight) {
        return distillDepthStep(
                studentLogits,
                teacherLogits,
                anchorLogits,
                targetTokenOrNeg1,
                studentDepth,
                teacherDepth,
                maxLoops,
                temperature,
                mode,
                divergence,
                klWeight,
                ceWeight,
                anchorKlWeight,
                true);
    }

    public static SynopResult<DepthDistillationOutput> distillDepthStep(
            double[] studentLogits,
            double[] teacherLogits,
            double[] anchorLogits,
            long targetTokenOrNeg1,
            int studentDepth,
            int teacherDepth,
            int maxLoops,
            double temperature,
            DepthDistillationMode mode,
            DepthDistillationDivergence divergence,
            double klWeight,
            double ceWeight,
            double anchorKlWeight,
            boolean computeGradients) {
        if (mode == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "mode is null");
        }
        if (divergence == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "divergence is null");
        }
        if (studentLogits != null && teacherLogits != null
                && studentLogits.length != teacherLogits.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "teacherLogits length must match studentLogits length");
        }
        if (studentLogits != null && anchorLogits != null
                && anchorLogits.length != studentLogits.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "anchorLogits length must match studentLogits length");
        }
        try (Arena arena = Arena.ofConfined()) {
            long vocab = studentLogits == null ? 0L : studentLogits.length;
            MemorySegment sSeg = allocDoubles(arena, studentLogits);
            MemorySegment tSeg = allocDoubles(arena, teacherLogits);
            MemorySegment aSeg = allocDoubles(arena, anchorLogits);
            MemorySegment outGrads = (computeGradients && vocab > 0L)
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, vocab)
                    : MemorySegment.NULL;
            MemorySegment outRes = arena.allocate(NativeRl.DEPTH_DISTILLATION_RESULT_LAYOUT);
            int status = (int) NativeRl.SYNOP_DISTILL_DEPTH_STEP.invokeExact(
                    sSeg,
                    tSeg,
                    aSeg,
                    vocab,
                    targetTokenOrNeg1,
                    studentDepth,
                    teacherDepth,
                    maxLoops,
                    temperature,
                    mode.code(),
                    divergence.code(),
                    klWeight,
                    ceWeight,
                    anchorKlWeight,
                    outGrads,
                    outRes);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new DepthDistillationOutput(
                    DepthDistillationResult.fromNative(outRes),
                    (computeGradients && vocab > 0L)
                            ? outGrads.toArray(ValueLayout.JAVA_DOUBLE)
                            : new double[0]));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 13. Multimodal & Physical AI Distillation / RL Primitives
    //     (MeanFlow, Shortcut/SCFM, GRPO-Guard, Negative-WER, ReinFlow, FQL)
    // =========================================================================

    public static SynopResult<MeanFlowStepOutput> meanFlowStep(
            double[] uPred,
            double[] vT,
            double[] jvpDuDt,
            double r,
            double t,
            double adaptiveP,
            double adaptiveC,
            Double jvpClipNorm,
            boolean computeVectors) {
        if (uPred != null && vT != null && jvpDuDt != null
                && (vT.length != uPred.length || jvpDuDt.length != uPred.length)) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "meanFlowStep requires uPred, vT, and jvpDuDt to have equal length");
        }
        try (Arena arena = Arena.ofConfined()) {
            long dim = uPred == null ? 0L : uPred.length;
            MemorySegment uSeg = allocDoubles(arena, uPred);
            MemorySegment vSeg = allocDoubles(arena, vT);
            MemorySegment jvpSeg = allocDoubles(arena, jvpDuDt);
            MemorySegment outTarget = (computeVectors && dim > 0L)
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, dim)
                    : MemorySegment.NULL;
            MemorySegment outGrad = (computeVectors && dim > 0L)
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, dim)
                    : MemorySegment.NULL;
            MemorySegment outRes = arena.allocate(NativeRl.MEAN_FLOW_RESULT_LAYOUT);
            int status = (int) NativeRl.SYNOP_MEAN_FLOW_STEP.invokeExact(
                    uSeg,
                    vSeg,
                    jvpSeg,
                    dim,
                    r,
                    t,
                    adaptiveP,
                    adaptiveC,
                    (byte) (jvpClipNorm != null ? 1 : 0),
                    jvpClipNorm != null ? jvpClipNorm.doubleValue() : 0.0,
                    outTarget,
                    outGrad,
                    outRes);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MeanFlowStepOutput(
                    MeanFlowResult.fromNative(outRes),
                    (computeVectors && dim > 0L) ? outTarget.toArray(ValueLayout.JAVA_DOUBLE) : new double[0],
                    (computeVectors && dim > 0L) ? outGrad.toArray(ValueLayout.JAVA_DOUBLE) : new double[0]));
        } catch (Throwable ex) {
            throw NativeCore.wrapThrowable(ex);
        }
    }

    public static SynopResult<ShortcutScfmStepOutput> shortcutScfmStep(
            double[] s2d,
            double[] s1,
            double[] s2,
            double t,
            double stepSizeD,
            double[] fmSBase,
            double[] fmVTrue,
            double[] cumulativeTarget,
            double scWeight,
            double fmWeight,
            double cumulativeWeight,
            boolean computeVectors) {
        if (s2d != null) {
            int dim = s2d.length;
            if ((s1 != null && s1.length != dim) || (s2 != null && s2.length != dim)) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG,
                        "shortcutScfmStep requires s2d, s1, and s2 to have equal length");
            }
            if (fmSBase != null && fmSBase.length != dim) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG, "fmSBase length must match s2d length");
            }
            if (fmVTrue != null && fmVTrue.length != dim) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG, "fmVTrue length must match s2d length");
            }
            if (cumulativeTarget != null && cumulativeTarget.length != dim) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG,
                        "cumulativeTarget length must match s2d length");
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            long dim = s2d == null ? 0L : s2d.length;
            MemorySegment s2dSeg = allocDoubles(arena, s2d);
            MemorySegment s1Seg = allocDoubles(arena, s1);
            MemorySegment s2Seg = allocDoubles(arena, s2);
            MemorySegment fmBaseSeg = allocDoubles(arena, fmSBase);
            MemorySegment fmVSeg = allocDoubles(arena, fmVTrue);
            MemorySegment cumSeg = allocDoubles(arena, cumulativeTarget);
            MemorySegment outTarget = (computeVectors && dim > 0L)
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, dim)
                    : MemorySegment.NULL;
            MemorySegment outDS2d = (computeVectors && dim > 0L)
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, dim)
                    : MemorySegment.NULL;
            MemorySegment outDSBase = (computeVectors && dim > 0L)
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, dim)
                    : MemorySegment.NULL;
            MemorySegment outRes = arena.allocate(NativeRl.SHORTCUT_SCFM_RESULT_LAYOUT);
            int status = (int) NativeRl.SYNOP_SHORTCUT_SCFM_STEP.invokeExact(
                    s2dSeg,
                    s1Seg,
                    s2Seg,
                    dim,
                    t,
                    stepSizeD,
                    fmBaseSeg,
                    fmVSeg,
                    cumSeg,
                    scWeight,
                    fmWeight,
                    cumulativeWeight,
                    outTarget,
                    outDS2d,
                    outDSBase,
                    outRes);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ShortcutScfmStepOutput(
                    ShortcutScfmResult.fromNative(outRes),
                    (computeVectors && dim > 0L) ? outTarget.toArray(ValueLayout.JAVA_DOUBLE) : new double[0],
                    (computeVectors && dim > 0L) ? outDS2d.toArray(ValueLayout.JAVA_DOUBLE) : new double[0],
                    (computeVectors && dim > 0L) ? outDSBase.toArray(ValueLayout.JAVA_DOUBLE) : new double[0]));
        } catch (Throwable ex) {
            throw NativeCore.wrapThrowable(ex);
        }
    }

    public static SynopResult<GrpoGuardOutput> grpoGuardRegulatedRatio(
            double[] groupLogRatios,
            GrpoGuardConfig config,
            boolean computeVectors) {
        try (Arena arena = Arena.ofConfined()) {
            long n = groupLogRatios == null ? 0L : groupLogRatios.length;
            MemorySegment inSeg = allocDoubles(arena, groupLogRatios);
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(arena);
            MemorySegment outNorm = (computeVectors && n > 0L)
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, n)
                    : MemorySegment.NULL;
            MemorySegment outUnclip = (computeVectors && n > 0L)
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, n)
                    : MemorySegment.NULL;
            MemorySegment outReg = (computeVectors && n > 0L)
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, n)
                    : MemorySegment.NULL;
            MemorySegment outRes = arena.allocate(NativeRl.GRPO_GUARD_RESULT_LAYOUT);
            int status = (int) NativeRl.SYNOP_GRPO_GUARD_REGULATED_RATIO.invokeExact(
                    inSeg, n, cfgSeg, outNorm, outUnclip, outReg, outRes);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GrpoGuardOutput(
                    GrpoGuardResult.fromNative(outRes),
                    (computeVectors && n > 0L) ? outNorm.toArray(ValueLayout.JAVA_DOUBLE) : new double[0],
                    (computeVectors && n > 0L) ? outUnclip.toArray(ValueLayout.JAVA_DOUBLE) : new double[0],
                    (computeVectors && n > 0L) ? outReg.toArray(ValueLayout.JAVA_DOUBLE) : new double[0]));
        } catch (Throwable ex) {
            throw NativeCore.wrapThrowable(ex);
        }
    }

    public static SynopResult<Double> negativeWerReward(
            List<String> referenceWords,
            List<String> hypothesisWords) {
        if (referenceWords == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "referenceWords is null");
        }
        if (hypothesisWords == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "hypothesisWords is null");
        }
        try (Arena arena = Arena.ofConfined()) {
            long refCount = referenceWords.size();
            long hypCount = hypothesisWords.size();
            MemorySegment refPtrs = allocCStringArray(arena, referenceWords);
            MemorySegment hypPtrs = allocCStringArray(arena, hypothesisWords);
            MemorySegment outReward = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) NativeRl.SYNOP_NEGATIVE_WER_REWARD.invokeExact(
                    refPtrs, refCount, hypPtrs, hypCount, outReward);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outReward.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable ex) {
            throw NativeCore.wrapThrowable(ex);
        }
    }

    private static MemorySegment allocCStringArray(Arena arena, List<String> words) {
        int n = words.size();
        if (n == 0) {
            return MemorySegment.NULL;
        }
        MemorySegment arr = arena.allocate(ValueLayout.ADDRESS, n);
        for (int i = 0; i < n; i++) {
            String w = words.get(i);
            arr.setAtIndex(
                    ValueLayout.ADDRESS,
                    i,
                    w == null ? MemorySegment.NULL : arena.allocateFrom(w, StandardCharsets.UTF_8));
        }
        return arr;
    }

    public static SynopResult<ReinFlowStepOutput> reinFlowStepLoss(
            double[] muFlat,
            double[] logSigmaFlat,
            double[] nextActionsFlat,
            long numSteps,
            long actionDim,
            double oldLogProb,
            double advantage,
            Double refLogProb,
            ReinFlowConfig config,
            boolean computeGradients) {
        if (numSteps <= 0L || actionDim <= 0L) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "reinFlowStepLoss requires numSteps > 0 and actionDim > 0");
        }
        long total;
        try {
            total = Math.multiplyExact(numSteps, actionDim);
        } catch (ArithmeticException e) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "numSteps * actionDim overflow");
        }
        if (total > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "numSteps * actionDim exceeds int range");
        }
        if (muFlat != null && muFlat.length != (int) total) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG, "muFlat length must equal numSteps * actionDim");
        }
        if (logSigmaFlat != null && logSigmaFlat.length != (int) total) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "logSigmaFlat length must equal numSteps * actionDim");
        }
        if (nextActionsFlat != null && nextActionsFlat.length != (int) total) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "nextActionsFlat length must equal numSteps * actionDim");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment muSeg = allocDoubles(arena, muFlat);
            MemorySegment lsSeg = allocDoubles(arena, logSigmaFlat);
            MemorySegment actSeg = allocDoubles(arena, nextActionsFlat);
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(arena);
            MemorySegment outStepLps = computeGradients
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, numSteps)
                    : MemorySegment.NULL;
            MemorySegment outDMu = computeGradients
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, total)
                    : MemorySegment.NULL;
            MemorySegment outDLs = computeGradients
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, total)
                    : MemorySegment.NULL;
            MemorySegment outRes = arena.allocate(NativeRl.REINFLOW_RESULT_LAYOUT);
            int status = (int) NativeRl.SYNOP_REINFLOW_STEP_LOSS.invokeExact(
                    muSeg,
                    lsSeg,
                    actSeg,
                    numSteps,
                    actionDim,
                    oldLogProb,
                    advantage,
                    (byte) (refLogProb != null ? 1 : 0),
                    refLogProb != null ? refLogProb.doubleValue() : 0.0,
                    cfgSeg,
                    outStepLps,
                    outDMu,
                    outDLs,
                    outRes);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ReinFlowStepOutput(
                    ReinFlowResult.fromNative(outRes),
                    computeGradients ? outStepLps.toArray(ValueLayout.JAVA_DOUBLE) : new double[0],
                    computeGradients ? outDMu.toArray(ValueLayout.JAVA_DOUBLE) : new double[0],
                    computeGradients ? outDLs.toArray(ValueLayout.JAVA_DOUBLE) : new double[0]));
        } catch (Throwable ex) {
            throw NativeCore.wrapThrowable(ex);
        }
    }

    public static SynopResult<FqlStepOutput> fqlStep(
            double[] vPred,
            double[] a0Noise,
            double[] a1Data,
            double[] a1Step,
            double[] aFlowSg,
            double[] dQDa,
            double qPred,
            double reward,
            boolean done,
            double nextTargetQ,
            double q1Step,
            FqlConfig config,
            boolean computeGradients) {
        if (vPred != null) {
            int dim = vPred.length;
            if ((a0Noise != null && a0Noise.length != dim)
                    || (a1Data != null && a1Data.length != dim)
                    || (a1Step != null && a1Step.length != dim)
                    || (aFlowSg != null && aFlowSg.length != dim)
                    || (dQDa != null && dQDa.length != dim)) {
                return SynopResult.err(
                        SynopStatus.ERR_INVALID_ARG,
                        "fqlStep requires all 6 action vectors to have equal length");
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            long dim = vPred == null ? 0L : vPred.length;
            MemorySegment vpSeg = allocDoubles(arena, vPred);
            MemorySegment a0Seg = allocDoubles(arena, a0Noise);
            MemorySegment a1Seg = allocDoubles(arena, a1Data);
            MemorySegment a1sSeg = allocDoubles(arena, a1Step);
            MemorySegment afSeg = allocDoubles(arena, aFlowSg);
            MemorySegment dqSeg = allocDoubles(arena, dQDa);
            MemorySegment cfgSeg = config == null ? MemorySegment.NULL : config.toNative(arena);
            MemorySegment outDVp = (computeGradients && dim > 0L)
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, dim)
                    : MemorySegment.NULL;
            MemorySegment outDA1s = (computeGradients && dim > 0L)
                    ? arena.allocate(ValueLayout.JAVA_DOUBLE, dim)
                    : MemorySegment.NULL;
            MemorySegment outRes = arena.allocate(NativeRl.FQL_RESULT_LAYOUT);
            int status = (int) NativeRl.SYNOP_FQL_STEP.invokeExact(
                    vpSeg,
                    a0Seg,
                    a1Seg,
                    a1sSeg,
                    afSeg,
                    dqSeg,
                    dim,
                    qPred,
                    reward,
                    (byte) (done ? 1 : 0),
                    nextTargetQ,
                    q1Step,
                    cfgSeg,
                    outDVp,
                    outDA1s,
                    outRes);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FqlStepOutput(
                    FqlResult.fromNative(outRes),
                    (computeGradients && dim > 0L) ? outDVp.toArray(ValueLayout.JAVA_DOUBLE) : new double[0],
                    (computeGradients && dim > 0L) ? outDA1s.toArray(ValueLayout.JAVA_DOUBLE) : new double[0]));
        } catch (Throwable ex) {
            throw NativeCore.wrapThrowable(ex);
        }
    }

    // =========================================================================
    // Package-Private Array Allocation & Prompt Packing Helpers
    // =========================================================================

    static MemorySegment allocFloats(Arena arena, float[] arr) {
        if (arr == null || arr.length == 0) {
            return MemorySegment.NULL;
        }
        return arena.allocateFrom(ValueLayout.JAVA_FLOAT, arr);
    }

    static MemorySegment allocDoubles(Arena arena, double[] arr) {
        if (arr == null || arr.length == 0) {
            return MemorySegment.NULL;
        }
        return arena.allocateFrom(ValueLayout.JAVA_DOUBLE, arr);
    }

    static MemorySegment allocInts(Arena arena, int[] arr) {
        if (arr == null || arr.length == 0) {
            return MemorySegment.NULL;
        }
        return arena.allocateFrom(ValueLayout.JAVA_INT, arr);
    }

    static MemorySegment allocLongs(Arena arena, long[] arr) {
        if (arr == null || arr.length == 0) {
            return MemorySegment.NULL;
        }
        return arena.allocateFrom(ValueLayout.JAVA_LONG, arr);
    }

    static MemorySegment allocBytes(Arena arena, byte[] arr) {
        if (arr == null || arr.length == 0) {
            return MemorySegment.NULL;
        }
        return arena.allocateFrom(ValueLayout.JAVA_BYTE, arr);
    }

    static float[] flattenFloats(float[][] arrays, int totalLen) {
        if (arrays == null) {
            return null;
        }
        float[] flat = new float[totalLen];
        int off = 0;
        for (float[] a : arrays) {
            System.arraycopy(a, 0, flat, off, a.length);
            off += a.length;
        }
        return flat;
    }

    record PackedPrompts(
            MemorySegment promptIds,
            MemorySegment tokensFlat,
            MemorySegment tokenLens,
            long count
    ) {}

    static PackedPrompts packPrompts(Arena arena, List<RolloutPrompt> prompts) {
        if (prompts == null || prompts.isEmpty()) {
            return new PackedPrompts(
                    MemorySegment.NULL, MemorySegment.NULL, MemorySegment.NULL, 0L);
        }
        int n = prompts.size();
        long[] ids = new long[n];
        long[] lens = new long[n];
        int total = 0;
        for (int i = 0; i < n; i++) {
            RolloutPrompt p = prompts.get(i);
            ids[i] = p.promptId();
            int len = p.tokenIds() == null ? 0 : p.tokenIds().length;
            lens[i] = len;
            total += len;
        }
        int[] flat = new int[total];
        int off = 0;
        for (RolloutPrompt p : prompts) {
            if (p.tokenIds() != null && p.tokenIds().length > 0) {
                System.arraycopy(p.tokenIds(), 0, flat, off, p.tokenIds().length);
                off += p.tokenIds().length;
            }
        }
        return new PackedPrompts(
                allocLongs(arena, ids),
                allocInts(arena, flat),
                allocLongs(arena, lens),
                n);
    }
}
