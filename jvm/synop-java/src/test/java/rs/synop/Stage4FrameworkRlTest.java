package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalDouble;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import rs.synop.framework.CallbackAction;
import rs.synop.framework.CallbackChain;
import rs.synop.framework.CheckpointMetaInfo;
import rs.synop.framework.CheckpointSnapshot;
import rs.synop.framework.CheckpointStore;
import rs.synop.framework.Framework;
import rs.synop.framework.FrameworkCatalog;
import rs.synop.framework.GradAccumController;
import rs.synop.framework.HistoryCallback;
import rs.synop.framework.MetricEntry;
import rs.synop.framework.MetricMap;
import rs.synop.framework.StepSummary;
import rs.synop.framework.StepSummaryInfo;
import rs.synop.framework.TrainConfig;
import rs.synop.framework.TrainConfigInfo;
import rs.synop.framework.TrainRunSummary;
import rs.synop.framework.TrainRunSummaryInfo;
import rs.synop.nativeabi.NativeFramework;
import rs.synop.nativeabi.NativeRl;
import rs.synop.rl.CachedRefPolicy;
import rs.synop.rl.CompositeReward;
import rs.synop.rl.DpoTrainer;
import rs.synop.rl.GaeEstimator;
import rs.synop.rl.GrpoNormalizer;
import rs.synop.rl.GrpoTrainer;
import rs.synop.rl.NoOpWeightSync;
import rs.synop.rl.OpdTrainer;
import rs.synop.rl.PpoTrainer;
import rs.synop.rl.PrioritizedReplayBuffer;
import rs.synop.rl.ReplayBatch;
import rs.synop.rl.RewardTrainer;
import rs.synop.rl.Rl;
import rs.synop.rl.RlCallbacks.ApplyStepOutput;
import rs.synop.rl.RlCallbacks.EnvStepOutput;
import rs.synop.rl.RlCallbacks.RolloutSampleOutput;
import rs.synop.rl.RlEnums.DepthDistillationDivergence;
import rs.synop.rl.RlEnums.DepthDistillationMode;
import rs.synop.rl.RlEnums.DpoLossKind;
import rs.synop.rl.RlEnums.GrpoAdvantageKind;
import rs.synop.rl.RlEnums.KlEstimator;
import rs.synop.rl.RlEnums.OpdDivergenceKind;
import rs.synop.rl.RlEnums.PreferenceAlgorithm;
import rs.synop.rl.RlEnums.ProperScoringRule;
import rs.synop.rl.RlStructs.AlignmentSpan;
import rs.synop.rl.RlStructs.CalibratedDecisionLossOutput;
import rs.synop.rl.RlStructs.DepthDistillationOutput;
import rs.synop.rl.RlStructs.DiffusionDpoResult;
import rs.synop.rl.RlStructs.DpoConfig;
import rs.synop.rl.RlStructs.GaeResult;
import rs.synop.rl.RlStructs.GrpoConfig;
import rs.synop.rl.RlStructs.KtoSample;
import rs.synop.rl.RlStructs.LossAndGrads;
import rs.synop.rl.RlStructs.LossAndTdErrors;
import rs.synop.rl.RlStructs.OpdConfig;
import rs.synop.rl.RlStructs.OpdLossResult;
import rs.synop.rl.RlStructs.PolicyLossResult;
import rs.synop.rl.RlStructs.PpoConfig;
import rs.synop.rl.RlStructs.PreferenceLossResult;
import rs.synop.rl.RlStructs.PreferencePair;
import rs.synop.rl.RlStructs.ReplayTransitionInfo;
import rs.synop.rl.RlStructs.RewardConfig;
import rs.synop.rl.RlStructs.RlCatalog;
import rs.synop.rl.RlStructs.RlStepSummary;
import rs.synop.rl.RlStructs.RolloutPrompt;
import rs.synop.rl.RlStructs.SacAlphaSummary;
import rs.synop.rl.RlStructs.SftConfig;
import rs.synop.rl.RlStructs.SftSample;
import rs.synop.rl.RlStructs.TokenRolloutInput;
import rs.synop.rl.RlStructs.VecEnvStepResult;
import rs.synop.rl.RlStructs.WeightSyncReceipt;
import rs.synop.rl.RlooEstimator;
import rs.synop.rl.SftTrainer;
import rs.synop.rl.SyncVecEnv;
import rs.synop.rl.UniformReplayBuffer;
import rs.synop.safety.SynopResult;

final class Stage4FrameworkRlTest {

    // =========================================================================
    // 1. POD Struct Layout Verification (23/23 exact C99 SYNOP_STATIC_ASSERT match)
    // =========================================================================

    @Test
    void all23PodStructLayoutsMatchC99StaticAssertsByteForByte() {
        // Framework PODs (6/6)
        assertEquals(80L, NativeFramework.TRAIN_CONFIG_INFO_LAYOUT.byteSize());
        assertEquals(72L, NativeFramework.METRIC_ENTRY_LAYOUT.byteSize());
        assertEquals(160L, NativeFramework.CHECKPOINT_META_INFO_LAYOUT.byteSize());
        assertEquals(40L, NativeFramework.STEP_SUMMARY_INFO_LAYOUT.byteSize());
        assertEquals(32L, NativeFramework.TRAIN_RUN_SUMMARY_INFO_LAYOUT.byteSize());
        assertEquals(32L, NativeFramework.FRAMEWORK_CATALOG_LAYOUT.byteSize());

        // RL PODs (17/17)
        assertEquals(48L, NativeRl.POLICY_LOSS_SUMMARY_LAYOUT.byteSize());
        assertEquals(40L, NativeRl.PREFERENCE_LOSS_SUMMARY_LAYOUT.byteSize());
        assertEquals(16L, NativeRl.OPD_LOSS_SUMMARY_LAYOUT.byteSize());
        assertEquals(16L, NativeRl.DIFFUSION_DPO_SUMMARY_LAYOUT.byteSize());
        assertEquals(16L, NativeRl.SAC_ALPHA_SUMMARY_LAYOUT.byteSize());
        assertEquals(32L, NativeRl.ALIGNMENT_SPAN_LAYOUT.byteSize());
        assertEquals(40L, NativeRl.REPLAY_TRANSITION_INFO_LAYOUT.byteSize());
        assertEquals(32L, NativeRl.RL_CATALOG_LAYOUT.byteSize());
        assertEquals(48L, NativeRl.WEIGHT_SYNC_RECEIPT_LAYOUT.byteSize());
        assertEquals(16L, NativeRl.ENV_STEP_INFO_LAYOUT.byteSize());
        assertEquals(64L, NativeRl.RL_STEP_SUMMARY_LAYOUT.byteSize());
        assertEquals(72L, NativeRl.RL_GRPO_CONFIG_LAYOUT.byteSize());
        assertEquals(88L, NativeRl.RL_PPO_CONFIG_LAYOUT.byteSize());
        assertEquals(72L, NativeRl.RL_DPO_CONFIG_LAYOUT.byteSize());
        assertEquals(24L, NativeRl.RL_SFT_CONFIG_LAYOUT.byteSize());
        assertEquals(72L, NativeRl.RL_OPD_CONFIG_LAYOUT.byteSize());
        assertEquals(24L, NativeRl.RL_REWARD_CONFIG_LAYOUT.byteSize());
        assertEquals(80L, NativeRl.RL_CALIBRATED_LOSS_RESULT_LAYOUT.byteSize());
        assertEquals(56L, NativeRl.DEPTH_DISTILLATION_RESULT_LAYOUT.byteSize());
    }

    // =========================================================================
    // 2. Framework Live FFI Tests (53/53 symbols)
    // =========================================================================

    @Test
    void frameworkTrainConfigGradAccumAndClipWorkLive() {
        TrainConfigInfo def = TrainConfig.defaultInfo().unwrap();
        assertTrue(def.maxSteps() > 0L);
        assertTrue(def.learningRate() > 0.0);

        TrainConfigInfo custom = new TrainConfigInfo(
                100L, 4L, 1e-3, 1.0, 42L, 10L, 25L, 50L, 5L, true, true, true, true);
        try (TrainConfig cfg = TrainConfig.create(custom).unwrap()) {
            assertTrue(cfg.isValid());
            cfg.validate().unwrap();
            TrainConfigInfo readBack = cfg.info().unwrap();
            assertEquals(100L, readBack.maxSteps());
            assertEquals(4L, readBack.gradAccumSteps());
            assertEquals(1e-3, readBack.learningRate(), 1e-12);
            assertEquals(1.0, readBack.maxGradNorm(), 1e-12);
            assertTrue(readBack.hasMaxGradNorm());
            assertTrue(readBack.hasWeightSyncEvery());
            assertEquals(5L, readBack.weightSyncEvery());
        }

        try (GradAccumController accum = GradAccumController.create(3L).unwrap()) {
            assertEquals(1.0f / 3.0f, accum.scale().unwrap(), 1e-6f);
            assertFalse(accum.recordMicroStep().unwrap());
            assertEquals(0L, accum.optimizerStep().unwrap());
            assertFalse(accum.recordMicroStep().unwrap());
            assertTrue(accum.recordMicroStep().unwrap());
            assertEquals(1L, accum.optimizerStep().unwrap());
        }

        float[] grads = new float[] {3.0f, 4.0f};
        double preClipNorm = Framework.clipGradNormL2(grads, 2.5).unwrap();
        assertEquals(5.0, preClipNorm, 1e-5);
        assertEquals(1.5f, grads[0], 1e-5f);
        assertEquals(2.0f, grads[1], 1e-5f);

        FrameworkCatalog cat = Framework.runtimeCatalog().unwrap();
        assertEquals(17, cat.pubUseSymbolCount());
        assertEquals(2, cat.callbackActionCount());
        assertTrue(cat.trainConfigBytes() > 0);
    }

    @Test
    void frameworkMetricMapCheckpointStoreAndSummariesWorkLive() {
        try (MetricMap m1 = MetricMap.create().unwrap();
             MetricMap m2 = MetricMap.create().unwrap()) {
            m1.insert("loss", 0.5).unwrap();
            m2.insert("acc", 0.9).unwrap();
            m1.extendWithPrefix("eval/", m2).unwrap();

            assertEquals(2L, m1.len().unwrap());
            OptionalDouble gotLoss = m1.get("loss").unwrap();
            assertTrue(gotLoss.isPresent());
            assertEquals(0.5, gotLoss.getAsDouble(), 1e-12);
            assertTrue(m1.get("missing").unwrap().isEmpty());
            assertEquals(0.9, m1.get("eval/acc").unwrap().orElseThrow(), 1e-12);

            MetricEntry e0 = m1.entryAt(0L).unwrap();
            assertFalse(e0.key().isEmpty());
            assertTrue(Double.isFinite(e0.value()));
        }

        try (CheckpointStore store = CheckpointStore.create().unwrap()) {
            Map<String, float[]> params = new LinkedHashMap<>();
            params.put("w1", new float[] {1.0f, -2.0f, 3.5f});
            params.put("b1", new float[] {0.25f});
            Map<String, Double> metrics = new LinkedHashMap<>();
            metrics.put("loss", 0.125);

            String savedTag = store.save("step_10", 10L, 2L, params, metrics).unwrap();
            assertEquals("step_10", savedTag);
            assertEquals(1L, store.listTagsCount().unwrap());
            assertEquals("step_10", store.listTagAt(0L).unwrap());

            try (CheckpointSnapshot snap = store.load("step_10").unwrap()) {
                CheckpointMetaInfo meta = snap.meta().unwrap();
                assertEquals(10L, meta.step());
                assertEquals(2L, meta.weightGeneration());
                assertEquals(2, meta.paramCount());
                assertEquals(1, meta.metricCount());
                assertEquals("step_10", meta.tag());

                String p0Name = snap.paramNameAt(0L).unwrap();
                float[] p0Data = snap.paramCopyAt(0L).unwrap();
                assertEquals("b1", p0Name);
                assertArrayEquals(new float[] {0.25f}, p0Data, 1e-6f);

                String p1Name = snap.paramNameAt(1L).unwrap();
                float[] p1Data = snap.paramCopyAt(1L).unwrap();
                assertEquals("w1", p1Name);
                assertArrayEquals(new float[] {1.0f, -2.0f, 3.5f}, p1Data, 1e-6f);

                MetricEntry me = snap.metricAt(0L).unwrap();
                assertEquals("loss", me.key());
                assertEquals(0.125, me.value(), 1e-12);
            }
        }

        try (HistoryCallback hist = HistoryCallback.create().unwrap();
             CallbackChain chain = CallbackChain.create().unwrap()) {
            assertTrue(chain.isEmpty().unwrap());
            chain.pushHistory(hist).unwrap();
            assertFalse(chain.isEmpty().unwrap());

            hist.recordStep(1L, 0.8, Map.of("lr", 1e-4)).unwrap();
            assertEquals(
                    CallbackAction.CONTINUE,
                    chain.emitStepEnd(2L, 0.6, Map.of("lr", 9e-5)).unwrap());
            assertEquals(CallbackAction.CONTINUE, chain.emitWeightSync(2L, 1L).unwrap());
            assertEquals(CallbackAction.CONTINUE, chain.emitCheckpointSaved(2L, "ckpt_2").unwrap());

            assertEquals(2L, hist.stepCount().unwrap());
            HistoryCallback.RecordedStepInfo sInfo = hist.stepInfoAt(0L).unwrap();
            assertEquals(1L, sInfo.step());
            assertTrue(sInfo.metricCount() >= 1L);
            MetricEntry sm = hist.stepMetricAt(0L, 0L).unwrap();
            assertFalse(sm.key().isEmpty());
            assertEquals(1L, hist.syncCount().unwrap());
            assertEquals(1L, hist.checkpointCount().unwrap());
        }

        try (StepSummary ss = StepSummary.create(5L, 0.42, 0.9, 3L, Map.of("kl", 0.01)).unwrap();
             TrainRunSummary rs = TrainRunSummary.create(
                     50L, true, 0.11, 7L, Map.of("best_loss", 0.10)).unwrap()) {
            StepSummaryInfo ssi = ss.info().unwrap();
            assertEquals(5L, ssi.step());
            assertEquals(0.42, ssi.loss(), 1e-12);
            assertEquals(0.9, ssi.gradNorm(), 1e-12);
            assertEquals(3L, ssi.weightGeneration());
            assertEquals(1, ssi.metricCount());
            assertEquals("kl", ss.metricAt(0L).unwrap().key());

            TrainRunSummaryInfo rsi = rs.info().unwrap();
            assertEquals(50L, rsi.totalSteps());
            assertTrue(rsi.stoppedEarly());
            assertEquals(0.11, rsi.finalLoss(), 1e-12);
            assertEquals(7L, rsi.finalWeightGeneration());
            assertEquals(1, rsi.metricCount());
            assertEquals("best_loss", rs.metricAt(0L).unwrap().key());
        }
    }

    // =========================================================================
    // 3. RL Pure Kernels, Replay Buffers & Non-Callback Adapters
    // =========================================================================

    @Test
    void rlAdvantageAndPolicyPreferenceOpdKernelsWorkLive() {
        long[] gids = new long[] {1L, 1L, 2L, 2L};
        float[] rews = new float[] {1.0f, 3.0f, 2.0f, 6.0f};
        float[] grpoAdv = Rl.grpoAdvantages(gids, rews, true, 1e-8).unwrap();
        assertEquals(4, grpoAdv.length);
        assertTrue(grpoAdv[1] > 0f && grpoAdv[0] < 0f);

        float[] rlooAdv = Rl.rlooAdvantages(gids, rews).unwrap();
        assertEquals(4, rlooAdv.length);
        assertEquals(-2.0f, rlooAdv[0], 1e-5f);
        assertEquals(2.0f, rlooAdv[1], 1e-5f);

        GaeResult gae = Rl.gaeAdvantages(
                new float[] {1.0f, 0.5f, 2.0f},
                new float[] {0.5f, 0.6f, 0.7f},
                new byte[] {0, 0, 1},
                0.0f,
                0.99,
                0.95,
                false).unwrap();
        assertEquals(3, gae.advantages().length);
        assertEquals(3, gae.returns().length);

        float[] mc = Rl.monteCarloReturns(new float[] {1.0f, 2.0f}, new byte[] {0, 1}, 0.5).unwrap();
        assertEquals(2.0f, mc[0], 1e-5f);
        assertEquals(2.0f, mc[1], 1e-5f);

        float[] td = Rl.nStepTdTargets(
                new float[] {1.0f, 2.0f},
                new byte[] {0, 0},
                new float[] {0.5f, 0.5f},
                0.5,
                2L).unwrap();
        assertEquals(2, td.length);

        assertEquals(0.0, Rl.klDivergence(-1.0, -1.0, KlEstimator.K3).unwrap(), 1e-12);
        assertTrue(Rl.klDivergence(-0.5, -1.5, KlEstimator.K1).unwrap() > 0.0);
        assertTrue(Rl.klDivergence(-0.5, -1.5, KlEstimator.K2).unwrap() > 0.0);

        PolicyLossResult ppo = Rl.ppoClipLoss(
                new float[] {-0.8f, -1.1f},
                new float[] {-1.0f, -1.0f},
                new float[] {1.0f, -0.5f},
                0.2,
                0.2,
                0.01,
                new float[] {-1.0f, -1.0f},
                0.05,
                KlEstimator.K3).unwrap();
        assertTrue(Double.isFinite(ppo.summary().totalLoss()));
        assertEquals(2, ppo.grads().length);

        PolicyLossResult grpoEx = Rl.grpoLossEx(
                new float[] {-0.9f, -1.2f},
                new float[] {-1.0f, -1.0f},
                new float[] {-1.0f, -1.0f},
                new float[] {1.0f, -1.0f},
                0.2,
                0.2,
                0.04,
                KlEstimator.K3).unwrap();
        assertTrue(Double.isFinite(grpoEx.summary().totalLoss()));
        assertEquals(2, grpoEx.grads().length);

        LossAndGrads sft = Rl.sftMaskedCeLoss(
                new float[] {-0.5f, -1.5f, -2.0f}, new byte[] {0, 1, 1}).unwrap();
        assertEquals(1.75, sft.loss(), 1e-5);
        assertEquals(0.0f, sft.grads()[0], 1e-6f);

        PreferenceLossResult dpo = Rl.dpoLoss(
                new float[] {-1.0f, -0.8f},
                new float[] {-2.0f, -1.8f},
                new float[] {-1.2f, -1.0f},
                new float[] {-1.9f, -1.7f},
                0.1,
                DpoLossKind.SIGMOID,
                0.0,
                0.5).unwrap();
        assertTrue(Double.isFinite(dpo.summary().loss()));
        assertEquals(2, dpo.chosenGrads().length);

        LossAndGrads kto = Rl.ktoLoss(
                new float[] {-0.9f, -1.8f},
                new float[] {-1.1f, -1.5f},
                new byte[] {1, 0},
                0.1,
                1.0,
                1.0).unwrap();
        assertTrue(Double.isFinite(kto.loss()));

        PreferenceLossResult orpo = Rl.orpoLoss(
                new float[] {-0.5f, -0.4f}, new float[] {-1.5f, -1.6f}, 0.1).unwrap();
        assertTrue(Double.isFinite(orpo.summary().loss()));

        PreferenceLossResult bt = Rl.bradleyTerryRewardLoss(
                new float[] {2.0f, 1.5f}, new float[] {0.5f, 0.2f}, 0.0).unwrap();
        assertEquals(1.0, bt.summary().accuracy(), 1e-6);

        OpdLossResult opd = Rl.opdDivergenceLossEx(
                new float[] {-0.8f, -1.2f},
                new float[] {-1.0f, -1.0f},
                new float[] {1.0f, 1.0f},
                OpdDivergenceKind.JSD,
                0.5,
                0.1).unwrap();
        assertTrue(Double.isFinite(opd.summary().loss()));
        assertEquals(2, opd.grads().length);

        float[] hybridAdv = Rl.opdHybridAdvantage(
                new float[] {-0.8f, -1.2f}, new float[] {-1.0f, -1.0f}, 1.0f, 0.5, 0.5).unwrap();
        assertEquals(2, hybridAdv.length);
    }

    @Test
    void rlDmdDiffusionAudioControlDreamerAndCatalogWorkLive() {
        LossAndGrads dmdGrad = Rl.dmdScoreMatchingGrad(
                new float[] {0.5f, -0.5f},
                new float[] {0.4f, -0.4f},
                new float[] {0.6f, -0.6f},
                1.0,
                true).unwrap();
        assertTrue(Double.isFinite(dmdGrad.loss()));
        assertEquals(2, dmdGrad.grads().length);

        assertTrue(Rl.fakeScoreDenoisingLoss(
                new float[] {0.2f, 0.3f}, new float[] {0.1f, 0.5f}, 1.0).unwrap() >= 0.0);
        assertTrue(Double.isFinite(Rl.dmd2GanCriticLoss(
                new float[] {1.2f, 0.8f}, new float[] {-0.5f, -1.0f}).unwrap()));
        assertTrue(Double.isFinite(Rl.dmd2GanGeneratorLoss(new float[] {0.2f, 0.5f}).unwrap()));
        assertTrue(Rl.dmdRegressionAnchorLoss(
                new float[] {0.5f, 0.2f}, new float[] {0.4f, 0.3f}, 1.0).unwrap().loss() >= 0.0);
        assertTrue(Rl.scmConsistencyLoss(
                new float[] {0.5f, 0.2f}, new float[] {0.4f, 0.3f}, 0.03, 1.0).unwrap().loss() >= 0.0);

        PolicyLossResult ddpo = Rl.ddpoFlowGrpoLoss(
                new float[] {-0.5f, -0.6f},
                new float[] {-0.55f, -0.55f},
                new float[] {-0.6f, -0.6f},
                new float[] {1.0f, 1.0f},
                1.0f,
                0.2,
                0.2,
                0.05,
                KlEstimator.K3).unwrap();
        assertTrue(Double.isFinite(ddpo.summary().totalLoss()));

        DiffusionDpoResult diffDpo = Rl.diffusionDpoLoss(
                new float[] {0.1f, 0.2f},
                new float[] {0.1f, 0.2f},
                new float[] {0.3f, 0.4f},
                new float[] {0.5f, 0.6f},
                new float[] {0.1f, 0.2f},
                new float[] {0.2f, 0.3f},
                100.0).unwrap();
        assertTrue(Double.isFinite(diffDpo.summary().loss()));
        assertEquals(2, diffDpo.winnerGrads().length);

        LossAndGrads refl = Rl.reflDirectRewardLoss(
                0.8f, 1.0, new float[] {0.2f, 0.3f}, new float[] {0.1f, 0.2f}, 0.1).unwrap();
        assertTrue(Double.isFinite(refl.loss()));

        double videoLoss = Rl.videoTemporalConsistencyLoss(
                new float[] {1.0f, 0.0f, 1.2f, 0.1f, 1.5f, 0.2f}, 3L, 2L, 1.0, 0.5).unwrap();
        assertTrue(videoLoss >= 0.0);

        PolicyLossResult rvq = Rl.rvqMultiCodebookGrpoLoss(
                new float[] {-0.5f, -0.6f},
                new float[] {-0.5f, -0.6f},
                new float[] {-0.5f, -0.6f},
                new float[][] {{-0.4f, -0.5f}, {-0.7f}},
                new float[][] {{-0.4f, -0.5f}, {-0.7f}},
                new float[][] {{-0.4f, -0.5f}, {-0.7f}},
                1.0,
                new double[] {0.5, 0.5},
                1.0f,
                0.2,
                0.2,
                0.05,
                KlEstimator.K3).unwrap();
        assertTrue(Double.isFinite(rvq.summary().totalLoss()));
        assertEquals(5, rvq.grads().length);

        double alignLoss = Rl.audioTextAlignmentLoss(
                new AlignmentSpan[] {new AlignmentSpan(0L, 4L, 0L, 12L)}, 2.0, 5.0).unwrap();
        assertEquals(0.0, alignLoss, 1e-12);

        LossAndTdErrors sacCritic = Rl.sacCriticLoss(
                new float[] {1.0f, 2.0f}, new float[] {1.5f, 1.5f}, new float[] {1.0f, 1.0f}).unwrap();
        assertTrue(sacCritic.loss() > 0.0);
        assertEquals(2, sacCritic.tdErrors().length);

        assertTrue(Double.isFinite(Rl.sacActorLoss(
                new float[] {-0.5f, -0.7f}, new float[] {1.0f, 2.0f}, 0.2).unwrap()));

        SacAlphaSummary sacAlpha = Rl.sacAlphaLoss(
                Math.log(0.2), new float[] {-0.5f, -0.7f}, -1.0).unwrap();
        assertTrue(Double.isFinite(sacAlpha.loss()));

        assertEquals(-1.5, Rl.td3ActorLoss(new float[] {1.0f, 2.0f}).unwrap(), 1e-5);

        LossAndTdErrors ddqn = Rl.doubleDqnHuberLoss(
                new float[] {1.0f, 2.0f}, new float[] {1.5f, 3.0f}, new float[] {1.0f, 1.0f}, 1.0).unwrap();
        assertTrue(ddqn.loss() > 0.0);

        assertTrue(Double.isFinite(Rl.cqlConservativePenalty(
                new float[] {1.0f, 2.0f, 0.5f, 1.5f}, 2L, 2L, new float[] {1.5f, 1.0f}, 1.0).unwrap()));
        assertTrue(Rl.iqlExpectileLoss(
                new float[] {2.0f, 1.0f}, new float[] {1.0f, 1.5f}, 0.7).unwrap() > 0.0);

        float[] dreamRet = Rl.dreamerLambdaReturns(
                new float[] {1.0f, 2.0f}, new float[] {0.5f, 0.8f}, new float[] {1.0f, 0.0f}, 0.99, 0.95).unwrap();
        assertEquals(2, dreamRet.length);

        assertTrue(Rl.worldDynamicsKlLoss(
                new float[] {-0.2f, -1.6f}, new float[] {-0.7f, -0.7f}, 0.1).unwrap() >= 0.0);

        double sl = Rl.symlog(10.0);
        assertEquals(10.0, Rl.symexp(sl), 1e-9);

        RlCatalog cat = Rl.catalog().unwrap();
        assertEquals(141, cat.rlPubUseSymbolCount());
        assertTrue(cat.lossKernelCount() > 0);
        assertTrue(cat.trainerFamilyCount() > 0);
    }

    @Test
    void rlReplayBuffersAndNonCallbackAdaptersWorkLive() {
        try (UniformReplayBuffer urb = UniformReplayBuffer.create(16L, 7L).unwrap()) {
            assertEquals(16L, urb.capacity().unwrap());
            urb.push(new float[] {1.0f, 2.0f}, new float[] {0.5f}, 1.5f,
                    new float[] {1.1f, 2.1f}, false, false, -0.2f, 0.9f).unwrap();
            urb.push(new float[] {3.0f, 4.0f}, new float[] {-0.5f}, 2.5f,
                    new float[] {3.1f, 4.1f}, true, false, -0.3f, 1.1f).unwrap();
            assertEquals(2L, urb.len().unwrap());

            try (ReplayBatch batch = urb.sample(2L).unwrap()) {
                assertEquals(2L, batch.len().unwrap());
                ReplayTransitionInfo info = batch.itemInfo(0L).unwrap();
                assertEquals(2, info.obsLen());
                assertEquals(1, info.actionLen());
                assertEquals(2, info.nextObsLen());
                assertEquals(2, batch.copyObs(0L, info.obsLen()).unwrap().length);
                assertEquals(1, batch.copyAction(0L, info.actionLen()).unwrap().length);
                assertEquals(2, batch.copyNextObs(0L, info.nextObsLen()).unwrap().length);
            }
        }

        try (PrioritizedReplayBuffer per = PrioritizedReplayBuffer.create(16L, 0.6, 0.4, 9L).unwrap()) {
            assertEquals(16L, per.capacity().unwrap());
            per.setBeta(0.5).unwrap();
            per.push(new float[] {0.1f, 0.2f}, new float[] {0.3f}, 1.0f,
                    new float[] {0.4f, 0.5f}, false, false, -0.1f, 0.5f).unwrap();
            per.push(new float[] {0.6f, 0.7f}, new float[] {0.8f}, 2.0f,
                    new float[] {0.9f, 1.0f}, true, false, -0.2f, 0.8f).unwrap();
            assertEquals(2L, per.len().unwrap());
            try (ReplayBatch batch = per.sample(2L).unwrap()) {
                ReplayTransitionInfo i0 = batch.itemInfo(0L).unwrap();
                ReplayTransitionInfo i1 = batch.itemInfo(1L).unwrap();
                per.updatePriorities(new long[] {i0.index(), i1.index()}, new float[] {0.5f, 1.2f}).unwrap();
            }
        }

        try (GrpoNormalizer norm = GrpoNormalizer.create(true, 1e-8).unwrap();
             RlooEstimator rloo = RlooEstimator.create().unwrap();
             GaeEstimator gae = GaeEstimator.create(0.99, 0.95, false).unwrap();
             NoOpWeightSync sync = NoOpWeightSync.create().unwrap();
             CachedRefPolicy cache = CachedRefPolicy.create().unwrap()) {
            float[] a1 = norm.compute(new long[] {1L, 1L}, new float[] {1.0f, 3.0f}).unwrap();
            assertEquals(2, a1.length);
            float[] a2 = rloo.compute(new long[] {1L, 1L}, new float[] {1.0f, 3.0f}).unwrap();
            assertEquals(-2.0f, a2[0], 1e-5f);
            GaeResult g = gae.compute(
                    new float[] {1.0f, 2.0f}, new float[] {0.5f, 0.6f}, new byte[] {0, 1}, 0.0f).unwrap();
            assertEquals(2, g.advantages().length);

            WeightSyncReceipt rec = sync.sync(3L, List.of("layer.0", "layer.1")).unwrap();
            assertEquals(3L, rec.generation());
            assertEquals(2L, rec.syncedTensors());
            assertFalse(rec.backendTag().isEmpty());

            cache.insertTokenSample(
                    100L,
                    1L,
                    new int[] {1, 2},
                    new int[] {3, 4},
                    new float[] {-0.5f, -0.6f},
                    new float[] {-0.55f, -0.65f}).unwrap();
            assertEquals(1L, cache.len().unwrap());
            assertArrayEquals(new float[] {-0.55f, -0.65f}, cache.lookup(100L).unwrap(), 1e-6f);
        }
    }

    // =========================================================================
    // 4. Live Panama Upcall Adapters (`CompositeReward`, `SyncVecEnv`)
    // =========================================================================

    @Test
    void liveCompositeRewardAndSyncVecEnvUpcallsAndDeterministicDropWork() {
        AtomicInteger rewardDrops = new AtomicInteger(0);
        try (CompositeReward cr = CompositeReward.create().unwrap()) {
            cr.addFn(
                    "length_bonus",
                    0.5f,
                    (sid, gid, prompt, resp, oldLp) -> (float) resp.length,
                    rewardDrops::incrementAndGet).unwrap();
            cr.addFn(
                    "const_bonus",
                    1.0f,
                    (sid, gid, prompt, resp, oldLp) -> 2.0f,
                    rewardDrops::incrementAndGet).unwrap();
            assertEquals(2L, cr.len().unwrap());

            float[] scores = cr.scoreTokens(List.of(
                    new TokenRolloutInput(1L, 10L, new int[] {1, 2}, new int[] {3, 4, 5, 6},
                            new float[] {-0.1f, -0.2f, -0.3f, -0.4f}),
                    new TokenRolloutInput(2L, 10L, new int[] {1}, new int[] {7, 8},
                            null))).unwrap();
            assertEquals(2, scores.length);
            assertEquals(4.0f, scores[0], 1e-5f);
            assertEquals(3.0f, scores[1], 1e-5f);
            assertEquals(0, rewardDrops.get());
        }
        assertEquals(2, rewardDrops.get());

        AtomicInteger envDrops = new AtomicInteger(0);
        try (SyncVecEnv env = SyncVecEnv.create(
                2,
                3,
                1,
                (envIdx, seed, obsDim) -> new float[] {envIdx + 1.0f, seed == null ? 0f : (float) (seed % 10L), 0.5f},
                (envIdx, action, obsDim) -> new EnvStepOutput(
                        new float[] {action[0], envIdx * 2.0f, 1.0f},
                        action[0] + envIdx,
                        envIdx == 1,
                        false),
                envDrops::incrementAndGet).unwrap()) {
            assertEquals(2L, env.numEnvs().unwrap());
            assertEquals(3L, env.obsDim().unwrap());
            assertEquals(1L, env.actionDim().unwrap());

            float[] obs0 = env.resetAll(42L).unwrap();
            assertEquals(6, obs0.length);
            assertEquals(1.0f, obs0[0], 1e-6f);
            assertEquals(2.0f, obs0[1], 1e-6f);

            VecEnvStepResult stepped = env.stepAll(new float[] {0.5f, 1.5f}).unwrap();
            assertEquals(6, stepped.obsFlat().length);
            assertEquals(2, stepped.steps().length);
            assertEquals(0.5f, stepped.steps()[0].reward(), 1e-5f);
            assertFalse(stepped.steps()[0].done());
            assertEquals(2.5f, stepped.steps()[1].reward(), 1e-5f);
            assertTrue(stepped.steps()[1].episodeDone());
            assertEquals(0, envDrops.get());
        }
        assertEquals(1, envDrops.get());
    }

    // =========================================================================
    // 5. All 6 Live Callback-Bridged RL Trainers + Deterministic Close/Drop
    // =========================================================================

    @Test
    void allSixCallbackBridgedTrainersStepAndCloseDeterministically() {
        List<RolloutPrompt> prompts = List.of(
                new RolloutPrompt(1L, new int[] {10, 11}),
                new RolloutPrompt(2L, new int[] {20, 21, 22}));

        // 1. GrpoTrainer
        AtomicInteger grpoDrops = new AtomicInteger(0);
        AtomicInteger grpoSteps = new AtomicInteger(0);
        GrpoConfig grpoCfg = new GrpoConfig(
                1e-3, 1.0, 0.2, 0.2, 0.04, 2, 1,
                KlEstimator.K3, GrpoAdvantageKind.STANDARD, 32, 1, false);
        GrpoTrainer grpoRef;
        try (GrpoTrainer trainer = GrpoTrainer.create(
                grpoCfg,
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, -0.4f - 0.01f * (sid % 3)),
                (grads, lr, maxNorm, gen) -> {
                    grpoSteps.incrementAndGet();
                    return new ApplyStepOutput(l2Norm(grads), gen + 1L);
                },
                (pid, p, memberIdx, maxLen) -> new RolloutSampleOutput(
                        new int[] {100 + memberIdx, 101 + memberIdx, 102},
                        new float[] {-0.5f, -0.6f, -0.7f},
                        new float[] {-0.55f, -0.65f, -0.75f},
                        null),
                (sid, gid, p, r, oldLp) -> (sid % 2 == 0) ? 1.0f : 0.2f,
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, -0.5f),
                grpoDrops::incrementAndGet).unwrap()) {
            grpoRef = trainer;
            assertTrue(trainer.isValid());
            RlStepSummary s = trainer.step(prompts).unwrap();
            assertEquals(1L, s.step());
            assertTrue(Double.isFinite(s.loss()));
            assertTrue(grpoSteps.get() >= 1);
            assertEquals(0, grpoDrops.get());
        }
        assertFalse(grpoRef.isValid());
        assertEquals(1, grpoDrops.get());
        // Verify idempotent double-close does not double-free or re-invoke drop_fn
        grpoRef.close();
        assertEquals(1, grpoDrops.get());

        // 2. PpoTrainer
        AtomicInteger ppoDrops = new AtomicInteger(0);
        PpoConfig ppoCfg = new PpoConfig(
                1e-3, 1.0, 0.99, 0.95, 0.2, 0.5, 0.01, 0.02, 1,
                KlEstimator.K3, 32, 1, false);
        try (PpoTrainer trainer = PpoTrainer.create(
                ppoCfg,
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, -0.45f),
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, 0.3f),
                (grads, lr, maxNorm, gen) -> new ApplyStepOutput(l2Norm(grads), gen + 1L),
                (pid, p, memberIdx, maxLen) -> new RolloutSampleOutput(
                        new int[] {200, 201, 202},
                        new float[] {-0.5f, -0.55f, -0.6f},
                        new float[] {-0.52f, -0.57f, -0.62f},
                        new float[] {0.2f, 0.25f, 0.3f}),
                (sid, gid, p, r, oldLp) -> 1.0f,
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, -0.52f),
                ppoDrops::incrementAndGet).unwrap()) {
            RlStepSummary s = trainer.step(prompts).unwrap();
            assertEquals(1L, s.step());
            assertTrue(Double.isFinite(s.loss()));
            assertEquals(0, ppoDrops.get());
        }
        assertEquals(1, ppoDrops.get());

        // 3. DpoTrainer (both preference-pair step and KTO step)
        AtomicInteger dpoDrops = new AtomicInteger(0);
        DpoConfig dpoCfg = new DpoConfig(
                1e-3, 1.0, 0.1, 0.0, 0.5, 0.1, 1.0, 1.0,
                PreferenceAlgorithm.DPO_SIGMOID, false, false);
        List<PreferencePair> pairs = List.of(
                new PreferencePair(
                        1L,
                        new int[] {1, 2},
                        new int[] {10, 11},
                        new float[] {-0.4f, -0.5f},
                        new int[] {20, 21},
                        new float[] {-1.2f, -1.3f}));
        try (DpoTrainer trainer = DpoTrainer.create(
                dpoCfg,
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, r[0] < 15 ? -0.3f : -1.5f),
                (grads, lr, maxNorm, gen) -> new ApplyStepOutput(l2Norm(grads), gen + 1L),
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, -0.8f),
                dpoDrops::incrementAndGet).unwrap()) {
            RlStepSummary s = trainer.step(pairs).unwrap();
            assertEquals(1L, s.step());
            assertTrue(Double.isFinite(s.loss()));
            assertEquals(0, dpoDrops.get());
        }
        assertEquals(1, dpoDrops.get());

        AtomicInteger ktoDrops = new AtomicInteger(0);
        DpoConfig ktoCfg = new DpoConfig(
                1e-3, 1.0, 0.1, 0.0, 0.5, 0.1, 1.0, 1.0,
                PreferenceAlgorithm.KTO, false, false);
        List<KtoSample> ktoBatch = List.of(
                new KtoSample(1L, new int[] {1, 2}, new int[] {10, 11}, new float[] {-0.5f, -0.6f}, true),
                new KtoSample(2L, new int[] {3, 4}, new int[] {20, 21}, new float[] {-0.8f, -0.9f}, false));
        try (DpoTrainer trainer = DpoTrainer.create(
                ktoCfg,
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, -0.4f),
                (grads, lr, maxNorm, gen) -> new ApplyStepOutput(l2Norm(grads), gen + 1L),
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, -0.7f),
                ktoDrops::incrementAndGet).unwrap()) {
            RlStepSummary s = trainer.ktoStep(ktoBatch).unwrap();
            assertEquals(1L, s.step());
            assertTrue(Double.isFinite(s.loss()));
            assertEquals(0, ktoDrops.get());
        }
        assertEquals(1, ktoDrops.get());

        // 4. SftTrainer
        AtomicInteger sftDrops = new AtomicInteger(0);
        SftConfig sftCfg = new SftConfig(1e-3, 1.0, true);
        List<SftSample> sftBatch = List.of(
                new SftSample(new int[] {1, 2, 3}, new int[] {2, 3, 4}, new byte[] {0, 1, 1}));
        try (SftTrainer trainer = SftTrainer.create(
                sftCfg,
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, -0.6f),
                (grads, lr, maxNorm, gen) -> new ApplyStepOutput(l2Norm(grads), gen + 1L),
                sftDrops::incrementAndGet).unwrap()) {
            RlStepSummary s = trainer.step(sftBatch).unwrap();
            assertEquals(1L, s.step());
            assertTrue(Double.isFinite(s.loss()));
            assertEquals(0, sftDrops.get());
        }
        assertEquals(1, sftDrops.get());

        // 5. OpdTrainer
        AtomicInteger opdDrops = new AtomicInteger(0);
        OpdConfig opdCfg = new OpdConfig(
                1e-3, 1.0, 0.7, 0.3, 0.2, 0.5, 0.1, 2,
                OpdDivergenceKind.REVERSE_KL, 32, 1);
        try (OpdTrainer trainer = OpdTrainer.create(
                opdCfg,
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, -0.5f),
                (grads, lr, maxNorm, gen) -> new ApplyStepOutput(l2Norm(grads), gen + 1L),
                (pid, p, memberIdx, maxLen) -> new RolloutSampleOutput(
                        new int[] {300 + memberIdx, 301 + memberIdx},
                        new float[] {-0.55f, -0.65f},
                        null,
                        null),
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, -0.4f),
                (sid, gid, p, r, oldLp) -> (sid % 2 == 0) ? 1.0f : 0.1f,
                opdDrops::incrementAndGet).unwrap()) {
            RlStepSummary s = trainer.step(prompts).unwrap();
            assertEquals(1L, s.step());
            assertTrue(Double.isFinite(s.loss()));
            assertEquals(0, opdDrops.get());
        }
        assertEquals(1, opdDrops.get());

        // 6. RewardTrainer
        AtomicInteger rewardTrainerDrops = new AtomicInteger(0);
        RewardConfig rewardCfg = new RewardConfig(1e-3, 1.0, 0.1);
        try (RewardTrainer trainer = RewardTrainer.create(
                rewardCfg,
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, -0.5f),
                (sid, gid, p, r, oldLp, targetLen) -> constantVec(targetLen, r[0] < 15 ? 1.2f : 0.2f),
                (grads, lr, maxNorm, gen) -> new ApplyStepOutput(l2Norm(grads), gen + 1L),
                rewardTrainerDrops::incrementAndGet).unwrap()) {
            RlStepSummary s = trainer.step(pairs).unwrap();
            assertEquals(1L, s.step());
            assertTrue(Double.isFinite(s.loss()));
            assertEquals(0, rewardTrainerDrops.get());
        }
        assertEquals(1, rewardTrainerDrops.get());

        // Failed constructor closes Arena immediately and does NOT fire drop_fn
        AtomicInteger failedDrops = new AtomicInteger(0);
        SynopResult<SftTrainer> bad = SftTrainer.create(
                new SftConfig(-1.0, 1.0, true),
                null,
                null,
                failedDrops::incrementAndGet);
        assertTrue(bad.isErr());
        assertEquals(0, failedDrops.get());
    }

    @Test
    void calibratedDecisionLossRlcdRewardAndMaskedSurrogatesWorkLive() {
        double[] logits = {0.6, 1.4, -0.3};
        double[] refLogits = {0.2, 0.5, 0.1};

        for (ProperScoringRule rule : ProperScoringRule.values()) {
            CalibratedDecisionLossOutput out = Rl.calibratedDecisionLoss(
                    logits, refLogits, 1L, rule, 0.2, 1.2).unwrap();
            assertEquals(1L, out.result().predictedClass());
            assertTrue(out.result().isCorrect());
            assertTrue(Double.isFinite(out.result().totalLoss()));
            assertTrue(out.result().klAnchor() > 0.0);
            assertEquals(3, out.probabilities().length);
            assertEquals(3, out.dLogits().length);

            double rew = Rl.rlcdReward(out.probabilities(), 1L, rule).unwrap();
            assertTrue(rew >= 0.0 && rew <= 1.0);
        }

        // Central finite-difference verification on analytical dLogits for HYBRID + KL
        CalibratedDecisionLossOutput hybrid = Rl.calibratedDecisionLoss(
                logits, refLogits, 1L, ProperScoringRule.HYBRID, 0.2, 1.2).unwrap();
        double eps = 1e-6;
        for (int i = 0; i < 3; i++) {
            double[] lp = logits.clone();
            double[] lm = logits.clone();
            lp[i] += eps;
            lm[i] -= eps;
            double lossP = Rl.calibratedDecisionLoss(
                    lp, refLogits, 1L, ProperScoringRule.HYBRID, 0.2, 1.2)
                    .unwrap().result().totalLoss();
            double lossM = Rl.calibratedDecisionLoss(
                    lm, refLogits, 1L, ProperScoringRule.HYBRID, 0.2, 1.2)
                    .unwrap().result().totalLoss();
            double fd = (lossP - lossM) / (2.0 * eps);
            assertEquals(fd, hybrid.dLogits()[i], 1e-7);
        }

        // Masked PPO, CISPO, GSPO
        float[] newLp = {-0.8f, -0.5f, -1.1f, -0.7f, -0.4f};
        float[] oldLp = {-0.9f, -0.6f, -1.0f, -0.8f, -0.5f};
        float[] adv = {1.0f, 0.5f, -0.5f, 1.2f, -0.3f};
        float[] mask = {0.0f, 1.0f, 1.0f, 0.0f, 1.0f};

        PolicyLossResult ppo = Rl.ppoClipLossMasked(newLp, oldLp, adv, mask, 0.2).unwrap();
        assertTrue(Double.isFinite(ppo.summary().totalLoss()));
        assertEquals(0.0f, ppo.grads()[0]);
        assertEquals(0.0f, ppo.grads()[3]);
        assertTrue(ppo.grads()[1] != 0.0f);

        PolicyLossResult cispo = Rl.cispoLossMasked(newLp, oldLp, adv, mask, 0.2, 0.28).unwrap();
        assertTrue(Double.isFinite(cispo.summary().totalLoss()));
        assertEquals(0.0f, cispo.grads()[0]);
        assertEquals(0.0f, cispo.grads()[3]);
        assertTrue(cispo.grads()[1] != 0.0f);

        long[] seqLens = {3L, 2L};
        PolicyLossResult gspo = Rl.gspoLossMasked(newLp, oldLp, adv, mask, seqLens, 0.2).unwrap();
        assertTrue(Double.isFinite(gspo.summary().totalLoss()));
        assertEquals(0.0f, gspo.grads()[0]);
        assertEquals(0.0f, gspo.grads()[3]);
    }

    @Test
    void depthDistillationStepLayoutGradientsAndSelfSpecWorkLive() {
        assertEquals(56L, NativeRl.DEPTH_DISTILLATION_RESULT_LAYOUT.byteSize());

        double[] s = {1.3, -0.5, 0.8, -0.9};
        double[] t = {0.6, 0.9, -0.4, -0.2};
        double[] a = {0.2, 0.1, 0.4, -0.3};

        // Identical student & teacher -> kl_loss == 0, self_spec_accept_prob == 1.0, top1 match == true
        DepthDistillationOutput idOut = Rl.distillDepthStep(
                s, s, null, -1L, 1, 2, 4, 1.5,
                DepthDistillationMode.LADDER,
                DepthDistillationDivergence.FORWARD_KL,
                1.0, 0.0, 0.0, false).unwrap();
        assertEquals(0.0, idOut.result().klLoss(), 1e-12);
        assertEquals(1.0, idOut.result().selfSpecAcceptProb(), 1e-12);
        assertTrue(idOut.result().teacherStudentTop1Match());
        assertEquals(1, idOut.result().studentDepth());
        assertEquals(2, idOut.result().teacherDepth());
        assertEquals(0, idOut.dStudentLogits().length);

        // Central finite-difference verification across all 4 divergences
        double eps = 1e-6;
        for (DepthDistillationDivergence div : DepthDistillationDivergence.values()) {
            DepthDistillationOutput out = Rl.distillDepthStep(
                    s, t, a, 2L, 2, 4, 4, 1.25,
                    DepthDistillationMode.TOP_TEACHER,
                    div, 1.0, 0.3, 0.2, true).unwrap();
            assertEquals(2, out.result().studentDepth());
            assertEquals(4, out.result().teacherDepth());
            assertFalse(out.result().teacherStudentTop1Match());
            assertTrue(out.result().selfSpecAcceptProb() > 0.0
                    && out.result().selfSpecAcceptProb() < 1.0);
            double expectedTotal = 1.0 * out.result().klLoss()
                    + 0.3 * out.result().ceLoss()
                    + 0.2 * out.result().anchorKlLoss();
            assertEquals(expectedTotal, out.result().totalLoss(), 1e-12);
            assertEquals(4, out.dStudentLogits().length);

            for (int k = 0; k < 4; k++) {
                double[] sp = s.clone();
                double[] sm = s.clone();
                sp[k] += eps;
                sm[k] -= eps;
                double lossP = Rl.distillDepthStep(
                        sp, t, a, 2L, 2, 4, 4, 1.25,
                        DepthDistillationMode.TOP_TEACHER, div, 1.0, 0.3, 0.2, false)
                        .unwrap().result().totalLoss();
                double lossM = Rl.distillDepthStep(
                        sm, t, a, 2L, 2, 4, 4, 1.25,
                        DepthDistillationMode.TOP_TEACHER, div, 1.0, 0.3, 0.2, false)
                        .unwrap().result().totalLoss();
                double fd = (lossP - lossM) / (2.0 * eps);
                assertEquals(fd, out.dStudentLogits()[k], 1e-6);
            }
        }

        // Validation guards
        assertTrue(Rl.distillDepthStep(
                s, t, null, -2L, 1, 2, 4, 1.0,
                DepthDistillationMode.LADDER, DepthDistillationDivergence.FORWARD_KL,
                1.0, 0.0, 0.0).isErr());
        assertTrue(Rl.distillDepthStep(
                new double[] {Double.NaN, 0.0, 1.0, -1.0}, t, null, -1L, 1, 2, 4, 1.0,
                DepthDistillationMode.LADDER, DepthDistillationDivergence.FORWARD_KL,
                1.0, 0.0, 0.0).isErr());
        assertTrue(Rl.distillDepthStep(
                null, t, null, -1L, 1, 2, 4, 1.0,
                DepthDistillationMode.LADDER, DepthDistillationDivergence.FORWARD_KL,
                1.0, 0.0, 0.0).isErr());
    }

    private static float[] constantVec(int len, float val) {
        float[] out = new float[len];
        for (int i = 0; i < len; i++) {
            out[i] = val;
        }
        return out;
    }

    private static double l2Norm(float[][] grads) {
        double sumSq = 0.0;
        for (float[] g : grads) {
            for (float v : g) {
                sumSq += (double) v * v;
            }
        }
        return Math.sqrt(sumSq);
    }
}
