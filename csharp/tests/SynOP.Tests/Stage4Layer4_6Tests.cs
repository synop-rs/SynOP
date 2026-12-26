using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using SynOP.Framework;
using SynOP.Model;
using SynOP.Native;
using SynOP.Rl;
using SynOP.Safety;
using SynOP.Serve;
using Xunit;

namespace SynOP.Tests
{
    public sealed class Stage4Layer4_6Tests
    {
        private const string TinyLlamaJson =
            "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":16,\"intermediate_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,\"max_position_embeddings\":32}";

        [Fact]
        public void All58Stage4PodSizesMatchC99StaticAsserts()
        {
            // Model (12 PODs)
            Assert.Equal(112, Unsafe.SizeOf<SynopModelHfConfigInfoNative>());
            Assert.Equal(208, Unsafe.SizeOf<SynopModelCardInfoNative>());
            Assert.Equal(120, Unsafe.SizeOf<SynopModelTopologyInfoNative>());
            Assert.Equal(152, Unsafe.SizeOf<SynopModelPrecisionScopeInfoNative>());
            Assert.Equal(104, Unsafe.SizeOf<SynopModelPrecisionPathInfoNative>());
            Assert.Equal(8, Unsafe.SizeOf<SynopModelQatStePolicyInfoNative>());
            Assert.Equal(84, Unsafe.SizeOf<SynopModelKvCachePrecisionInfoNative>());
            Assert.Equal(112, Unsafe.SizeOf<SynopModelModalitySpanHeaderInfoNative>());
            Assert.Equal(144, Unsafe.SizeOf<SynopModelEncoderProjectorBridgeInfoNative>());
            Assert.Equal(64, Unsafe.SizeOf<SynopModelWeightSourceInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopModelStateStampInfoNative>());
            Assert.Equal(48, Unsafe.SizeOf<SynopModelArchitectureCatalogNative>());

            // Serve (23 PODs)
            Assert.Equal(48, Unsafe.SizeOf<SynopServeSamplingParamsNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopServeSampledTokenInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopServeKvQuantDescInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopServePrefixMatchInfoNative>());
            Assert.Equal(56, Unsafe.SizeOf<SynopServePrefixCacheMetricsNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopServeKvRewindInfoNative>());
            Assert.Equal(48, Unsafe.SizeOf<SynopServeTokenBudgetPlannerNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopServeSubmittedIdsNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopServeStepPlanInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopServeDecodeBucketStatsNative>());
            Assert.Equal(48, Unsafe.SizeOf<SynopServeOffloadPrefetchStatsNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopServeStateSlotHandleNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopServePreemptionCandidateNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopServePreemptionActionNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopServeMinMaxUsNative>());
            Assert.Equal(80, Unsafe.SizeOf<SynopServeSloSnapshotNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopServeKvLayerTelemetryRecNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopServeDisaggConfigNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopServeCoalescedPageRunNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopServeWeightSwapReceiptNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopServeTokenStreamFrameNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopServeResponseInfoNative>());
            Assert.Equal(48, Unsafe.SizeOf<SynopServeCatalogInfoNative>());
            Assert.Equal(56, Unsafe.SizeOf<SynopServeCalibrationMetrics>());
            Assert.Equal(48, Unsafe.SizeOf<SynopServeDecisionSummary>());
            Assert.Equal(32, Unsafe.SizeOf<SynopServeEscalationResult>());

            // Framework (6 PODs)
            Assert.Equal(80, Unsafe.SizeOf<SynopTrainConfigInfoNative>());
            Assert.Equal(72, Unsafe.SizeOf<SynopMetricEntryNative>());
            Assert.Equal(160, Unsafe.SizeOf<SynopCheckpointMetaInfoNative>());
            Assert.Equal(40, Unsafe.SizeOf<SynopStepSummaryInfoNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopTrainRunSummaryInfoNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopFrameworkCatalogNative>());

            // RL (18 PODs)
            Assert.Equal(48, Unsafe.SizeOf<SynopRlPolicyLossSummaryNative>());
            Assert.Equal(40, Unsafe.SizeOf<SynopRlPreferenceLossSummaryNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopRlOpdLossSummaryNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopRlDiffusionDpoSummaryNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopRlSacAlphaSummaryNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopRlAlignmentSpanNative>());
            Assert.Equal(40, Unsafe.SizeOf<SynopRlReplayTransitionInfoNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopRlCatalogNative>());
            Assert.Equal(48, Unsafe.SizeOf<SynopRlWeightSyncReceiptNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopRlEnvStepInfoNative>());
            Assert.Equal(64, Unsafe.SizeOf<SynopRlStepSummaryNative>());
            Assert.Equal(72, Unsafe.SizeOf<SynopRlGrpoConfigNative>());
            Assert.Equal(88, Unsafe.SizeOf<SynopRlPpoConfigNative>());
            Assert.Equal(72, Unsafe.SizeOf<SynopRlDpoConfigNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopRlSftConfigNative>());
            Assert.Equal(72, Unsafe.SizeOf<SynopRlOpdConfigNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopRlRewardConfigNative>());
            Assert.Equal(80, Unsafe.SizeOf<SynopRlCalibratedLossResult>());
            Assert.Equal(56, Unsafe.SizeOf<SynopDepthDistillationResult>());
        }

        [Fact]
        public void Layer4ModelAndLayer5ServeRuntimeEndToEnd()
        {
            ModelArchitectureCatalog mcat = ModelOps.ArchitectureCatalog().Unwrap();
            Assert.Equal(138u, mcat.ExportedSymbolCount);
            Assert.True(mcat.BuiltinRecipeCount >= 31u);

            using ArchitectureRegistry reg = ArchitectureRegistry.WithBuiltins().Unwrap();
            Assert.True(reg.SupportsModelType("llama").Unwrap());
            using BuiltArchitecture built = reg.BuildFromJson(TinyLlamaJson, 42UL).Unwrap();
            using WeightBank wb = built.CreateWeightBank().Unwrap();
            wb.VerifyComplete().Unwrap();
            using PrecisionMapManager pm = built.PrecisionManager("mixed_bf16").Unwrap();
            using ModelStateContainer st = built.StateContainer().Unwrap();
            using ModelStateContainer forked = st.ForkBranch(false).Unwrap();
            Assert.True(forked.IsValid);

            using Tokenizer tok = Tokenizer.WordPiece(
                new[] { "[UNK]", "hello", "world", "syn", "##op" },
                new uint[] { 0u, 1u, 2u, 3u, 4u }).Unwrap();
            uint[] ids = tok.Encode("hello synop", false).Unwrap();
            Assert.Equal(new uint[] { 1u, 3u, 4u }, ids);
            Assert.True(ModelOps.ModalityRequiresFp32Coords("point_cloud").Unwrap());

            // Layer 5 Serve
            Assert.Equal(122u, ServeRuntime.Catalog().Unwrap().PubUseSymbolCount);
            SamplingParams sparams = ServeRuntime.SamplingParamsGreedy(8u).Unwrap();
            using StatelessTokenSampler sampler = StatelessTokenSampler.Create(42UL).Unwrap();
            SampledTokenInfo tokOut = sampler.SampleStep(new float[] { -1f, 0.5f, 3.2f, 1f }, sparams).Unwrap();
            Assert.Equal(2u, tokOut.TokenId);

            using ContinuousBatchScheduler sched = ContinuousBatchScheduler.Create().Unwrap();
            using ServingRuntimeBundle bundle = ServingRuntimeBundle.FromHfJson(TinyLlamaJson, 42UL).Unwrap();
            using PipelineRegistry preg = PipelineRegistry.Create().Unwrap();
            Assert.True(sched.IsValid && bundle.IsValid && preg.IsValid);
        }

        [Fact]
        public void Layer6FrameworkAndUniversalRlWithIl2CppAotTrainersAndVecEnv()
        {
            Assert.Equal(17u, FrameworkOps.RuntimeCatalog().Unwrap().PubUseSymbolCount);

            using GradAccumController ga = GradAccumController.Create(4).Unwrap();
            Assert.False(ga.RecordMicroStep().Unwrap());
            Assert.False(ga.RecordMicroStep().Unwrap());
            Assert.False(ga.RecordMicroStep().Unwrap());
            Assert.True(ga.RecordMicroStep().Unwrap());

            float[] gArr = new float[] { 3f, 4f };
            double preNorm = FrameworkOps.ClipGradNormL2(gArr, 2.5).Unwrap();
            Assert.InRange(Math.Abs(preNorm - 5.0), 0.0, 1e-4);
            Assert.Equal(1.5f, gArr[0], 3);

            using MetricMap mm = MetricMap.Create().Unwrap();
            mm.Insert("loss", 0.25).Unwrap();
            Assert.Equal(0.25, mm.Get("loss").Unwrap()!.Value, 6);

            // RL catalog & losses
            Assert.Equal(141u, RlOps.Catalog().Unwrap().RlPubUseSymbolCount);
            float[] adv = RlOps.GrpoAdvantages(new ulong[] { 0, 0, 1, 1 }, new float[] { 1f, 3f, 2f, 2f }).Unwrap();
            Assert.True(adv[0] < 0f && adv[1] > 0f);

            using PrioritizedReplayBuffer per = PrioritizedReplayBuffer.Create(16).Unwrap();
            per.Push(new float[] { 0.1f, 0.2f }, new float[] { 1f }, 1f, new float[] { 0.3f, 0.4f }, false, false, 1f).Unwrap();
            per.Push(new float[] { 0.2f, 0.3f }, new float[] { 0f }, 0.5f, new float[] { 0.4f, 0.5f }, true, false, 2f).Unwrap();
            using ReplayBatch batch = per.Sample(2).Unwrap();
            Assert.Equal((nuint)2, batch.Len().Unwrap());

            // Live IL2CPP AOT static-trampoline CompositeReward
            using CompositeReward comp = CompositeReward.Create().Unwrap();
            comp.Add("len", 1.0f, sample => SynopResult<float>.Ok(sample.ResponseIds.Length * 0.5f)).Unwrap();
            float[] scores = comp.Score(new[]
            {
                new TokenRolloutSample(10UL, 0UL, new uint[] { 1u, 2u }, new uint[] { 3u, 4u }, new float[] { -0.5f, -0.6f }),
            }).Unwrap();
            Assert.Single(scores);
            Assert.InRange(Math.Abs(scores[0] - 1.0f), 0f, 1e-4f);

            // Live IL2CPP AOT static-trampoline SyncVecEnv (2 Unity-style envs, obsDim=2, actDim=1)
            using SyncVecEnv vecEnv = SyncVecEnv.Create(
                2,
                2,
                1,
                (nuint envIdx, ulong? seed, Span<float> obs) =>
                {
                    obs[0] = (float)envIdx;
                    obs[1] = 0.0f;
                    return SynopUnitResult.Ok();
                },
                (nuint envIdx, ReadOnlySpan<float> act, Span<float> nextObs) =>
                {
                    nextObs[0] = (float)envIdx + act[0];
                    nextObs[1] = 1.0f;
                    return SynopResult<EnvStepOutput>.Ok(new EnvStepOutput(act[0] * 2.0f, false, false));
                }).Unwrap();

            float[] initObs = vecEnv.ResetAll().Unwrap();
            Assert.Equal(4, initObs.Length);
            VecEnvStepResult stepRes = vecEnv.StepAll(new float[] { 1.0f, 2.0f }).Unwrap();
            Assert.Equal(2, stepRes.Steps.Length);
            Assert.Equal(2.0f, stepRes.Steps[0].Reward, 3);
            Assert.Equal(4.0f, stepRes.Steps[1].Reward, 3);

            // Live IL2CPP AOT static-trampoline GrpoTrainer + SftTrainer
            GrpoConfig gcfg = new GrpoConfig(groupSize: 2u);
            ulong wgen = 0;
            using GrpoTrainer grpoTrainer = GrpoTrainer.Create(
                gcfg,
                (SampleView s, Span<float> outLp) =>
                {
                    for (int i = 0; i < outLp.Length; i++) outLp[i] = -0.7f;
                    return SynopUnitResult.Ok();
                },
                (ApplyStepInput _) =>
                {
                    wgen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.25, wgen));
                },
                (ulong pid, ReadOnlySpan<uint> pIds, nuint gi) =>
                {
                    return SynopResult<RolloutSampleOutput>.Ok(new RolloutSampleOutput(
                        new uint[] { (uint)(20 + (int)gi), (uint)(21 + (int)gi) },
                        new float[] { -0.8f, -0.7f },
                        new float[] { -0.75f, -0.75f },
                        null));
                },
                (SampleView s) => SynopResult<float>.Ok(s.ResponseIds.Length > 0 ? (float)(s.ResponseIds[0] - 19u) : 0f)
            ).Unwrap();

            RlStepSummary gsum = grpoTrainer.Step(new[] { new RolloutPrompt(1UL, new uint[] { 10u, 11u }) }).Unwrap();
            Assert.True(double.IsFinite(gsum.Loss));
            Assert.Equal(1UL, wgen);

            using SftTrainer sftTrainer = SftTrainer.Create(
                SftConfig.Default,
                (SampleView s, Span<float> outLp) =>
                {
                    for (int i = 0; i < outLp.Length; i++) outLp[i] = -0.5f;
                    return SynopUnitResult.Ok();
                },
                (ApplyStepInput _) =>
                {
                    wgen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.1, wgen));
                }).Unwrap();

            RlStepSummary ssum = sftTrainer.Step(new[]
            {
                new SftSampleInput(new uint[] { 1u, 2u, 3u }, new uint[] { 2u, 3u, 4u }, new byte[] { 0, 1, 1 }),
            }).Unwrap();
            Assert.True(double.IsFinite(ssum.Loss));
            Assert.Equal(2UL, wgen);
        }

        [Fact]
        public void All15NewRlTrainerPodSizesMatchC99StaticAsserts()
        {
            Assert.Equal(40, Unsafe.SizeOf<SynopRlWorldModelUpdateStatsNative>());
            Assert.Equal(88, Unsafe.SizeOf<SynopRlEnvPpoConfigNative>());
            Assert.Equal(104, Unsafe.SizeOf<SynopRlSacConfigNative>());
            Assert.Equal(112, Unsafe.SizeOf<SynopRlDqnConfigNative>());
            Assert.Equal(96, Unsafe.SizeOf<SynopRlDreamerConfigNative>());
            Assert.Equal(80, Unsafe.SizeOf<SynopRlFlowGrpoConfigNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopRlDiffusionDpoConfigNative>());
            Assert.Equal(40, Unsafe.SizeOf<SynopRlReflConfigNative>());
            Assert.Equal(96, Unsafe.SizeOf<SynopRlVideoGrpoConfigNative>());
            Assert.Equal(48, Unsafe.SizeOf<SynopRlSelfForcingConfigNative>());
            Assert.Equal(176, Unsafe.SizeOf<SynopRlAudioLmGrpoConfigNative>());
            Assert.Equal(128, Unsafe.SizeOf<SynopRlAudioLmDpoConfigNative>());
            Assert.Equal(144, Unsafe.SizeOf<SynopRlAudioLmOpdConfigNative>());
            Assert.Equal(56, Unsafe.SizeOf<SynopRlDmdConfigNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopRlScmConfigNative>());

            // Verify C# 9.0 .Default properties initialize non-zero fields (not zeroed default struct).
            Assert.True(EnvPpoConfig.Default.LearningRate > 0.0);
            Assert.True(SacConfig.Default.LearningRate > 0.0);
            Assert.True(DqnConfig.Default.LearningRate > 0.0);
            Assert.True(DreamerConfig.Default.LearningRate > 0.0);
            Assert.True(FlowGrpoConfig.Default.LearningRate > 0.0);
            Assert.True(DiffusionDpoConfig.Default.LearningRate > 0.0);
            Assert.True(ReflConfig.Default.LearningRate > 0.0);
            Assert.True(VideoGrpoConfig.Default.LearningRate > 0.0);
            Assert.True(SelfForcingConfig.Default.LearningRate > 0.0);
            Assert.True(AudioLmGrpoConfig.Default.LearningRate > 0.0);
            Assert.True(AudioLmDpoConfig.Default.LearningRate > 0.0);
            Assert.True(AudioLmOpdConfig.Default.LearningRate > 0.0);
            Assert.True(DmdConfig.Default.LearningRate > 0.0);
            Assert.True(ScmConfig.Default.LearningRate > 0.0);
        }

        [Fact]
        public void ControlAndWorldRlTrainersEndToEnd()
        {
            // 1. EnvPpoTrainer
            ulong ppoGen = 0;
            EnvPpoConfig ppoCfg = new EnvPpoConfig(
                learningRate: 3e-4,
                numEnvs: 2u,
                obsDim: 4u,
                actionDim: 2u,
                rolloutSteps: 4u,
                ppoEpochs: 2u);
            using (EnvPpoTrainer envPpo = EnvPpoTrainer.Create(
                ppoCfg,
                (ReadOnlySpan<float> obs, Span<float> outAct) =>
                {
                    for (int i = 0; i < outAct.Length; i++) outAct[i] = 0.1f * (i + 1);
                    return SynopResult<ControlActResult>.Ok(new ControlActResult(-0.5f, 0.25f));
                },
                (ReadOnlySpan<float> obs) => SynopResult<float>.Ok(0.25f),
                (ReadOnlySpan<float> obs, ReadOnlySpan<float> act) =>
                    SynopResult<ControlEvalResult>.Ok(new ControlEvalResult(-0.48f, 0.3f, 0.1f)),
                (ControlUpdateInput inp) =>
                {
                    ppoGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.15, ppoGen));
                },
                (nuint envIdx, ulong? seed, Span<float> outObs) =>
                {
                    for (int i = 0; i < outObs.Length; i++) outObs[i] = 0.05f * ((int)envIdx + i);
                    return SynopUnitResult.Ok();
                },
                (nuint envIdx, ReadOnlySpan<float> act, Span<float> outObs) =>
                {
                    for (int i = 0; i < outObs.Length; i++) outObs[i] = 0.1f * (i + 1);
                    return SynopResult<EnvStepOutput>.Ok(new EnvStepOutput(1.0f, false, false));
                }).Unwrap())
            {
                RlStepSummary s1 = envPpo.Step().Unwrap();
                RlStepSummary s2 = envPpo.Step().Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.True(ppoGen >= 2UL);
                envPpo.Dispose();
                Assert.False(envPpo.IsValid);
            }

            // 2. SacTrainer
            ulong sacGen = 0;
            int sacSoftUpdates = 0;
            SacConfig sacCfg = new SacConfig(
                learningRate: 3e-4,
                obsDim: 4u,
                actionDim: 2u,
                batchSize: 4u,
                learningStarts: 4u,
                replayCapacity: 64u);
            using (SacTrainer sac = SacTrainer.Create(
                sacCfg,
                (ReadOnlySpan<float> obs, bool det, Span<float> outAct) =>
                {
                    for (int i = 0; i < outAct.Length; i++) outAct[i] = det ? 0.0f : 0.2f;
                    return SynopResult<float>.Ok(-0.6f);
                },
                (ReadOnlySpan<float> obs, ReadOnlySpan<float> act) =>
                    SynopResult<SacQPair>.Ok(new SacQPair(1.1f, 0.9f)),
                (ReadOnlySpan<float> obs, ReadOnlySpan<float> act) =>
                    SynopResult<SacQPair>.Ok(new SacQPair(1.0f, 0.85f)),
                (SacCriticsUpdateInput inp) =>
                {
                    sacGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.2, sacGen));
                },
                (ReadOnlySpan<float> obsFlat, nuint obsDim, double alpha, double lr) =>
                {
                    sacGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.1, sacGen));
                },
                (double tau) =>
                {
                    sacSoftUpdates++;
                    return SynopUnitResult.Ok();
                },
                (nuint envIdx, ulong? seed, Span<float> outObs) =>
                {
                    for (int i = 0; i < outObs.Length; i++) outObs[i] = 0.1f * i;
                    return SynopUnitResult.Ok();
                },
                (nuint envIdx, ReadOnlySpan<float> act, Span<float> outObs) =>
                {
                    for (int i = 0; i < outObs.Length; i++) outObs[i] = 0.2f * i;
                    return SynopResult<EnvStepOutput>.Ok(new EnvStepOutput(0.5f, false, false));
                }).Unwrap())
            {
                RlStepSummary s1 = sac.Step(4).Unwrap();
                RlStepSummary s2 = sac.Step(2).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.True(sacGen > 0UL && sacSoftUpdates > 0);
                sac.Dispose();
                Assert.False(sac.IsValid);
            }

            // 3. DqnTrainer
            ulong dqnGen = 0;
            int dqnSyncs = 0;
            DqnConfig dqnCfg = new DqnConfig(
                learningRate: 1e-3,
                obsDim: 4u,
                numActions: 3u,
                batchSize: 4u,
                learningStarts: 4u,
                targetUpdateEvery: 1u,
                replayCapacity: 64u);
            using (DqnTrainer dqn = DqnTrainer.Create(
                dqnCfg,
                (ReadOnlySpan<float> obs, Span<float> outQ) =>
                {
                    for (int i = 0; i < outQ.Length; i++) outQ[i] = 0.5f + 0.1f * i;
                    return SynopUnitResult.Ok();
                },
                (ReadOnlySpan<float> obs, Span<float> outQ) =>
                {
                    for (int i = 0; i < outQ.Length; i++) outQ[i] = 0.4f + 0.1f * i;
                    return SynopUnitResult.Ok();
                },
                (DqnUpdateInput inp) =>
                {
                    dqnGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.18, dqnGen));
                },
                (double tau) =>
                {
                    dqnSyncs++;
                    return SynopUnitResult.Ok();
                },
                (nuint envIdx, ulong? seed, Span<float> outObs) =>
                {
                    for (int i = 0; i < outObs.Length; i++) outObs[i] = 0.0f;
                    return SynopUnitResult.Ok();
                },
                (nuint envIdx, ReadOnlySpan<float> act, Span<float> outObs) =>
                {
                    for (int i = 0; i < outObs.Length; i++) outObs[i] = 0.25f;
                    return SynopResult<EnvStepOutput>.Ok(new EnvStepOutput(1.0f, false, false));
                }).Unwrap())
            {
                RlStepSummary s1 = dqn.Step(4).Unwrap();
                RlStepSummary s2 = dqn.Step(2).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.True(dqnGen > 0UL && dqnSyncs > 0);
                dqn.Dispose();
                Assert.False(dqn.IsValid);
            }

            // 4. DreamerTrainer
            ulong dreamerGen = 0;
            DreamerConfig drCfg = new DreamerConfig(
                learningRate: 3e-4,
                obsDim: 4u,
                actionDim: 2u,
                latentDim: 6u,
                batchSize: 4u,
                learningStarts: 4u,
                imaginationHorizon: 3u,
                replayCapacity: 64u);
            using (DreamerTrainer dreamer = DreamerTrainer.Create(
                drCfg,
                (WorldUpdateInput inp) => SynopResult<WorldModelUpdateStats>.Ok(
                    new WorldModelUpdateStats(0.1, 0.2, 0.05, 0.02, 0.3)),
                (WorldImagineViews views) =>
                {
                    views.OutLatentsFlat.Fill(0.1f);
                    views.OutActionsFlat.Fill(0.05f);
                    views.OutRewardsFlat.Fill(0.5f);
                    views.OutContinuesFlat.Fill(0.99f);
                    views.OutValuesFlat.Fill(0.4f);
                    views.OutLogProbsFlat.Fill(-0.5f);
                    return SynopUnitResult.Ok();
                },
                (WorldUpdateAcInput inp) =>
                {
                    dreamerGen++;
                    return SynopResult<WorldUpdateAcResult>.Ok(
                        new WorldUpdateAcResult(0.12, 0.08, 0.25, dreamerGen));
                },
                (ReadOnlySpan<float> obs, Span<float> outAct) =>
                {
                    outAct.Fill(0.1f);
                    return SynopResult<ControlActResult>.Ok(new ControlActResult(-0.4f, 0.2f));
                },
                (nuint envIdx, ulong? seed, Span<float> outObs) =>
                {
                    outObs.Fill(0.0f);
                    return SynopUnitResult.Ok();
                },
                (nuint envIdx, ReadOnlySpan<float> act, Span<float> outObs) =>
                {
                    outObs.Fill(0.1f);
                    return SynopResult<EnvStepOutput>.Ok(new EnvStepOutput(0.75f, false, false));
                }).Unwrap())
            {
                RlStepSummary s1 = dreamer.Step(4).Unwrap();
                RlStepSummary s2 = dreamer.Step(2).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.True(dreamerGen > 0UL);
                dreamer.Dispose();
                Assert.False(dreamer.IsValid);
            }
        }

        [Fact]
        public void DiffusionAndFlowRlTrainersEndToEnd()
        {
            // 5. FlowGrpoTrainer
            ulong fgGen = 0;
            FlowGrpoConfig fgCfg = new FlowGrpoConfig(
                learningRate: 1e-4,
                groupSize: 2u,
                maxSteps: 8u,
                maxSampleLen: 16u,
                useCachedRef: true);
            using (FlowGrpoTrainer flowGrpo = FlowGrpoTrainer.Create(
                fgCfg,
                (DenoisingSampleView sample, Span<float> outLp) =>
                {
                    for (int i = 0; i < outLp.Length; i++) outLp[i] = -0.6f;
                    return SynopUnitResult.Ok();
                },
                (ApplyStepInput inp) =>
                {
                    fgGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.12, fgGen));
                },
                (ulong pid, ReadOnlySpan<float> cond, nuint gi) =>
                {
                    return SynopResult<DenoisingRolloutOutput>.Ok(new DenoisingRolloutOutput(
                        new float[] { 1.0f, 0.5f, 0.1f },
                        new float[] { -0.7f, -0.65f, -0.6f },
                        new float[] { 0.1f * (float)(gi + 1), 0.2f, 0.3f, 0.4f },
                        new float[] { -0.68f, -0.64f, -0.59f }));
                },
                (ulong sid, ulong gid, ReadOnlySpan<float> sample, ReadOnlySpan<float> cond) =>
                    SynopResult<float>.Ok(sample.Length > 0 ? sample[0] * 10.0f : 0.0f)).Unwrap())
            {
                ConditioningPrompt[] prompts = new[]
                {
                    new ConditioningPrompt(1UL, new float[] { 0.2f, 0.4f }),
                };
                RlStepSummary s1 = flowGrpo.Step(prompts).Unwrap();
                RlStepSummary s2 = flowGrpo.Step(prompts).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.Equal(2UL, fgGen);
                flowGrpo.Dispose();
                Assert.False(flowGrpo.IsValid);
            }

            // 6. DiffusionDpoTrainer
            ulong ddpoGen = 0;
            using (DiffusionDpoTrainer diffDpo = DiffusionDpoTrainer.Create(
                DiffusionDpoConfig.Default,
                (DenoisingSampleView sample, Span<float> outPred) =>
                {
                    for (int i = 0; i < outPred.Length; i++) outPred[i] = 0.2f;
                    return SynopUnitResult.Ok();
                },
                (ApplyStepInput inp) =>
                {
                    ddpoGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.22, ddpoGen));
                }).Unwrap())
            {
                DiffusionDpoPairInput[] pairs = new[]
                {
                    new DiffusionDpoPairInput(
                        1UL,
                        new float[] { 0.2f, 0.3f, 0.4f, 0.5f },
                        new float[] { 0.25f, 0.35f, 0.45f, 0.55f },
                        new float[] { 0.9f, 0.8f, 0.7f, 0.6f },
                        new float[] { 0.1f, 0.1f, 0.1f, 0.1f },
                        new float[] { 0.22f, 0.32f, 0.42f, 0.52f },
                        new float[] { 0.85f, 0.75f, 0.65f, 0.55f }),
                };
                RlStepSummary s1 = diffDpo.Step(pairs).Unwrap();
                RlStepSummary s2 = diffDpo.Step(pairs).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.Equal(2UL, ddpoGen);
                diffDpo.Dispose();
                Assert.False(diffDpo.IsValid);
            }

            // 7. ReflTrainer
            ulong reflGen = 0;
            using (ReflTrainer refl = ReflTrainer.Create(
                ReflConfig.Default,
                (DenoisingSampleView sample, Span<float> outPred) =>
                {
                    for (int i = 0; i < outPred.Length; i++) outPred[i] = 0.3f;
                    return SynopUnitResult.Ok();
                },
                (ApplyStepInput inp) =>
                {
                    reflGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.14, reflGen));
                },
                (ReadOnlySpan<float> pred, ReadOnlySpan<float> finalSample, ReadOnlySpan<float> promptEmb, Span<float> outGrad) =>
                {
                    for (int i = 0; i < outGrad.Length; i++) outGrad[i] = -0.1f;
                    return SynopResult<float>.Ok(1.25f);
                }).Unwrap())
            {
                ReflTrajectoryInput[] trajs = new[]
                {
                    new ReflTrajectoryInput(
                        new float[] { 0.3f, 0.4f, 0.5f },
                        new float[] { 0.6f, 0.7f, 0.8f },
                        new float[] { 0.1f, 0.2f },
                        new float[] { 0.25f, 0.35f, 0.45f }),
                };
                RlStepSummary s1 = refl.Step(trajs).Unwrap();
                RlStepSummary s2 = refl.Step(trajs).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.Equal(2UL, reflGen);
                refl.Dispose();
                Assert.False(refl.IsValid);
            }
        }

        [Fact]
        public void VideoRlAndSelfForcingTrainersEndToEnd()
        {
            // 8. VideoGrpoTrainer
            ulong vgGen = 0;
            VideoGrpoConfig vgCfg = new VideoGrpoConfig(
                learningRate: 1e-4,
                groupSize: 2u,
                maxChunks: 4u,
                maxFrames: 8u,
                frameLatentDim: 4u,
                useCachedRef: true);
            using (VideoGrpoTrainer videoGrpo = VideoGrpoTrainer.Create(
                vgCfg,
                (VideoSampleView sample, Span<float> outLp) =>
                {
                    for (int i = 0; i < outLp.Length; i++) outLp[i] = -0.55f;
                    return SynopUnitResult.Ok();
                },
                (ApplyStepInput inp) =>
                {
                    vgGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.16, vgGen));
                },
                (ulong pid, ReadOnlySpan<float> cond, nuint gi, nuint frameDim) =>
                {
                    int nf = 3;
                    float[] frames = new float[nf * (int)frameDim];
                    for (int i = 0; i < frames.Length; i++) frames[i] = 0.1f * ((int)gi + 1) + 0.01f * i;
                    return SynopResult<VideoRolloutOutput>.Ok(new VideoRolloutOutput(
                        new float[] { -0.6f, -0.58f },
                        frames,
                        (nuint)nf,
                        24.0f,
                        new float[] { -0.59f, -0.57f }));
                },
                (ulong sid, ulong gid, ReadOnlySpan<float> frames, nuint nf, nuint fd, ReadOnlySpan<float> cond, float fps) =>
                    SynopResult<float>.Ok(frames.Length > 0 ? frames[0] * 5.0f : 0.0f)).Unwrap())
            {
                ConditioningPrompt[] prompts = new[]
                {
                    new ConditioningPrompt(10UL, new float[] { 0.5f, 0.25f }),
                };
                RlStepSummary s1 = videoGrpo.Step(prompts).Unwrap();
                RlStepSummary s2 = videoGrpo.Step(prompts).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.Equal(2UL, vgGen);
                videoGrpo.Dispose();
                Assert.False(videoGrpo.IsValid);
            }

            // 9. SelfForcingVideoTrainer
            ulong sfGen = 0;
            int sfCriticUpdates = 0;
            using (SelfForcingVideoTrainer selfForcing = SelfForcingVideoTrainer.Create(
                SelfForcingConfig.Default,
                (ReadOnlySpan<float> inp, ReadOnlySpan<float> cond, float t, Span<float> outSample) =>
                {
                    for (int i = 0; i < outSample.Length; i++) outSample[i] = inp[i] * 0.5f + 0.1f;
                    return SynopUnitResult.Ok();
                },
                (GeneratorApplyStepInput inp) =>
                {
                    sfGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.19, sfGen));
                },
                (ReadOnlySpan<float> inp, ReadOnlySpan<float> cond, float t, Span<float> outSample) =>
                {
                    for (int i = 0; i < outSample.Length; i++) outSample[i] = inp[i] * 0.4f;
                    return SynopUnitResult.Ok();
                },
                (ReadOnlySpan<float> inp, ReadOnlySpan<float> cond, float t, Span<float> outSample) =>
                {
                    for (int i = 0; i < outSample.Length; i++) outSample[i] = inp[i] * 0.35f;
                    return SynopUnitResult.Ok();
                },
                (ScoreCriticUpdateInput inp) =>
                {
                    sfCriticUpdates++;
                    return SynopResult<double>.Ok(0.11);
                }).Unwrap())
            {
                SelfForcingVideoItemInput[] items = new[]
                {
                    new SelfForcingVideoItemInput(
                        new[] { new float[] { 0.1f, 0.2f, 0.3f, 0.4f }, new float[] { 0.2f, 0.3f, 0.4f, 0.5f } },
                        new[] { new float[] { 0.05f, 0.05f, 0.05f, 0.05f }, new float[] { 0.04f, 0.04f, 0.04f, 0.04f } },
                        new float[] { 0.5f, 0.25f },
                        new float[] { 1.0f, 0.5f }),
                };
                RlStepSummary s1 = selfForcing.Step(items).Unwrap();
                RlStepSummary s2 = selfForcing.Step(items).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.Equal(2UL, sfGen);
                Assert.True(sfCriticUpdates >= 2);
                selfForcing.Dispose();
                Assert.False(selfForcing.IsValid);
            }
        }

        [Fact]
        public void AudioLmRlTrainersEndToEnd()
        {
            // 10. AudioLmGrpoTrainer
            ulong agGen = 0;
            AudioLmGrpoConfig agCfg = new AudioLmGrpoConfig(
                learningRate: 1e-4,
                numCodebooks: 2u,
                groupSize: 2u,
                maxTextLen: 16u,
                maxAudioFrames: 16u,
                useCachedRef: true);
            using (AudioLmGrpoTrainer audioGrpo = AudioLmGrpoTrainer.Create(
                agCfg,
                (AudioLmSampleView sample, Span<float> outLp) =>
                {
                    for (int i = 0; i < outLp.Length; i++) outLp[i] = -0.6f;
                    return SynopUnitResult.Ok();
                },
                (ApplyStepInput inp) =>
                {
                    agGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.13, agGen));
                },
                (ulong pid, ReadOnlySpan<uint> promptToks, nuint gi, nuint ncb) =>
                {
                    uint[][] cbs = new uint[(int)ncb][];
                    float[][] cbOld = new float[(int)ncb][];
                    float[][] cbRef = new float[(int)ncb][];
                    for (int q = 0; q < (int)ncb; q++)
                    {
                        cbs[q] = new uint[] { (uint)(10 + q + (int)gi), (uint)(20 + q), (uint)(30 + q), (uint)(40 + q) };
                        cbOld[q] = new float[] { -0.7f, -0.65f, -0.6f, -0.55f };
                        cbRef[q] = new float[] { -0.68f, -0.64f, -0.59f, -0.54f };
                    }
                    return SynopResult<AudioLmRolloutOutput>.Ok(new AudioLmRolloutOutput(
                        new uint[] { (uint)(1 + (int)gi), 2u },
                        new float[] { -0.6f, -0.55f },
                        cbs,
                        cbOld,
                        new float[] { -0.58f, -0.54f },
                        cbRef));
                },
                (AudioLmSampleView sample, uint sampleRateHz, float frameRateHz) =>
                    SynopResult<float>.Ok(sample.TextIds.Length > 0 ? (float)sample.TextIds[0] : 0.0f)).Unwrap())
            {
                RolloutPrompt[] prompts = new[] { new RolloutPrompt(1UL, new uint[] { 5u, 6u }) };
                RlStepSummary s1 = audioGrpo.Step(prompts).Unwrap();
                RlStepSummary s2 = audioGrpo.Step(prompts).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.Equal(2UL, agGen);
                audioGrpo.Dispose();
                Assert.False(audioGrpo.IsValid);
            }

            // 11. AudioLmDpoTrainer (with live ref callback)
            ulong adGen = 0;
            AudioLmDpoConfig adCfg = new AudioLmDpoConfig(
                learningRate: 1e-4,
                numCodebooks: 2u,
                useCachedRef: false);
            using (AudioLmDpoTrainer audioDpo = AudioLmDpoTrainer.Create(
                adCfg,
                (AudioLmSampleView sample, Span<float> outLp) =>
                {
                    for (int i = 0; i < outLp.Length; i++) outLp[i] = -0.5f;
                    return SynopUnitResult.Ok();
                },
                (ApplyStepInput inp) =>
                {
                    adGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.17, adGen));
                },
                (AudioLmSampleView sample, Span<float> outLp) =>
                {
                    for (int i = 0; i < outLp.Length; i++) outLp[i] = -0.55f;
                    return SynopUnitResult.Ok();
                }).Unwrap())
            {
                AudioLmDpoPairInput[] pairs = new[]
                {
                    new AudioLmDpoPairInput(
                        1UL,
                        new uint[] { 1u, 2u },
                        new uint[] { 10u, 11u, 12u, 20u, 21u, 22u },
                        3,
                        new uint[] { 3u, 4u },
                        new uint[] { 30u, 31u, 32u, 40u, 41u, 42u },
                        3),
                };
                RlStepSummary s1 = audioDpo.Step(pairs).Unwrap();
                RlStepSummary s2 = audioDpo.Step(pairs).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.Equal(2UL, adGen);
                audioDpo.Dispose();
                Assert.False(audioDpo.IsValid);
            }

            // 12. AudioLmOpdTrainer (with optional acoustic ref callback)
            ulong aoGen = 0;
            AudioLmOpdConfig aoCfg = new AudioLmOpdConfig(
                learningRate: 1e-4,
                mode: AudioOpdMode.SpeechToSpeech,
                opdKind: SynOP.Rl.OpdMode.ReverseKl,
                numCodebooks: 2u,
                groupSize: 2u,
                maxTextLen: 16u,
                maxAudioFrames: 16u);
            using (AudioLmOpdTrainer audioOpd = AudioLmOpdTrainer.Create(
                aoCfg,
                (AudioLmSampleView sample, Span<float> outLp) =>
                {
                    for (int i = 0; i < outLp.Length; i++) outLp[i] = -0.6f;
                    return SynopUnitResult.Ok();
                },
                (ApplyStepInput inp) =>
                {
                    aoGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.11, aoGen));
                },
                (ulong pid, ReadOnlySpan<uint> promptToks, nuint gi, nuint ncb) =>
                {
                    uint[][] cbs = new uint[(int)ncb][];
                    float[][] cbOld = new float[(int)ncb][];
                    for (int q = 0; q < (int)ncb; q++)
                    {
                        cbs[q] = new uint[] { (uint)(10 + q), (uint)(20 + q), (uint)(30 + q) };
                        cbOld[q] = new float[] { -0.65f, -0.6f, -0.55f };
                    }
                    return SynopResult<AudioLmRolloutOutput>.Ok(new AudioLmRolloutOutput(
                        new uint[] { 1u, 2u },
                        new float[] { -0.6f, -0.55f },
                        cbs,
                        cbOld));
                },
                (AudioLmSampleView sample, Span<float> outLp) =>
                {
                    for (int i = 0; i < outLp.Length; i++) outLp[i] = -0.45f;
                    return SynopUnitResult.Ok();
                },
                (AudioLmSampleView sample, Span<float> outLp) =>
                {
                    for (int i = 0; i < outLp.Length; i++) outLp[i] = -0.5f;
                    return SynopUnitResult.Ok();
                }).Unwrap())
            {
                RolloutPrompt[] prompts = new[] { new RolloutPrompt(2UL, new uint[] { 7u, 8u }) };
                RlStepSummary s1 = audioOpd.Step(prompts).Unwrap();
                RlStepSummary s2 = audioOpd.Step(prompts).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.Equal(2UL, aoGen);
                audioOpd.Dispose();
                Assert.False(audioOpd.IsValid);
            }
        }

        [Fact]
        public void DistillationRlTrainersEndToEnd()
        {
            // 13. DmdTrainer (DMD2 with GAN + regression anchor)
            ulong dmdGen = 0;
            int fakeUpdates = 0;
            int ganUpdates = 0;
            DmdConfig dmdCfg = new DmdConfig(
                learningRate: 1e-4,
                ganWeight: 0.1,
                regressionAnchorWeight: 0.05,
                fakeScoreStepsPerGenStep: 1u);
            using (DmdTrainer dmd = DmdTrainer.Create(
                dmdCfg,
                (ReadOnlySpan<float> inp, ReadOnlySpan<float> cond, float t, Span<float> outSample) =>
                {
                    for (int i = 0; i < outSample.Length; i++) outSample[i] = inp[i] * 0.5f;
                    return SynopUnitResult.Ok();
                },
                (GeneratorApplyStepInput inp) =>
                {
                    dmdGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.21, dmdGen));
                },
                (ReadOnlySpan<float> inp, ReadOnlySpan<float> cond, float t, Span<float> outSample) =>
                {
                    for (int i = 0; i < outSample.Length; i++) outSample[i] = inp[i] * 0.45f;
                    return SynopUnitResult.Ok();
                },
                (ReadOnlySpan<float> inp, ReadOnlySpan<float> cond, float t, Span<float> outSample) =>
                {
                    for (int i = 0; i < outSample.Length; i++) outSample[i] = inp[i] * 0.4f;
                    return SynopUnitResult.Ok();
                },
                (ScoreCriticUpdateInput inp) =>
                {
                    fakeUpdates++;
                    return SynopResult<double>.Ok(0.09);
                },
                (ReadOnlySpan<float> noisyX, ReadOnlySpan<float> cond, float t) =>
                    SynopResult<float>.Ok(noisyX.Length > 0 ? noisyX[0] : 0.0f),
                (GanUpdateInput inp) =>
                {
                    ganUpdates++;
                    return SynopResult<double>.Ok(0.07);
                }).Unwrap())
            {
                DmdBatchItemInput[] items = new[]
                {
                    new DmdBatchItemInput(
                        new float[] { 0.2f, 0.4f, 0.6f, 0.8f },
                        new float[] { 0.05f, -0.05f, 0.05f, -0.05f },
                        new float[] { 1.0f, 0.5f },
                        0.5f,
                        new float[] { 0.1f, 0.2f, 0.3f, 0.4f },
                        new float[] { 0.12f, 0.22f, 0.32f, 0.42f }),
                };
                RlStepSummary s1 = dmd.Step(items).Unwrap();
                RlStepSummary s2 = dmd.Step(items).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.Equal(2UL, dmdGen);
                Assert.True(fakeUpdates >= 2 && ganUpdates >= 2);
                dmd.Dispose();
                Assert.False(dmd.IsValid);
            }

            // 14. ScmTrainer
            ulong scmGen = 0;
            using (ScmTrainer scm = ScmTrainer.Create(
                ScmConfig.Default,
                (ReadOnlySpan<float> inp, ReadOnlySpan<float> cond, float t, Span<float> outSample) =>
                {
                    for (int i = 0; i < outSample.Length; i++) outSample[i] = inp[i] * (1.0f - 0.1f * t);
                    return SynopUnitResult.Ok();
                },
                (GeneratorApplyStepInput inp) =>
                {
                    scmGen++;
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.15, scmGen));
                }).Unwrap())
            {
                ScmBatchItemInput[] items = new[]
                {
                    new ScmBatchItemInput(
                        new float[] { 0.3f, 0.5f, 0.7f, 0.9f },
                        new float[] { 0.1f, -0.1f, 0.2f, -0.2f },
                        new float[] { 0.5f, 0.5f },
                        0.6f,
                        0.4f),
                };
                RlStepSummary s1 = scm.Step(items).Unwrap();
                RlStepSummary s2 = scm.Step(items).Unwrap();
                Assert.True(double.IsFinite(s1.Loss) && double.IsFinite(s2.Loss));
                Assert.Equal(1UL, s1.Step);
                Assert.Equal(2UL, s2.Step);
                Assert.Equal(2UL, scmGen);
                scm.Dispose();
                Assert.False(scm.IsValid);
            }
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static WeakReference CreateStepAndDisposeScmTrainerWithToken()
        {
            object sentinel = new object();
            WeakReference weakRef = new WeakReference(sentinel);
            using (ScmTrainer scm = ScmTrainer.Create(
                ScmConfig.Default,
                (ReadOnlySpan<float> inp, ReadOnlySpan<float> cond, float t, Span<float> outSample) =>
                {
                    GC.KeepAlive(sentinel);
                    for (int i = 0; i < outSample.Length; i++) outSample[i] = inp[i];
                    return SynopUnitResult.Ok();
                },
                (GeneratorApplyStepInput inp) =>
                {
                    GC.KeepAlive(sentinel);
                    return SynopResult<ApplyStepResult>.Ok(new ApplyStepResult(0.1, 1UL));
                }).Unwrap())
            {
                RlStepSummary sum = scm.Step(new[]
                {
                    new ScmBatchItemInput(
                        new float[] { 0.2f, 0.4f },
                        new float[] { 0.1f, 0.1f },
                        new float[] { 1.0f }),
                }).Unwrap();
                Assert.True(double.IsFinite(sum.Loss));
            }
            return weakRef;
        }

        [Fact]
        public void RlTrainerDisposeFreesGcHandleCleanly()
        {
            WeakReference weakRef = CreateStepAndDisposeScmTrainerWithToken();
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
            Assert.False(weakRef.IsAlive);
        }

        [Fact]
        public void Layer5ServeDecisionScoringCalibrationNewtonAndEscalationGateLive()
        {
            // 1. ScoreDecisionCandidates (Choice mode + OrdinalScore mode)
            double[] logScores = new double[] { 0.2, 2.5, -0.5 };
            DecisionScoreResult choiceRes = ServeRuntime.ScoreDecisionCandidates(logScores, temperature: 1.0).Unwrap();
            Assert.Equal(1UL, choiceRes.Summary.BestIndex);
            Assert.Equal(3, choiceRes.Probabilities.Length);
            double choiceSum = choiceRes.Probabilities[0] + choiceRes.Probabilities[1] + choiceRes.Probabilities[2];
            Assert.InRange(Math.Abs(choiceSum - 1.0), 0.0, 1e-12);
            Assert.Equal(0.0, choiceRes.Summary.ExpectedScore, 12);

            double[] ordinalLevels = new double[] { 1.0, 3.0, 5.0 };
            DecisionScoreResult ordRes = ServeRuntime.ScoreDecisionCandidates(
                logScores, temperature: 1.0, ordinalLevels: ordinalLevels).Unwrap();
            Assert.Equal(1UL, ordRes.Summary.BestIndex);
            Assert.True(ordRes.Summary.ExpectedScore > 2.5 && ordRes.Summary.ExpectedScore < 3.5);
            Assert.True(ordRes.Summary.Confidence > 0.7 && ordRes.Summary.Margin > 0.5);

            // 2. ComputeCalibrationMetrics
            double[] probsFlat = new double[]
            {
                0.9, 0.05, 0.05,
                0.1, 0.8, 0.1,
                0.2, 0.2, 0.6,
            };
            nuint[] calTargets = new nuint[] { 0, 1, 2 };
            CalibrationMetrics metrics = ServeRuntime.ComputeCalibrationMetrics(
                probsFlat, numSamples: 3, numClasses: 3, targets: calTargets, numBins: 5).Unwrap();
            Assert.Equal(3UL, metrics.SampleCount);
            Assert.InRange(Math.Abs(metrics.Accuracy - 1.0), 0.0, 1e-12);
            Assert.True(double.IsFinite(metrics.Ece) && metrics.Ece >= 0.0);
            Assert.True(double.IsFinite(metrics.Mce) && metrics.Mce >= 0.0);
            Assert.True(double.IsFinite(metrics.BrierScore) && metrics.BrierScore >= 0.0);
            Assert.True(double.IsFinite(metrics.Nll) && metrics.Nll >= 0.0);

            // 3. FitTemperatureNewton on overconfident logits -> T > 1.0
            double[] logitsFlat = new double[]
            {
                4.0, 0.0, 0.0,
                0.0, 4.0, 0.0,
                4.0, 0.0, 0.0,
                0.0, 0.0, 4.0,
            };
            nuint[] fitTargets = new nuint[] { 0, 1, 2, 2 };
            double fittedT = ServeRuntime.FitTemperatureNewton(
                logitsFlat, numSamples: 4, numClasses: 3, targets: fitTargets, maxIters: 64).Unwrap();
            Assert.True(double.IsFinite(fittedT) && fittedT > 1.0);

            // 4. EvaluateEscalationGate (fast-accept vs escalate)
            EscalationResult sharpEsc = ServeRuntime.EvaluateEscalationGate(
                new double[] { 0.92, 0.05, 0.03 }, 0.75, 0.20, 0.60).Unwrap();
            Assert.True(sharpEsc.FastAccepted);
            Assert.Equal(EscalationReasonFlags.None, sharpEsc.Reasons);

            EscalationResult flatEsc = ServeRuntime.EvaluateEscalationGate(
                new double[] { 0.36, 0.34, 0.30 }, 0.75, 0.20, 0.60).Unwrap();
            Assert.False(flatEsc.FastAccepted);
            EscalationReasonFlags expectedFlags =
                EscalationReasonFlags.LowConfidence |
                EscalationReasonFlags.NarrowMargin |
                EscalationReasonFlags.HighEntropy;
            Assert.Equal(expectedFlags, flatEsc.Reasons);

            // Error guard
            Assert.True(ServeRuntime.ScoreDecisionCandidates(new double[] { 1.0 }).IsErr);
        }

        [Fact]
        public void Layer6RlCalibratedDecisionRlcdRewardAndMaskedSurrogatesLive()
        {
            // 1. CalibratedDecisionLoss across Log, Brier, Spherical, Hybrid + ref KL + FD check
            double[] logits = new double[] { 0.6, 1.4, -0.3 };
            double[] refLogits = new double[] { 0.2, 0.5, 0.1 };

            foreach (ProperScoringRule rule in new[]
            {
                ProperScoringRule.Log,
                ProperScoringRule.Brier,
                ProperScoringRule.Spherical,
                ProperScoringRule.Hybrid,
            })
            {
                CalibratedDecisionLossOutput res = RlOps.CalibratedDecisionLoss(
                    logits, targetClass: 1, rule: rule, refLogits: refLogits, klCoef: 0.2, temperature: 1.2).Unwrap();
                Assert.Equal(1UL, res.Summary.PredictedClass);
                Assert.True(res.Summary.IsCorrect);
                Assert.True(double.IsFinite(res.Summary.TotalLoss));
                Assert.True(res.Summary.KlAnchor > 0.0);
                Assert.Equal(3, res.Probabilities.Length);
                Assert.Equal(3, res.LogitGrads.Length);

                // 2. RlcdReward bounded in [0.0, 1.0]
                double rew = RlOps.RlcdReward(res.Probabilities, targetClass: 1, rule: rule).Unwrap();
                Assert.InRange(rew, 0.0, 1.0);
            }

            // Central finite-difference verification on analytical LogitGrads for Hybrid + KL
            CalibratedDecisionLossOutput hybridRes = RlOps.CalibratedDecisionLoss(
                logits, targetClass: 1, rule: ProperScoringRule.Hybrid, refLogits: refLogits, klCoef: 0.2, temperature: 1.2).Unwrap();
            const double eps = 1e-6;
            for (int i = 0; i < 3; i++)
            {
                double[] lp = (double[])logits.Clone();
                double[] lm = (double[])logits.Clone();
                lp[i] += eps;
                lm[i] -= eps;
                double lossP = RlOps.CalibratedDecisionLoss(
                    lp, targetClass: 1, rule: ProperScoringRule.Hybrid, refLogits: refLogits, klCoef: 0.2, temperature: 1.2).Unwrap().Summary.TotalLoss;
                double lossM = RlOps.CalibratedDecisionLoss(
                    lm, targetClass: 1, rule: ProperScoringRule.Hybrid, refLogits: refLogits, klCoef: 0.2, temperature: 1.2).Unwrap().Summary.TotalLoss;
                double fd = (lossP - lossM) / (2.0 * eps);
                Assert.InRange(Math.Abs(hybridRes.LogitGrads[i] - fd), 0.0, 1e-7);
            }

            // 3-5. Masked PPO, CISPO, GSPO
            float[] newLp = new float[] { -0.8f, -0.5f, -1.1f, -0.7f, -0.4f };
            float[] oldLp = new float[] { -0.9f, -0.6f, -1.0f, -0.8f, -0.5f };
            float[] adv = new float[] { 1.0f, 0.5f, -0.5f, 1.2f, -0.3f };
            float[] mask = new float[] { 0.0f, 1.0f, 1.0f, 0.0f, 1.0f };

            PolicyLossResult ppo = RlOps.PpoClipLossMasked(newLp, oldLp, adv, mask, clipEps: 0.2).Unwrap();
            Assert.True(double.IsFinite(ppo.Summary.TotalLoss));
            Assert.Equal(0.0f, ppo.LogProbGrads[0]);
            Assert.Equal(0.0f, ppo.LogProbGrads[3]);
            Assert.NotEqual(0.0f, ppo.LogProbGrads[1]);

            PolicyLossResult cispo = RlOps.CispoLossMasked(newLp, oldLp, adv, mask, clipEpsLow: 0.2, clipEpsHigh: 0.28).Unwrap();
            Assert.True(double.IsFinite(cispo.Summary.TotalLoss));
            Assert.Equal(0.0f, cispo.LogProbGrads[0]);
            Assert.Equal(0.0f, cispo.LogProbGrads[3]);
            Assert.NotEqual(0.0f, cispo.LogProbGrads[1]);

            nuint[] seqLens = new nuint[] { 3, 2 };
            PolicyLossResult gspo = RlOps.GspoLossMasked(newLp, oldLp, adv, mask, seqLens, clipEps: 0.2).Unwrap();
            Assert.True(double.IsFinite(gspo.Summary.TotalLoss));
            Assert.Equal(0.0f, gspo.LogProbGrads[0]);
            Assert.Equal(0.0f, gspo.LogProbGrads[3]);
        }

        [Fact]
        public void Layer5RecurrentKvEffectiveSlotsWorkLive()
        {
            Assert.Equal((nuint)4, ServeRuntime.RecurrentKvEffectiveSlots(RecurrentKvCacheMode.PerLoop, 4).Unwrap());
            Assert.Equal((nuint)1, ServeRuntime.RecurrentKvEffectiveSlots(RecurrentKvCacheMode.LastLoop, 4).Unwrap());
            Assert.True(ServeRuntime.RecurrentKvEffectiveSlots(RecurrentKvCacheMode.PerLoop, 0).IsErr);
            Assert.True(ServeRuntime.RecurrentKvEffectiveSlots(RecurrentKvCacheMode.LastLoop, 0).IsErr);
        }

        [Fact]
        public void Layer6DepthDistillationStepGradientsAndSelfSpecWorkLive()
        {
            Assert.Equal(56, Unsafe.SizeOf<SynopDepthDistillationResult>());

            double[] s = new double[] { 1.3, -0.5, 0.8, -0.9 };
            double[] t = new double[] { 0.6, 0.9, -0.4, -0.2 };
            double[] a = new double[] { 0.2, 0.1, 0.4, -0.3 };

            // Identical student & teacher -> kl_loss == 0, self_spec_accept_prob == 1.0, top1 match == true
            DepthDistillationOutput idOut = RlOps.DistillDepthStep(
                studentLogits: s,
                teacherLogits: s,
                studentDepth: 1u,
                teacherDepth: 2u,
                maxLoops: 4u,
                temperature: 1.5,
                mode: DepthDistillationMode.Ladder,
                divergence: DepthDistillationDivergence.ForwardKl,
                klWeight: 1.0,
                ceWeight: 0.0,
                anchorKlWeight: 0.0,
                computeGradients: false).Unwrap();
            Assert.InRange(Math.Abs(idOut.Summary.KlLoss), 0.0, 1e-12);
            Assert.InRange(Math.Abs(idOut.Summary.SelfSpecAcceptProb - 1.0), 0.0, 1e-12);
            Assert.True(idOut.Summary.TeacherStudentTop1Match);
            Assert.Equal(1u, idOut.Summary.StudentDepth);
            Assert.Equal(2u, idOut.Summary.TeacherDepth);
            Assert.Empty(idOut.StudentLogitGrads);

            // Central finite-difference verification across all 4 divergences with CE + Anchor KL
            const double eps = 1e-6;
            foreach (DepthDistillationDivergence div in new[]
            {
                DepthDistillationDivergence.ForwardKl,
                DepthDistillationDivergence.ReverseKl,
                DepthDistillationDivergence.JensenShannon,
                DepthDistillationDivergence.SkewKl,
            })
            {
                DepthDistillationOutput res = RlOps.DistillDepthStep(
                    studentLogits: s,
                    teacherLogits: t,
                    studentDepth: 2u,
                    teacherDepth: 4u,
                    maxLoops: 4u,
                    anchorLogits: a,
                    targetToken: 2L,
                    temperature: 1.25,
                    mode: DepthDistillationMode.TopTeacher,
                    divergence: div,
                    klWeight: 1.0,
                    ceWeight: 0.3,
                    anchorKlWeight: 0.2,
                    computeGradients: true).Unwrap();

                Assert.Equal(2u, res.Summary.StudentDepth);
                Assert.Equal(4u, res.Summary.TeacherDepth);
                Assert.False(res.Summary.TeacherStudentTop1Match);
                Assert.True(res.Summary.SelfSpecAcceptProb > 0.0 && res.Summary.SelfSpecAcceptProb < 1.0);
                double expectedTotal = 1.0 * res.Summary.KlLoss + 0.3 * res.Summary.CeLoss + 0.2 * res.Summary.AnchorKlLoss;
                Assert.InRange(Math.Abs(res.Summary.TotalLoss - expectedTotal), 0.0, 1e-12);
                Assert.Equal(4, res.StudentLogitGrads.Length);

                for (int k = 0; k < 4; k++)
                {
                    double[] sp = (double[])s.Clone();
                    double[] sm = (double[])s.Clone();
                    sp[k] += eps;
                    sm[k] -= eps;
                    double lossP = RlOps.DistillDepthStep(
                        sp, t, 2u, 4u, 4u, a, 2L, 1.25,
                        DepthDistillationMode.TopTeacher, div, 1.0, 0.3, 0.2, false).Unwrap().Summary.TotalLoss;
                    double lossM = RlOps.DistillDepthStep(
                        sm, t, 2u, 4u, 4u, a, 2L, 1.25,
                        DepthDistillationMode.TopTeacher, div, 1.0, 0.3, 0.2, false).Unwrap().Summary.TotalLoss;
                    double fd = (lossP - lossM) / (2.0 * eps);
                    Assert.InRange(Math.Abs(res.StudentLogitGrads[k] - fd), 0.0, 1e-6);
                }
            }

            // Validation guards
            Assert.True(RlOps.DistillDepthStep(s, t, 1u, 2u, 4u, targetToken: -2L).IsErr);
            Assert.True(RlOps.DistillDepthStep(new double[] { double.NaN, 0.0, 1.0, -1.0 }, t, 1u, 2u, 4u).IsErr);
            Assert.True(RlOps.DistillDepthStep(s, new double[] { 0.1, 0.2 }, 1u, 2u, 4u).IsErr);
        }
    }
}
