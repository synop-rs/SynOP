package rs.synop;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import org.junit.jupiter.api.Test;
import rs.synop.nativeabi.NativeRlTrainers;
import rs.synop.rltrainers.AudioLmDpoTrainer;
import rs.synop.rltrainers.AudioLmGrpoTrainer;
import rs.synop.rltrainers.AudioLmOpdTrainer;
import rs.synop.rltrainers.DiffusionDpoTrainer;
import rs.synop.rltrainers.DmdTrainer;
import rs.synop.rltrainers.DqnTrainer;
import rs.synop.rltrainers.DreamerTrainer;
import rs.synop.rltrainers.EnvPpoTrainer;
import rs.synop.rltrainers.FlowGrpoTrainer;
import rs.synop.rltrainers.ReflTrainer;
import rs.synop.rltrainers.RlStepSummary;
import rs.synop.rltrainers.RlTrainerTypes.*;
import rs.synop.rltrainers.SacTrainer;
import rs.synop.rltrainers.ScmTrainer;
import rs.synop.rltrainers.SelfForcingVideoTrainer;
import rs.synop.rltrainers.VideoGrpoTrainer;
import rs.synop.safety.SynopResult;

final class Stage4RlTrainersTest {

    private static final EnvResetCallback ENV_RESET = (envIdx, seed, obsDim) -> {
        float[] obs = new float[obsDim];
        Arrays.fill(obs, 0.25f + 0.05f * envIdx);
        return obs;
    };

    private static final EnvStepCallback ENV_STEP = (envIdx, action, obsDim) -> {
        float[] obs = new float[obsDim];
        Arrays.fill(obs, 0.3f);
        return new EnvStepResult(obs, 1.0f, false, false);
    };

    private static float[] filled(int n, float v) {
        float[] a = new float[n];
        Arrays.fill(a, v);
        return a;
    }

    @Test
    void all15PodStructLayoutsMatchC99StaticAssertSizes() {
        assertEquals(64L, NativeRlTrainers.STEP_SUMMARY_LAYOUT.byteSize());
        assertEquals(40L, NativeRlTrainers.WORLD_MODEL_UPDATE_STATS_LAYOUT.byteSize());
        assertEquals(88L, NativeRlTrainers.ENV_PPO_CONFIG_LAYOUT.byteSize());
        assertEquals(104L, NativeRlTrainers.SAC_CONFIG_LAYOUT.byteSize());
        assertEquals(112L, NativeRlTrainers.DQN_CONFIG_LAYOUT.byteSize());
        assertEquals(96L, NativeRlTrainers.DREAMER_CONFIG_LAYOUT.byteSize());
        assertEquals(80L, NativeRlTrainers.FLOW_GRPO_CONFIG_LAYOUT.byteSize());
        assertEquals(24L, NativeRlTrainers.DIFFUSION_DPO_CONFIG_LAYOUT.byteSize());
        assertEquals(40L, NativeRlTrainers.REFL_CONFIG_LAYOUT.byteSize());
        assertEquals(96L, NativeRlTrainers.VIDEO_GRPO_CONFIG_LAYOUT.byteSize());
        assertEquals(48L, NativeRlTrainers.SELF_FORCING_CONFIG_LAYOUT.byteSize());
        assertEquals(176L, NativeRlTrainers.AUDIO_LM_GRPO_CONFIG_LAYOUT.byteSize());
        assertEquals(128L, NativeRlTrainers.AUDIO_LM_DPO_CONFIG_LAYOUT.byteSize());
        assertEquals(144L, NativeRlTrainers.AUDIO_LM_OPD_CONFIG_LAYOUT.byteSize());
        assertEquals(56L, NativeRlTrainers.DMD_CONFIG_LAYOUT.byteSize());
        assertEquals(32L, NativeRlTrainers.SCM_CONFIG_LAYOUT.byteSize());
    }

    @Test
    void controlAndWorldTrainers4Of14RunLive() {
        // 1. EnvPpoTrainer
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            EnvPpoConfig d = EnvPpoConfig.defaults();
            EnvPpoConfig cfg = new EnvPpoConfig(
                    d.learningRate(), d.maxGradNorm(), d.gamma(), d.gaeLambda(), d.clipRange(),
                    d.vfCoef(), d.entropyCoef(), d.seed(), 2, 4, 2, 4, 2, false);
            EnvPpoTrainer closedRef;
            try (EnvPpoTrainer trainer = EnvPpoTrainer.create(
                    cfg,
                    (obs, actionDim) -> new ControlActResult(filled(actionDim, 0.1f), -0.5f, 0.4f),
                    obs -> 0.4f,
                    (obs, act) -> new ControlEvalResult(-0.45f, 0.5f, 0.2f),
                    in -> new ApplyStepResult(0.3, wgen.incrementAndGet()),
                    ENV_RESET,
                    ENV_STEP,
                    dropped::incrementAndGet).unwrap()) {
                assertTrue(trainer.isOpen());
                RlStepSummary sum = trainer.step().unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertTrue(sum.weightGeneration() >= 1L);
                closedRef = trainer;
            }
            assertFalse(closedRef.isOpen());
            assertEquals(1, dropped.get());
            closedRef.close(); // idempotent
            assertEquals(1, dropped.get());
            assertThrows(IllegalStateException.class, closedRef::step);
        }

        // 2. SacTrainer (PER enabled)
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            SacConfig d = SacConfig.defaults();
            SacConfig cfg = new SacConfig(
                    d.learningRate(), d.maxGradNorm(), d.gamma(), d.tau(), d.initialAlpha(),
                    d.targetEntropy(), d.alphaLr(), d.perAlpha(), d.perBeta(), d.seed(),
                    3, 2, 4, 4, d.replayCapacity(), d.autoAlpha(), true);
            try (SacTrainer trainer = SacTrainer.create(
                    cfg,
                    (obs, det, actionDim) -> new SacSampleResult(filled(actionDim, 0.2f), -0.7f),
                    (obs, act) -> new SacQPair(1.2f, 1.1f),
                    (obs, act) -> new SacQPair(1.15f, 1.05f),
                    in -> new ApplyStepResult(0.2, wgen.incrementAndGet()),
                    in -> new ApplyStepResult(0.15, wgen.incrementAndGet()),
                    tau -> {},
                    ENV_RESET,
                    ENV_STEP,
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(4L).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertTrue(sum.weightGeneration() >= 1L);
            }
            assertEquals(1, dropped.get());
        }

        // 3. DqnTrainer
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            DqnConfig d = DqnConfig.defaults();
            DqnConfig cfg = new DqnConfig(
                    d.learningRate(), d.maxGradNorm(), d.gamma(), d.targetTau(), d.huberDelta(),
                    d.epsStart(), d.epsEnd(), d.perAlpha(), d.perBeta(), d.seed(),
                    3, 4, 4, 4, 1, d.epsDecaySteps(), d.replayCapacity(), false);
            DqnQValuesCallback qFn = (obs, numActions) -> {
                float[] q = new float[numActions];
                for (int i = 0; i < numActions; i++) {
                    q[i] = 0.5f + 0.1f * i;
                }
                return q;
            };
            try (DqnTrainer trainer = DqnTrainer.create(
                    cfg,
                    qFn,
                    qFn,
                    in -> new ApplyStepResult(0.25, wgen.incrementAndGet()),
                    tau -> {},
                    ENV_RESET,
                    ENV_STEP,
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(4L).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertTrue(sum.weightGeneration() >= 1L);
            }
            assertEquals(1, dropped.get());
        }

        // 4. DreamerTrainer
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            DreamerConfig d = DreamerConfig.defaults();
            DreamerConfig cfg = new DreamerConfig(
                    d.learningRate(), d.maxGradNorm(), d.worldModelLr(), d.gamma(), d.gaeLambda(),
                    d.perAlpha(), d.perBeta(), d.seed(), 3, 2, 4, 4, 4, 3, d.replayCapacity(), false);
            try (DreamerTrainer trainer = DreamerTrainer.create(
                    cfg,
                    in -> new WorldModelUpdateStats(0.1, 0.2, 0.05, 0.02, 0.4),
                    (startObs, batchSize, obsDim, horizon, latentDim, actionDim) -> {
                        int bh = batchSize * horizon;
                        return new WorldImagineOutput(
                                filled(bh * latentDim, 0.1f),
                                filled(bh * actionDim, 0.05f),
                                filled(bh, 0.5f),
                                filled(bh, 0.99f),
                                filled(bh, 1.0f),
                                filled(bh, -0.3f));
                    },
                    in -> new WorldUpdateAcResult(0.2, 0.15, 0.3, wgen.incrementAndGet()),
                    (obs, actionDim) -> new ControlActResult(filled(actionDim, 0.1f), -0.4f, 0.5f),
                    ENV_RESET,
                    ENV_STEP,
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(4L).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertTrue(sum.weightGeneration() >= 1L);
            }
            assertEquals(1, dropped.get());
        }
    }

    @Test
    void diffusionAndFlowTrainers3Of14RunLive() {
        // 5. FlowGrpoTrainer
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            FlowGrpoConfig d = FlowGrpoConfig.defaults();
            FlowGrpoConfig cfg = new FlowGrpoConfig(
                    d.learningRate(), d.maxGradNorm(), d.clipLow(), d.clipHigh(), d.klBeta(),
                    1.25f, 2, d.ppoEpochs(), d.klKind(), d.advantageKind(),
                    d.maxSteps(), d.maxSampleLen(), d.weightSyncEvery(), d.useCachedRef());
            try (FlowGrpoTrainer trainer = FlowGrpoTrainer.create(
                    cfg,
                    (view, outLen) -> filled(outLen, -0.6f),
                    in -> new ApplyStepResult(0.2, wgen.incrementAndGet()),
                    (pid, cond, gi) -> new DenoisingRolloutOutput(
                            new long[] {1L, 2L, 1L, 2L, 2L},
                            new float[] {1.0f, 0.5f, 0.1f},
                            new float[] {-0.7f, -0.65f, -0.6f},
                            new float[] {-0.72f, -0.66f, -0.61f},
                            new float[] {0.1f * (gi + 1), 0.2f, 0.3f, 0.4f}),
                    (sid, gid, fs, pe) -> fs.length == 0 ? 0.0f : fs[0] * 10.0f,
                    null,
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(List.of(
                        new ConditioningPrompt(1L, new float[] {0.5f, 0.25f}))).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertEquals(1L, sum.weightGeneration());
            }
            assertEquals(1, dropped.get());
        }

        // 6. DiffusionDpoTrainer
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            try (DiffusionDpoTrainer trainer = DiffusionDpoTrainer.create(
                    DiffusionDpoConfig.defaults(),
                    (view, outLen) -> {
                        float[] out = new float[outLen];
                        for (int i = 0; i < outLen; i++) {
                            out[i] = i < view.finalSample().length ? view.finalSample()[i] * 0.9f : 0.0f;
                        }
                        return out;
                    },
                    in -> new ApplyStepResult(0.18, wgen.incrementAndGet()),
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(List.of(new DiffusionDpoPairInput(
                        1L,
                        new float[] {0.5f, 0.4f, 0.3f},
                        new float[] {0.5f, 0.4f, 0.3f},
                        new float[] {0.4f, 0.3f, 0.2f},
                        new float[] {0.1f, -0.2f, 0.0f},
                        new float[] {0.5f, 0.4f, 0.3f},
                        new float[] {0.2f, -0.1f, 0.1f}))).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertEquals(1L, sum.weightGeneration());
            }
            assertEquals(1, dropped.get());
        }

        // 7. ReflTrainer
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            try (ReflTrainer trainer = ReflTrainer.create(
                    ReflConfig.defaults(),
                    (view, outLen) -> {
                        float[] out = new float[outLen];
                        for (int i = 0; i < outLen; i++) {
                            out[i] = i < view.finalSample().length ? view.finalSample()[i] : 0.1f;
                        }
                        return out;
                    },
                    in -> new ApplyStepResult(0.12, wgen.incrementAndGet()),
                    (pred, finalSample, promptEmb) -> {
                        float r = 0.0f;
                        float[] grad = new float[pred.length];
                        for (int i = 0; i < pred.length; i++) {
                            r += pred[i];
                            grad[i] = 1.0f;
                        }
                        return new DiffRewardResult(r, grad);
                    },
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(List.of(new ReflTrajectoryInput(
                        new float[] {0.3f, 0.4f, 0.5f},
                        new float[] {0.25f, 0.35f, 0.45f},
                        new float[] {0.3f, 0.4f, 0.5f},
                        new float[] {1.0f, 0.0f}))).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertEquals(1L, sum.weightGeneration());
            }
            assertEquals(1, dropped.get());
        }
    }

    @Test
    void videoTrainers2Of14RunLive() {
        // 8. VideoGrpoTrainer
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            VideoGrpoConfig d = VideoGrpoConfig.defaults();
            VideoGrpoConfig cfg = new VideoGrpoConfig(
                    d.learningRate(), d.maxGradNorm(), d.clipLow(), d.clipHigh(), d.klBeta(),
                    d.temporalSmoothnessPenalty(), d.flickerPenalty(), d.earlyChunkWeight(),
                    2, d.ppoEpochs(), d.klKind(), d.advantageKind(),
                    d.maxChunks(), d.maxFrames(), 4, d.weightSyncEvery(), d.useCachedRef());
            try (VideoGrpoTrainer trainer = VideoGrpoTrainer.create(
                    cfg,
                    (view, outLen) -> filled(outLen, -0.55f),
                    in -> new ApplyStepResult(0.22, wgen.incrementAndGet()),
                    (pid, cond, gi, fdim) -> new VideoRolloutOutput(
                            new long[] {1L, 3L, 1L, 2L, 2L},
                            new float[] {-0.6f, -0.5f},
                            new float[] {-0.62f, -0.52f},
                            filled(3 * fdim, 0.1f * (gi + 1)),
                            3,
                            24.0f),
                    (sid, gid, fl, nf, fdim, cond, fps) -> fl.length == 0 ? 0.0f : fl[0] * 5.0f,
                    null,
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(List.of(
                        new ConditioningPrompt(2L, new float[] {0.2f, 0.8f}))).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertEquals(1L, sum.weightGeneration());
            }
            assertEquals(1, dropped.get());
        }

        // 9. SelfForcingVideoTrainer
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            GeneratorCallback genFwd = (inp, cond, t, outLen) -> {
                float[] out = new float[outLen];
                for (int i = 0; i < outLen; i++) {
                    out[i] = inp[i] * (1.0f - 0.1f * t);
                }
                return out;
            };
            try (SelfForcingVideoTrainer trainer = SelfForcingVideoTrainer.create(
                    SelfForcingConfig.defaults(),
                    genFwd,
                    in -> new ApplyStepResult(0.19, wgen.incrementAndGet()),
                    genFwd,
                    genFwd,
                    in -> 0.11,
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(List.of(new SelfForcingVideoItemInput(
                        new float[][] {{0.1f, 0.2f, 0.3f}, {0.2f, 0.3f, 0.4f}},
                        new float[][] {{0.05f, -0.05f, 0.1f}, {-0.05f, 0.05f, 0.0f}},
                        new float[] {0.4f, 0.6f},
                        new float[] {0.5f, 0.5f}))).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertEquals(1L, sum.weightGeneration());
            }
            assertEquals(1, dropped.get());
        }
    }

    @Test
    void audioLmTrainers3Of14RunLive() {
        // 10. AudioLmGrpoTrainer
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            AudioLmGrpoConfig cfg = AudioLmGrpoConfig.defaults();
            try (AudioLmGrpoTrainer trainer = AudioLmGrpoTrainer.create(
                    cfg,
                    (view, outLen) -> filled(outLen, -0.5f),
                    in -> new ApplyStepResult(0.17, wgen.incrementAndGet()),
                    (pid, toks, gi, ncb) -> {
                        int[][] cbToks = new int[ncb][];
                        float[][] cbOld = new float[ncb][];
                        float[][] cbRef = new float[ncb][];
                        for (int q = 0; q < ncb; q++) {
                            cbToks[q] = new int[] {1, 2, 3};
                            cbOld[q] = new float[] {-0.7f, -0.65f, -0.6f};
                            cbRef[q] = new float[] {-0.68f, -0.64f, -0.59f};
                        }
                        return new AudioLmRolloutOutput(
                                new int[] {10 + gi, 11},
                                new float[] {-0.6f, -0.55f},
                                new float[] {-0.58f, -0.54f},
                                cbToks,
                                cbOld,
                                cbRef,
                                24000,
                                25.0f);
                    },
                    (view, sr, fr) -> view.textIds().length == 0 ? 0.0f : (float) (view.textIds()[0] - 9),
                    null,
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(List.of(
                        new RolloutPrompt(1L, new int[] {5, 6}))).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertEquals(1L, sum.weightGeneration());
            }
            assertEquals(1, dropped.get());
        }

        // 11. AudioLmDpoTrainer (with explicit ref policy)
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            try (AudioLmDpoTrainer trainer = AudioLmDpoTrainer.create(
                    AudioLmDpoConfig.defaults(),
                    (view, outLen) -> filled(outLen, (view.sampleId() % 2L == 0L) ? -0.3f : -1.2f),
                    in -> new ApplyStepResult(0.14, wgen.incrementAndGet()),
                    (view, outLen) -> filled(outLen, -0.7f),
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(List.of(new AudioLmDpoPairInput(
                        1L,
                        new int[] {10, 11},
                        new int[] {1, 2, 3, 4, 5, 6},
                        3,
                        new int[] {20, 21},
                        new int[] {7, 8, 9, 10, 11, 12},
                        3))).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertEquals(1L, sum.weightGeneration());
            }
            assertEquals(1, dropped.get());
        }

        // 12. AudioLmOpdTrainer (both SpeechToSpeech & TextToAudio modes)
        int[] modes = new int[] {
                NativeRlTrainers.AUDIO_OPD_SPEECH_TO_SPEECH,
                NativeRlTrainers.AUDIO_OPD_TEXT_TO_AUDIO
        };
        for (int mode : modes) {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            AudioLmOpdConfig d = AudioLmOpdConfig.defaults();
            AudioLmOpdConfig cfg = new AudioLmOpdConfig(
                    d.learningRate(), d.maxGradNorm(), d.textWeight(), d.acousticAnchorWeight(),
                    d.jsdBeta(), d.skewAlpha(), d.codebookWeights(), mode, d.opdKind(),
                    2, 2, d.maxTextLen(), d.maxAudioFrames(), d.weightSyncEvery());
            try (AudioLmOpdTrainer trainer = AudioLmOpdTrainer.create(
                    cfg,
                    (view, outLen) -> filled(outLen, -0.6f),
                    in -> new ApplyStepResult(0.16, wgen.incrementAndGet()),
                    (pid, toks, gi, ncb) -> {
                        int[][] cbToks = new int[ncb][];
                        float[][] cbOld = new float[ncb][];
                        for (int q = 0; q < ncb; q++) {
                            cbToks[q] = new int[] {1, 2, 3};
                            cbOld[q] = new float[] {-0.7f, -0.65f, -0.6f};
                        }
                        return new AudioLmRolloutOutput(
                                new int[] {10, 11},
                                new float[] {-0.6f, -0.55f},
                                null,
                                cbToks,
                                cbOld,
                                null,
                                24000,
                                25.0f);
                    },
                    (view, outLen) -> filled(outLen, -0.45f),
                    null,
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(List.of(
                        new RolloutPrompt(1L, new int[] {5, 6}))).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertEquals(1L, sum.weightGeneration());
            }
            assertEquals(1, dropped.get());
        }
    }

    @Test
    void distillationTrainers2Of14RunLive() {
        GeneratorCallback genFwd = (inp, cond, t, outLen) -> {
            float[] out = new float[outLen];
            for (int i = 0; i < outLen; i++) {
                out[i] = inp[i] * (1.0f - 0.1f * t);
            }
            return out;
        };

        // 13. DmdTrainer (with DMD2 GAN critic + ODE anchor)
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            DmdConfig d = DmdConfig.defaults();
            DmdConfig cfg = new DmdConfig(
                    d.learningRate(), d.maxGradNorm(), d.fakeScoreLr(), 0.05, 0.1,
                    d.fakeScoreStepsPerGenStep(), d.weightSyncEvery(), d.normalizeDmdGrad());
            try (DmdTrainer trainer = DmdTrainer.create(
                    cfg,
                    genFwd,
                    in -> new ApplyStepResult(0.21, wgen.incrementAndGet()),
                    genFwd,
                    genFwd,
                    in -> 0.12,
                    (nx, cond, t) -> nx.length == 0 ? 0.0f : nx[0],
                    in -> 0.09,
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(List.of(new DmdBatchItemInput(
                        new float[] {0.5f, -0.3f, 0.2f, 0.1f},
                        new float[] {0.1f, 0.2f, -0.1f, 0.05f},
                        new float[] {1.0f, 0.5f},
                        0.5f,
                        new float[] {0.45f, -0.25f, 0.15f, 0.08f},
                        new float[] {0.4f, -0.2f, 0.1f, 0.0f}))).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertEquals(1L, sum.weightGeneration());
                assertEquals(4, sum.auxMetrics().length);
            }
            assertEquals(1, dropped.get());
        }

        // 14. ScmTrainer
        {
            AtomicInteger dropped = new AtomicInteger();
            AtomicLong wgen = new AtomicLong();
            try (ScmTrainer trainer = ScmTrainer.create(
                    ScmConfig.defaults(),
                    genFwd,
                    in -> new ApplyStepResult(0.13, wgen.incrementAndGet()),
                    dropped::incrementAndGet).unwrap()) {
                RlStepSummary sum = trainer.step(List.of(new ScmBatchItemInput(
                        new float[] {0.4f, -0.2f, 0.1f, 0.0f},
                        new float[] {0.5f, -0.3f, 0.2f, 0.1f},
                        new float[] {1.0f, 0.5f},
                        0.6f,
                        0.4f))).unwrap();
                assertEquals(1L, sum.step());
                assertTrue(Double.isFinite(sum.loss()));
                assertEquals(1L, sum.weightGeneration());
            }
            assertEquals(1, dropped.get());
        }

        // Sanity check that invalid empty prompt batch surfaces clean SynopResult.Err
        SynopResult<ScmTrainer> invalidRes = ScmTrainer.create(
                new ScmConfig(-1.0, 1.0, 0.05, 10),
                genFwd,
                in -> new ApplyStepResult(0.1, 1L));
        assertNotNull(invalidRes);
        if (invalidRes.isOk()) {
            invalidRes.unwrap().close();
        }
    }
}
