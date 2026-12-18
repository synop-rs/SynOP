package rs.synop.kmp

import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import rs.synop.rl.GrpoTrainer
import rs.synop.rl.RlCallbacks.ApplyStepOutput
import rs.synop.rl.RlCallbacks.RolloutSampleOutput
import rs.synop.rl.RlEnums.GrpoAdvantageKind
import rs.synop.rl.RlEnums.KlEstimator
import rs.synop.rl.RlStructs.GrpoConfig
import rs.synop.rl.RlStructs.RolloutPrompt
import rs.synop.rltrainers.EnvPpoTrainer
import rs.synop.rltrainers.RlTrainerTypes.ApplyStepResult
import rs.synop.rltrainers.RlTrainerTypes.ControlActResult
import rs.synop.rltrainers.RlTrainerTypes.ControlEvalResult
import rs.synop.rltrainers.RlTrainerTypes.EnvPpoConfig
import rs.synop.rltrainers.RlTrainerTypes.EnvStepResult

class Stage4KmpTest {

    @Test
    fun modelArchitectureFamilyCountReportsAtLeast31Builtins() {
        val count = SynopModelMobile.architectureFamilyCount()
        assertTrue(count >= 31, "Expected >= 31 builtin architecture families, got $count")
        assertEquals(31, count)
    }

    @Test
    fun serveSampleGreedyTokenSelectsExactArgmaxAndRejectsEmpty() {
        val logits = floatArrayOf(-2.0f, 0.5f, 3.25f, 1.75f, -0.1f)
        assertEquals(2, SynopServeMobile.sampleGreedyToken(logits).unwrap())

        val tieBreakLogits = floatArrayOf(0.1f, 0.2f, 0.3f, 9.5f)
        assertEquals(3, SynopServeMobile.sampleGreedyToken(tieBreakLogits).unwrap())

        val emptyRes = SynopServeMobile.sampleGreedyToken(floatArrayOf())
        assertTrue(emptyRes.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, emptyRes.errorOrNull()?.status)
    }

    @Test
    fun rlGrpoAdvantagesComputesExactZeroMeanNormalizedAdvantages() {
        // Group 10: rewards [1.0, 3.0] -> mean 2.0, std 1.0 -> [-1.0, +1.0]
        // Group 20: rewards [5.0, 5.0] -> zero variance -> [0.0, 0.0]
        val groupIds = longArrayOf(10L, 10L, 20L, 20L)
        val rewards = floatArrayOf(1.0f, 3.0f, 5.0f, 5.0f)

        val adv = SynopRlMobile.grpoAdvantages(groupIds, rewards).unwrap()
        assertEquals(4, adv.size)
        assertTrue(abs(adv[0] + 1.0f) < 1e-4f, "adv[0]=${adv[0]}")
        assertTrue(abs(adv[1] - 1.0f) < 1e-4f, "adv[1]=${adv[1]}")
        assertTrue(abs(adv[0] + adv[1]) < 1e-5f, "group 10 advantages must be zero-mean")
        assertTrue(abs(adv[2]) < 1e-5f, "adv[2]=${adv[2]}")
        assertTrue(abs(adv[3]) < 1e-5f, "adv[3]=${adv[3]}")

        // Unscaled mode (scaleByStd = false): [1.0, 5.0] -> mean 3.0 -> [-2.0, +2.0]
        val unscaled = SynopRlMobile.grpoAdvantages(
            groupIds = longArrayOf(1L, 1L),
            rewards = floatArrayOf(1.0f, 5.0f),
            scaleByStd = false,
            eps = 1e-8,
        ).unwrap()
        assertEquals(2, unscaled.size)
        assertTrue(abs(unscaled[0] + 2.0f) < 1e-4f, "unscaled[0]=${unscaled[0]}")
        assertTrue(abs(unscaled[1] - 2.0f) < 1e-4f, "unscaled[1]=${unscaled[1]}")

        val mismatch = SynopRlMobile.grpoAdvantages(longArrayOf(1L, 2L), floatArrayOf(1.0f))
        assertTrue(mismatch.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, mismatch.errorOrNull()?.status)

        val empty = SynopRlMobile.grpoAdvantages(longArrayOf(), floatArrayOf())
        assertTrue(empty.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, empty.errorOrNull()?.status)
    }

    @Test
    fun uniformReplayBufferPushSizeAndDeterministicUseCloseWorkLive() {
        val badCap = SynopUniformReplayBuffer.create(0L)
        assertTrue(badCap.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, badCap.errorOrNull()?.status)

        lateinit var ref: SynopUniformReplayBuffer
        SynopUniformReplayBuffer.create(16L).unwrap().use { replay ->
            ref = replay
            assertEquals(0L, replay.size())

            replay.push(
                obs = floatArrayOf(0.1f, 0.2f, 0.3f),
                action = floatArrayOf(0.5f),
                reward = 1.0f,
                nextObs = floatArrayOf(0.2f, 0.3f, 0.4f),
                terminated = false,
                truncated = false,
            ).unwrap()
            assertEquals(1L, replay.size())

            replay.push(
                obs = floatArrayOf(0.2f, 0.3f, 0.4f),
                action = floatArrayOf(-0.25f),
                reward = 2.5f,
                nextObs = floatArrayOf(0.0f, 0.0f, 0.0f),
                terminated = true,
                truncated = false,
            ).unwrap()
            assertEquals(2L, replay.size())
        }

        // Idempotent close & closed-handle guard
        assertFalse(ref.delegate.isValid())
        ref.close()
        val afterClose = ref.push(
            obs = floatArrayOf(0.0f),
            action = floatArrayOf(0.0f),
            reward = 0.0f,
            nextObs = floatArrayOf(0.0f),
            terminated = false,
            truncated = false,
        )
        assertTrue(afterClose.isErr)
    }

    @Test
    fun layer4To6CatalogCountsArePositiveAndMatchLiveRustFfi() {
        val counts = SynopLayer4To6Catalog.catalogCounts().unwrap()
        assertTrue(counts.modelSymbolCount > 0, "modelSymbolCount=${counts.modelSymbolCount}")
        assertTrue(counts.serveSymbolCount > 0, "serveSymbolCount=${counts.serveSymbolCount}")
        assertTrue(counts.frameworkSymbolCount > 0, "frameworkSymbolCount=${counts.frameworkSymbolCount}")
        assertTrue(counts.rlSymbolCount > 0, "rlSymbolCount=${counts.rlSymbolCount}")

        assertEquals(138, counts.modelSymbolCount)
        assertEquals(122, counts.serveSymbolCount)
        assertEquals(17, counts.frameworkSymbolCount)
        assertEquals(141, counts.rlSymbolCount)
    }

    @Test
    fun kotlinJvmInteropRunsLiveJavaGrpoAndEnvPpoTrainersWithKotlinLambdas() {
        // 1. Live rs.synop.rl.GrpoTrainer invoked directly from Kotlin with Kotlin SAM lambdas
        val grpoSteps = AtomicInteger(0)
        val grpoDrops = AtomicInteger(0)
        val grpoCfg = GrpoConfig(
            1e-3,
            1.0,
            0.2,
            0.2,
            0.04,
            2,
            1,
            KlEstimator.K3,
            GrpoAdvantageKind.STANDARD,
            32,
            1,
            false,
        )
        val prompts = listOf(
            RolloutPrompt(1L, intArrayOf(10, 11)),
            RolloutPrompt(2L, intArrayOf(20, 21, 22)),
        )

        lateinit var grpoRef: GrpoTrainer
        GrpoTrainer.create(
            grpoCfg,
            { sid, _, _, _, _, targetLen ->
                FloatArray(targetLen) { -0.4f - 0.01f * (sid % 3L).toFloat() }
            },
            { grads, _, _, gen ->
                grpoSteps.incrementAndGet()
                var sq = 0.0
                for (row in grads) {
                    for (g in row) {
                        sq += g.toDouble() * g.toDouble()
                    }
                }
                ApplyStepOutput(sqrt(sq), gen + 1L)
            },
            { _, _, memberIdx, _ ->
                RolloutSampleOutput(
                    intArrayOf(100 + memberIdx, 101 + memberIdx, 102),
                    floatArrayOf(-0.5f, -0.6f, -0.7f),
                    floatArrayOf(-0.55f, -0.65f, -0.75f),
                    null,
                )
            },
            { sid, _, _, _, _ -> if (sid % 2L == 0L) 1.0f else 0.2f },
            { _, _, _, _, _, targetLen -> FloatArray(targetLen) { -0.5f } },
            { grpoDrops.incrementAndGet() },
        ).unwrap().use { trainer ->
            grpoRef = trainer
            assertTrue(trainer.isValid())
            val summary = trainer.step(prompts).unwrap()
            assertEquals(1L, summary.step())
            assertTrue(summary.loss().isFinite(), "non-finite GRPO loss: ${summary.loss()}")
            assertTrue(grpoSteps.get() >= 1)
            assertEquals(0, grpoDrops.get())
        }
        assertFalse(grpoRef.isValid())
        assertEquals(1, grpoDrops.get())

        // 2. Live rs.synop.rltrainers.EnvPpoTrainer invoked directly from Kotlin with Kotlin SAM lambdas
        val envPpoDrops = AtomicInteger(0)
        val envPpoWgen = AtomicLong(0L)
        val d = EnvPpoConfig.defaults()
        val envPpoCfg = EnvPpoConfig(
            d.learningRate(),
            d.maxGradNorm(),
            d.gamma(),
            d.gaeLambda(),
            d.clipRange(),
            d.vfCoef(),
            d.entropyCoef(),
            d.seed(),
            2,
            4,
            2,
            4,
            2,
            false,
        )

        lateinit var envPpoRef: EnvPpoTrainer
        EnvPpoTrainer.create(
            envPpoCfg,
            { _, actionDim -> ControlActResult(FloatArray(actionDim) { 0.1f }, -0.5f, 0.4f) },
            { _ -> 0.4f },
            { _, _ -> ControlEvalResult(-0.45f, 0.5f, 0.2f) },
            { _ -> ApplyStepResult(0.3, envPpoWgen.incrementAndGet()) },
            { envIdx, _, obsDim -> FloatArray(obsDim) { 0.25f + 0.05f * envIdx.toFloat() } },
            { _, _, obsDim -> EnvStepResult(FloatArray(obsDim) { 0.3f }, 1.0f, false, false) },
            { envPpoDrops.incrementAndGet() },
        ).unwrap().use { trainer ->
            envPpoRef = trainer
            assertTrue(trainer.isOpen())
            val summary = trainer.step().unwrap()
            assertEquals(1L, summary.step())
            assertTrue(summary.loss().isFinite(), "non-finite EnvPPO loss: ${summary.loss()}")
            assertTrue(summary.weightGeneration() >= 1L)
            assertEquals(0, envPpoDrops.get())
        }
        assertFalse(envPpoRef.isOpen())
        assertEquals(1, envPpoDrops.get())
    }
}
