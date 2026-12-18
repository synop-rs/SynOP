package rs.synop.jni;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

final class SynopJniStage4Test {

    @Test
    void modelArchitectureFamilyCountAndCatalogWorkLive() {
        int families = SynopJniBridge.modelArchitectureFamilyCount();
        assertTrue(families >= 10, "Expected builtin architecture recipes, got " + families);

        int[] modelCat = new int[SynopJniBridge.MODEL_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.modelCatalogCounts(modelCat));
        assertTrue(modelCat[0] >= 100); // exported_symbol_count
        assertEquals(families, modelCat[1]); // builtin_recipe_count matches family count
        assertTrue(modelCat[2] > 0); // quant_recipe_preset_count
        assertEquals(SynopJniBridge.SYNOP_ERR_NULL_POINTER, SynopJniBridge.modelCatalogCounts(null));
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.modelCatalogCounts(new int[4]));
    }

    @Test
    void serveSampleGreedyTokenAndCatalogWorkLive() {
        float[] logits = new float[] {-1.5f, 0.2f, 4.75f, 1.1f, -0.3f};
        int tokenId = SynopJniBridge.serveSampleGreedyToken(logits);
        assertEquals(2, tokenId);

        assertEquals(
                -SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                SynopJniBridge.serveSampleGreedyToken(null));
        assertEquals(
                -SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                SynopJniBridge.serveSampleGreedyToken(new float[0]));

        int[] serveCat = new int[SynopJniBridge.SERVE_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.serveCatalogCounts(serveCat));
        assertTrue(serveCat[11] >= 100); // pub_use_symbol_count
        assertTrue(serveCat[6] > 0); // stop_reason_count
        assertEquals(SynopJniBridge.SYNOP_ERR_NULL_POINTER, SynopJniBridge.serveCatalogCounts(null));
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.serveCatalogCounts(new int[4]));
    }

    @Test
    void frameworkAndRlCatalogsWorkLive() {
        int[] fwCat = new int[SynopJniBridge.FRAMEWORK_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.frameworkCatalogCounts(fwCat));
        assertTrue(fwCat[0] >= 17); // pub_use_symbol_count
        assertTrue(fwCat[3] > 0); // train_config_bytes
        assertEquals(SynopJniBridge.SYNOP_ERR_NULL_POINTER, SynopJniBridge.frameworkCatalogCounts(null));
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.frameworkCatalogCounts(new int[3]));

        int[] rlCat = new int[SynopJniBridge.RL_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.rlCatalogCounts(rlCat));
        assertTrue(rlCat[0] >= 100); // rl_pub_use_symbol_count
        assertTrue(rlCat[1] > 0); // loss_kernel_count
        assertTrue(rlCat[3] > 0); // trainer_family_count
        assertEquals(SynopJniBridge.SYNOP_ERR_NULL_POINTER, SynopJniBridge.rlCatalogCounts(null));
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.rlCatalogCounts(new int[3]));
    }

    @Test
    void rlGrpoAdvantagesAndUniformReplayBufferWorkLive() {
        // Two groups: group 1 -> [1.0, 3.0], group 2 -> [2.0, 2.0]
        long[] groupIds = new long[] {1L, 1L, 2L, 2L};
        float[] rewards = new float[] {1.0f, 3.0f, 2.0f, 2.0f};
        float[] adv = new float[4];
        assertEquals(
                SynopJniBridge.SYNOP_OK,
                SynopJniBridge.rlGrpoAdvantages(groupIds, rewards, true, 1e-8, adv));
        assertTrue(adv[0] < 0.0f && adv[1] > 0.0f);
        assertEquals(-adv[0], adv[1], 1e-4f);
        assertEquals(0.0f, adv[2], 1e-5f);
        assertEquals(0.0f, adv[3], 1e-5f);

        // Error checks
        assertEquals(
                SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                SynopJniBridge.rlGrpoAdvantages(null, rewards, true, 1e-8, adv));
        assertEquals(
                SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                SynopJniBridge.rlGrpoAdvantages(groupIds, new float[2], true, 1e-8, adv));

        // UniformReplayBuffer lifecycle
        assertEquals(0L, SynopJniBridge.rlUniformReplayCreate(0L));
        assertEquals(-1L, SynopJniBridge.rlUniformReplayLen(0L));
        SynopJniBridge.rlUniformReplayFree(0L); // no-op

        long replay = SynopJniBridge.rlUniformReplayCreate(8L);
        assertTrue(replay != 0L);
        try {
            assertEquals(0L, SynopJniBridge.rlUniformReplayLen(replay));
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.rlUniformReplayPush(
                            replay,
                            new float[] {0.1f, 0.2f, 0.3f},
                            new float[] {0.5f},
                            1.25f,
                            new float[] {0.2f, 0.3f, 0.4f},
                            false,
                            false));
            assertEquals(1L, SynopJniBridge.rlUniformReplayLen(replay));

            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.rlUniformReplayPush(
                            replay,
                            new float[] {0.2f, 0.3f, 0.4f},
                            new float[] {-0.5f},
                            2.5f,
                            new float[] {0.0f, 0.0f, 0.0f},
                            true,
                            false));
            assertEquals(2L, SynopJniBridge.rlUniformReplayLen(replay));

            assertEquals(
                    SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                    SynopJniBridge.rlUniformReplayPush(
                            0L, new float[] {0.1f}, new float[] {0.2f}, 0.0f, new float[] {0.3f}, false, false));
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                    SynopJniBridge.rlUniformReplayPush(
                            replay, null, new float[] {0.2f}, 0.0f, new float[] {0.3f}, false, false));
        } finally {
            SynopJniBridge.rlUniformReplayFree(replay);
        }
    }

    @Test
    void rlSyncVecEnvJavaVmCallbackBridgeWorksLive() {
        final int numEnvs = 3;
        final int obsDim = 4;
        final int actionDim = 2;

        final int[] stepCounts = new int[numEnvs];
        final float[] positions = new float[numEnvs];
        final int[] resetCounts = new int[numEnvs];
        final boolean[] throwOnStep = new boolean[] {false};
        final int[] customStepStatus = new int[] {SynopJniBridge.SYNOP_OK};

        SynopEnvCallback callback = new SynopEnvCallback() {
            @Override
            public int onReset(int envIndex, boolean hasSeed, long seed, float[] outObs) {
                resetCounts[envIndex]++;
                stepCounts[envIndex] = 0;
                positions[envIndex] = hasSeed ? (float) seed : (float) (envIndex + 1);
                outObs[0] = positions[envIndex];
                outObs[1] = (float) envIndex;
                outObs[2] = 0.0f;
                outObs[3] = hasSeed ? 1.0f : 0.0f;
                return SynopJniBridge.SYNOP_OK;
            }

            @Override
            public int onStep(
                    int envIndex,
                    float[] action,
                    float[] outObs,
                    float[] outRewardAndFlags
            ) {
                if (throwOnStep[0]) {
                    throw new IllegalStateException("simulated callback exception on env " + envIndex);
                }
                if (customStepStatus[0] != SynopJniBridge.SYNOP_OK) {
                    return customStepStatus[0];
                }
                stepCounts[envIndex]++;
                positions[envIndex] += action[0] - 0.5f * action[1];
                outObs[0] = positions[envIndex];
                outObs[1] = (float) envIndex;
                outObs[2] = (float) stepCounts[envIndex];
                outObs[3] = action[0] + action[1];

                float reward = action[0] * 2.0f + action[1] + (float) envIndex;
                boolean terminated = (envIndex == 0 && stepCounts[envIndex] == 5);
                boolean truncated = (envIndex == 2 && stepCounts[envIndex] == 10);
                outRewardAndFlags[OUT_REWARD_INDEX] = reward;
                outRewardAndFlags[OUT_TERMINATED_INDEX] = terminated ? 1.0f : 0.0f;
                outRewardAndFlags[OUT_TRUNCATED_INDEX] = truncated ? 1.0f : 0.0f;
                return SynopJniBridge.SYNOP_OK;
            }
        };

        // Argument validation and null-handle checks
        long[] outHandle = new long[1];
        assertEquals(
                SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                SynopJniBridge.rlSyncVecEnvCreate(numEnvs, obsDim, actionDim, null, outHandle));
        assertEquals(0L, outHandle[0]);
        assertEquals(
                SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                SynopJniBridge.rlSyncVecEnvCreate(numEnvs, obsDim, actionDim, callback, null));
        assertEquals(
                SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                SynopJniBridge.rlSyncVecEnvCreate(0, obsDim, actionDim, callback, outHandle));
        assertEquals(0L, outHandle[0]);
        assertEquals(
                SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                SynopJniBridge.rlSyncVecEnvResetAll(0L, true, 1L, new float[numEnvs * obsDim]));
        SynopJniBridge.rlSyncVecEnvFree(0L); // no-op

        assertEquals(
                SynopJniBridge.SYNOP_OK,
                SynopJniBridge.rlSyncVecEnvCreate(numEnvs, obsDim, actionDim, callback, outHandle));
        long handle = outHandle[0];
        assertTrue(handle != 0L);

        try {
            float[] obsFlat = new float[numEnvs * obsDim];
            float[] actionsFlat = new float[numEnvs * actionDim];
            float[] rewards = new float[numEnvs];
            byte[] terminated = new byte[numEnvs];
            byte[] truncated = new byte[numEnvs];

            // Short buffer checks
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                    SynopJniBridge.rlSyncVecEnvResetAll(handle, true, 100L, new float[2]));
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                    SynopJniBridge.rlSyncVecEnvStepAll(
                            handle, new float[2], obsFlat, rewards, terminated, truncated));

            // Initial resetAll with deterministic seed 100 -> env seeds 100, 101, 102
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.rlSyncVecEnvResetAll(handle, true, 100L, obsFlat));
            for (int e = 0; e < numEnvs; e++) {
                int base = e * obsDim;
                assertEquals(100.0f + e, obsFlat[base], 1e-5f);
                assertEquals((float) e, obsFlat[base + 1], 1e-5f);
                assertEquals(0.0f, obsFlat[base + 2], 1e-5f);
                assertEquals(1.0f, obsFlat[base + 3], 1e-5f);
                assertEquals(1, resetCounts[e]);
            }

            // 50 consecutive stepAll iterations: proves zero JNI local-ref leak,
            // deterministic obs/rewards/done flags, and real SyncVecEnv auto-reset.
            int env0Terminations = 0;
            int env2Truncations = 0;
            for (int iter = 1; iter <= 50; iter++) {
                for (int e = 0; e < numEnvs; e++) {
                    actionsFlat[e * actionDim] = 1.0f + 0.1f * e;
                    actionsFlat[e * actionDim + 1] = 0.5f;
                }
                assertEquals(
                        SynopJniBridge.SYNOP_OK,
                        SynopJniBridge.rlSyncVecEnvStepAll(
                                handle, actionsFlat, obsFlat, rewards, terminated, truncated));

                for (int e = 0; e < numEnvs; e++) {
                    float a0 = actionsFlat[e * actionDim];
                    float a1 = actionsFlat[e * actionDim + 1];
                    float expectedReward = a0 * 2.0f + a1 + (float) e;
                    assertEquals(expectedReward, rewards[e], 1e-5f);
                    int base = e * obsDim;
                    assertEquals((float) e, obsFlat[base + 1], 1e-5f);
                    assertEquals(a0 + a1, obsFlat[base + 3], 1e-5f);
                }

                boolean expectEnv0Term = (iter % 5 == 0);
                boolean expectEnv2Trunc = (iter % 10 == 0);
                assertEquals((byte) (expectEnv0Term ? 1 : 0), terminated[0]);
                assertEquals((byte) 0, truncated[0]);
                assertEquals((byte) 0, terminated[1]);
                assertEquals((byte) 0, truncated[1]);
                assertEquals((byte) 0, terminated[2]);
                assertEquals((byte) (expectEnv2Trunc ? 1 : 0), truncated[2]);

                if (expectEnv0Term) {
                    env0Terminations++;
                    assertEquals(0, stepCounts[0]); // auto-reset inside SyncVecEnv
                }
                if (expectEnv2Trunc) {
                    env2Truncations++;
                    assertEquals(0, stepCounts[2]); // auto-reset inside SyncVecEnv
                }
            }
            assertEquals(10, env0Terminations);
            assertEquals(5, env2Truncations);
            assertEquals(1 + 10, resetCounts[0]);
            assertEquals(1, resetCounts[1]);
            assertEquals(1 + 5, resetCounts[2]);
            assertEquals(50, stepCounts[1]);

            // Callback exception propagation -> ExceptionCheck + ExceptionClear -> SYNOP_ERR_RL
            throwOnStep[0] = true;
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_RL,
                    SynopJniBridge.rlSyncVecEnvStepAll(
                            handle, actionsFlat, obsFlat, rewards, terminated, truncated));

            // Subsequent call succeeds cleanly (no lingering JVM exception)
            throwOnStep[0] = false;
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.rlSyncVecEnvStepAll(
                            handle, actionsFlat, obsFlat, rewards, terminated, truncated));

            // Non-zero status code propagation from Java callback
            customStepStatus[0] = SynopJniBridge.SYNOP_ERR_NON_FINITE;
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_NON_FINITE,
                    SynopJniBridge.rlSyncVecEnvStepAll(
                            handle, actionsFlat, obsFlat, rewards, terminated, truncated));
            customStepStatus[0] = SynopJniBridge.SYNOP_OK;
        } finally {
            SynopJniBridge.rlSyncVecEnvFree(handle);
        }
    }
}
