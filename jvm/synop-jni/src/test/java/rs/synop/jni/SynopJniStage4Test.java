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
}
