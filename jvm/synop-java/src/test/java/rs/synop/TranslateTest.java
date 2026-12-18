package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import org.junit.jupiter.api.Test;
import rs.synop.nativeabi.NativeTranslate;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.translate.EquivalenceReport;
import rs.synop.translate.HubCertResult;
import rs.synop.translate.SplitQkvResult;
import rs.synop.translate.SynopTranslate;
import rs.synop.translate.WeightPlanResult;

class TranslateTest {

    private static final String TINY_LLAMA_HF_CONFIG = """
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": true
            }
            """;

    private static final String IMPURE_IR_JSON = """
            {
                "schema_version": 1,
                "name": "ImpureBlockJava",
                "source_dialect": "pytorch",
                "architecture_family": "custom",
                "inputs": [{"name": "x", "shape": [-1, 8], "dtype": "f32"}],
                "outputs": [{"name": "out", "shape": [-1, 8], "dtype": "f32"}],
                "layers": [],
                "nodes": [
                    {"id": "n0", "inputs": ["x"], "output_shape": [-1, 8], "output_dtype": "f32", "mask_safe": false, "op": "inplace_flagged", "original_op": "relu_"},
                    {"id": "noise", "inputs": [], "output_shape": [1, 8], "output_dtype": "f32", "mask_safe": false, "op": "random_normal", "prng_key": "", "shape": [1, 8]},
                    {"id": "out", "inputs": ["n0", "noise"], "output_shape": [-1, 8], "output_dtype": "f32", "mask_safe": false, "op": "add"}
                ],
                "params": [],
                "metadata": {},
                "rewrites": []
            }
            """;

    private static final String CERT_SWIGLU_IR_JSON = """
            {
                "schema_version": 1,
                "name": "TinySwiGluJavaCert",
                "source_dialect": "synop_rust",
                "architecture_family": "mlp",
                "inputs": [{"name": "x", "shape": [-1, 8], "dtype": "f32"}],
                "outputs": [{"name": "out", "shape": [-1, 4], "dtype": "f32"}],
                "layers": [
                    {"name": "norm", "kind": "rmsnorm", "dim": 8, "eps": 1e-6},
                    {"name": "mlp", "kind": "swiglu_mlp", "hidden_size": 8, "intermediate_size": 16, "bias": false},
                    {"name": "proj", "kind": "linear", "in_features": 8, "out_features": 4, "bias": true}
                ],
                "nodes": [
                    {"id": "h0", "inputs": ["x"], "output_shape": [-1, 8], "output_dtype": "f32", "mask_safe": false, "op": "call_layer", "layer_name": "norm"},
                    {"id": "h1", "inputs": ["h0"], "output_shape": [-1, 8], "output_dtype": "f32", "mask_safe": false, "op": "call_layer", "layer_name": "mlp"},
                    {"id": "h2", "inputs": ["x", "h1"], "output_shape": [-1, 8], "output_dtype": "f32", "mask_safe": false, "op": "residual_add"},
                    {"id": "out", "inputs": ["h2"], "output_shape": [-1, 4], "output_dtype": "f32", "mask_safe": false, "op": "call_layer", "layer_name": "proj"}
                ],
                "params": [],
                "metadata": {},
                "rewrites": []
            }
            """;

    @Test
    void abiPodLayoutsAndAll20DowncallsMatchC99Header() throws Throwable {
        // Exact POD sizes & alignments matching SYNOP_STATIC_ASSERT in synop_c_translate.h
        assertEquals(48L, NativeTranslate.EQUIVALENCE_REPORT_LAYOUT.byteSize());
        assertEquals(8L, NativeTranslate.EQUIVALENCE_REPORT_LAYOUT.byteAlignment());
        assertEquals(32L, NativeTranslate.HUB_CERT_SUMMARY_LAYOUT.byteSize());
        assertEquals(8L, NativeTranslate.HUB_CERT_SUMMARY_LAYOUT.byteAlignment());

        // String releaser + all 20 synop_translate_* MethodHandles resolved against libsynop_ffi
        assertNotNull(NativeTranslate.SYNOP_STRING_FREE);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_SUPPORTED_DIALECTS_JSON);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_SUPPORTED_HF_FAMILIES_JSON);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_INGEST_HF_CONFIG);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_PURIFY_AND_VERIFY);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_TRANSPILE_IR);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_TRANSPILE_HF_CONFIG);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_WEAVE_ALL);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_BUILD_WEIGHT_PLAN);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_TRANSPOSE_2D_F32);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_TRANSPOSE_OIHW_TO_HWIO_F32);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_TRANSPOSE_HWIO_TO_OIHW_F32);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_SPLIT_FUSED_QKV_F32);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_FUSE_QKV_F32);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_ROPE_INTERLEAVED_TO_HALF_F32);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_ROPE_HALF_TO_INTERLEAVED_F32);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_VERIFY_EQUIVALENCE_F32);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_CERTIFY_MODEL_HUB);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_LIST_REWRITE_OPS_JSON);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_SYMBOL_THROUGH_HUB_JSON);
        assertNotNull(NativeTranslate.SYNOP_TRANSLATE_KWARG_THROUGH_HUB_JSON);

        // NULL-safe synop_string_free(NULL)
        NativeTranslate.SYNOP_STRING_FREE.invokeExact(MemorySegment.NULL);
    }

    @Test
    void catalogsHfLlamaIngestTranspileWeaveAllAndWeightPlan() {
        String dialects = SynopTranslate.supportedDialectsJson().unwrap();
        for (String d : new String[] {
            "synop_rust",
            "synop_python",
            "pytorch",
            "huggingface",
            "jax_flax_linen",
            "jax_flax_nnx",
            "jax_pure",
        }) {
            assertTrue(dialects.contains(d), "Expected dialect: " + d);
        }

        String families = SynopTranslate.supportedHfFamiliesJson().unwrap();
        for (String fam : new String[] {
            "llama", "qwen3", "gemma3", "deepseek_v3", "mixtral", "mamba2", "vit", "whisper", "flux"
        }) {
            assertTrue(families.contains(fam), "Expected HF family: " + fam);
        }

        // Ingest HF Llama config with override name and with default (null) name
        String ir = SynopTranslate.ingestHfConfig(TINY_LLAMA_HF_CONFIG, "TinyLlamaJava").unwrap();
        assertTrue(ir.contains("\"name\":\"TinyLlamaJava\""));
        assertTrue(ir.contains("\"architecture_family\":\"llama\""));

        String irDefault = SynopTranslate.ingestHfConfig(TINY_LLAMA_HF_CONFIG).unwrap();
        assertTrue(irDefault.contains("\"name\":\"LlamaForCausalLM\""));

        // Direct HF config -> Flax Linen transpilation
        String flaxReceipt = SynopTranslate.transpileHfConfig(
                TINY_LLAMA_HF_CONFIG, "jax_flax_linen", "TinyLlamaFlax").unwrap();
        assertTrue(flaxReceipt.contains("\"target_dialect\":\"jax_flax_linen\""));
        assertTrue(flaxReceipt.contains("flax.linen"));
        assertTrue(flaxReceipt.contains("transpose_2d"));

        // Canonical IR -> HuggingFace transpilation
        String hfReceipt = SynopTranslate.transpileIr(ir, "huggingface").unwrap();
        assertTrue(hfReceipt.contains("\"target_dialect\":\"huggingface\""));
        assertTrue(hfReceipt.contains("config.json"));

        // 7-target weaveAll through the SynOP Central Hub
        String woven = SynopTranslate.weaveAll(ir).unwrap();
        assertTrue(woven.contains("\"synop_rust\":{"));
        assertTrue(woven.contains("\"synop_python\":{"));
        assertTrue(woven.contains("\"pytorch\":{"));
        assertTrue(woven.contains("\"huggingface\":{"));
        assertTrue(woven.contains("\"jax_flax_linen\":{"));
        assertTrue(woven.contains("\"jax_flax_nnx\":{"));
        assertTrue(woven.contains("\"jax_pure\":{"));

        // Build weight remap plan + Python safetensors script
        WeightPlanResult plan = SynopTranslate.buildWeightPlan(ir, "jax_flax_linen").unwrap();
        assertTrue(plan.planJson().contains("\"target_dialect\":\"jax_flax_linen\""));
        assertTrue(plan.planJson().contains("transpose_2d"));
        assertTrue(plan.pythonScript().contains("from safetensors.numpy import load_file, save_file"));
        assertTrue(plan.pythonScript().contains("def remap_weights("));
    }

    @Test
    void purifyAndVerifyRewritesInPlaceAndStatefulRng() {
        String report = SynopTranslate.purifyAndVerify(IMPURE_IR_JSON).unwrap();
        assertTrue(report.contains("\"passed\":true"));
        assertTrue(report.contains("\"rewrites_applied\":2"));
        assertTrue(report.contains("inplace_to_ssa"));
        assertTrue(report.contains("stateful_rng_to_philox"));
        assertTrue(report.contains("\"purified_model\":{"));
    }

    @Test
    void weightLayout2d4dQkvAndRopeRoundTrips() {
        // 1. 2D transpose [3, 4] -> [4, 3] -> [3, 4]
        float[] mat2d = new float[12];
        for (int i = 0; i < mat2d.length; i++) {
            mat2d[i] = i * 0.5f - 1.25f;
        }
        float[] t2d = SynopTranslate.transpose2dF32(mat2d, 3, 4).unwrap();
        assertEquals(12, t2d.length);
        assertEquals(mat2d[2 * 4 + 1], t2d[1 * 3 + 2]);
        float[] rt2d = SynopTranslate.transpose2dF32(t2d, 4, 3).unwrap();
        assertArrayEquals(mat2d, rt2d);

        // 2. 4D Conv2d OIHW [2, 3, 2, 2] <-> HWIO [2, 2, 3, 2]
        float[] conv = new float[24];
        for (int i = 0; i < conv.length; i++) {
            conv[i] = (float) (i + 1);
        }
        float[] hwio = SynopTranslate.transposeOihwToHwioF32(conv, 2, 3, 2, 2).unwrap();
        assertEquals(24, hwio.length);
        assertFalse(Arrays.equals(conv, hwio));
        float[] oihw = SynopTranslate.transposeHwioToOihwF32(hwio, 2, 2, 3, 2).unwrap();
        assertArrayEquals(conv, oihw);

        // 3. QKV fuse <-> split (GQA: qDim=4, kDim=2, vDim=2, inDim=3)
        int qDim = 4;
        int kDim = 2;
        int vDim = 2;
        int inDim = 3;
        float[] q = new float[qDim * inDim];
        float[] k = new float[kDim * inDim];
        float[] v = new float[vDim * inDim];
        for (int i = 0; i < q.length; i++) {
            q[i] = 10.0f + i;
        }
        for (int i = 0; i < k.length; i++) {
            k[i] = 100.0f + i;
        }
        for (int i = 0; i < v.length; i++) {
            v[i] = 200.0f + i;
        }

        float[] fused = SynopTranslate.fuseQkvF32(q, k, v, qDim, kDim, vDim, inDim).unwrap();
        assertEquals((qDim + kDim + vDim) * inDim, fused.length);
        SplitQkvResult split = SynopTranslate.splitFusedQkvF32(fused, qDim, kDim, vDim, inDim).unwrap();
        assertArrayEquals(q, split.q());
        assertArrayEquals(k, split.k());
        assertArrayEquals(v, split.v());

        // 4. RoPE interleaved <-> split-half (numHeads=2, headDim=4, inDim=3)
        int numHeads = 2;
        int headDim = 4;
        int ropeIn = 3;
        float[] rope = new float[numHeads * headDim * ropeIn];
        for (int i = 0; i < rope.length; i++) {
            rope[i] = i * 0.25f;
        }
        float[] half = SynopTranslate.ropeInterleavedToHalfF32(rope, numHeads, headDim, ropeIn).unwrap();
        assertEquals(rope.length, half.length);
        assertFalse(Arrays.equals(rope, half));
        float[] back = SynopTranslate.ropeHalfToInterleavedF32(half, numHeads, headDim, ropeIn).unwrap();
        assertArrayEquals(rope, back);
    }

    @Test
    void verifyEquivalenceAndCertifyModelHubAcrossBatchDims() {
        float[] a = {1.0f, -2.0f, 3.5f, 0.25f};
        float[] bClose = {1.00001f, -1.99999f, 3.50002f, 0.250001f};
        EquivalenceReport ok = SynopTranslate.verifyEquivalenceF32(a, bClose, 1e-4, 1e-5).unwrap();
        assertTrue(ok.passed());
        assertEquals(4L, ok.numElements());
        assertEquals(0L, ok.nonFiniteCount());
        assertTrue(ok.cosineSimilarity() > 0.999999);

        float[] bFar = {1.5f, -2.0f, 3.5f, 0.25f};
        EquivalenceReport fail = SynopTranslate.verifyEquivalenceF32(a, bFar, 1e-4, 1e-5).unwrap();
        assertFalse(fail.passed());
        assertTrue(fail.maxAbsErr() > 0.49);

        float[] bNan = {1.0f, Float.NaN, 3.5f, 0.25f};
        EquivalenceReport nanRep = SynopTranslate.verifyEquivalenceF32(a, bNan, 1e-2, 1e-2).unwrap();
        assertFalse(nanRep.passed());
        assertEquals(1L, nanRep.nonFiniteCount());

        // Live Central Hub certification across batch_dims = {1, 2, 4}
        long[] batchDims = {1L, 2L, 4L};
        HubCertResult cert = SynopTranslate.certifyModelHub(CERT_SWIGLU_IR_JSON, batchDims, 1337L, true).unwrap();
        assertTrue(cert.certified());
        assertTrue(cert.allFinite());
        assertTrue(cert.gradCheckPassed());
        assertFalse(cert.normHasCritical());
        assertEquals(3L, cert.dimsTestedCount());
        assertTrue(cert.gradMaxRelErr() < 1e-4);
        assertTrue(cert.reportJson().contains("\"dims_tested\":[1,2,4]"));
        assertTrue(cert.reportJson().contains("\"all_finite\":true"));
        assertTrue(cert.reportJson().contains("\"grad_check_passed\":true"));

        // Optional NULL out_json_opt path
        HubCertResult certNoJson =
                SynopTranslate.certifyModelHub(CERT_SWIGLU_IR_JSON, batchDims, 1337L, false).unwrap();
        assertTrue(certNoJson.certified());
        assertEquals("", certNoJson.reportJson());
    }

    @Test
    void rewriteRegistryHubQueriesAndErrorFirewall() {
        String ops = SynopTranslate.listRewriteOpsJson().unwrap();
        assertTrue(ops.contains("synop::layer::linear"));
        assertTrue(ops.contains("synop::op::silu"));
        assertTrue(ops.contains("synop::inplace::relu"));
        assertTrue(ops.contains("synop::rng::randn"));

        String siluRule = SynopTranslate.symbolThroughHubJson("pytorch", "F.silu", "jax_flax_linen").unwrap();
        assertTrue(siluRule.contains("\"canonical_op\":\"synop::op::silu\""));
        assertTrue(siluRule.contains("\"target_expr\":\"jnn.silu\""));

        String reluRule = SynopTranslate.symbolThroughHubJson("pytorch", "relu_", "jax_flax_linen").unwrap();
        assertTrue(reluRule.contains("\"purifies_inplace\":true"));
        assertTrue(reluRule.contains("\"purified_op\":\"synop::op::relu\""));

        String rngRule = SynopTranslate.symbolThroughHubJson("pytorch", "torch.randn", "jax_flax_linen").unwrap();
        assertTrue(rngRule.contains("\"requires_rng_key\":true"));

        SynopResult<String> unknownSym =
                SynopTranslate.symbolThroughHubJson("pytorch", "nonexistent_op_xyz", "jax_flax_linen");
        assertTrue(unknownSym.isErr());
        assertEquals(SynopStatus.ERR_INVALID_ARG, unknownSym.error().status());

        String dimProj = SynopTranslate.kwargThroughHubJson(
                "pytorch", "synop::op::softmax", "dim", "jax_flax_linen").unwrap();
        assertTrue(dimProj.contains("\"canonical_kwarg\":\"axis\""));
        assertTrue(dimProj.contains("\"target_kwarg\":\"axis\""));
        assertTrue(dimProj.contains("\"dropped\":false"));

        String inFeatProj = SynopTranslate.kwargThroughHubJson(
                "pytorch", "synop::layer::linear", "in_features", "jax_flax_linen").unwrap();
        assertTrue(inFeatProj.contains("\"dropped\":true"));
        assertTrue(inFeatProj.contains("\"target_kwarg\":null"));

        String epsProj = SynopTranslate.kwargThroughHubJson(
                "pytorch", "synop::layer::layernorm", "eps", "jax_flax_linen").unwrap();
        assertTrue(epsProj.contains("\"target_kwarg\":\"epsilon\""));

        // Null & shape mismatch guards
        SynopResult<String> nullIngest = SynopTranslate.ingestHfConfig(null);
        assertTrue(nullIngest.isErr());
        assertEquals(SynopStatus.ERR_NULL_POINTER, nullIngest.error().status());

        SynopResult<float[]> badShape = SynopTranslate.transpose2dF32(new float[5], 2, 3);
        assertTrue(badShape.isErr());
        assertEquals(SynopStatus.ERR_INVALID_ARG, badShape.error().status());
        assertNotEquals(SynopStatus.OK, badShape.error().status());
    }
}
