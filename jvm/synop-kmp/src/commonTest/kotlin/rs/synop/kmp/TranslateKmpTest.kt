package rs.synop.kmp

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class TranslateKmpTest {

    private val tinyLlamaHfConfig = """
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
    """.trimIndent()

    private val impureIrJson = """
        {
            "schema_version": 1,
            "name": "ImpureBlockKmp",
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
    """.trimIndent()

    private val certSwigluIrJson = """
        {
            "schema_version": 1,
            "name": "TinySwiGluKmpCert",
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
    """.trimIndent()

    @Test
    fun catalogsHfIngestTranspileWeaveAllAndWeightPlanWorkEndToEnd() {
        val dialects = SynopTranslateKmp.supportedDialectsJson().unwrap()
        for (d in listOf(
            "synop_rust",
            "synop_python",
            "pytorch",
            "huggingface",
            "jax_flax_linen",
            "jax_flax_nnx",
            "jax_pure",
        )) {
            assertTrue(dialects.contains(d), "Missing dialect $d")
        }

        val families = SynopTranslateKmp.supportedHfFamiliesJson().unwrap()
        assertTrue(families.contains("llama"))
        assertTrue(families.contains("qwen3"))
        assertTrue(families.contains("deepseek_v3"))

        val ir = SynopTranslateKmp.ingestHfConfig(tinyLlamaHfConfig, "TinyLlamaKmp").unwrap()
        assertTrue(ir.contains("\"name\":\"TinyLlamaKmp\""))
        assertTrue(ir.contains("\"architecture_family\":\"llama\""))

        val flaxReceipt = SynopTranslateKmp.transpileHfConfig(
            tinyLlamaHfConfig,
            "jax_flax_linen",
            "TinyLlamaKmpFlax",
        ).unwrap()
        assertTrue(flaxReceipt.contains("\"target_dialect\":\"jax_flax_linen\""))
        assertTrue(flaxReceipt.contains("flax.linen"))

        val hfReceipt = SynopTranslateKmp.transpileIr(ir, "huggingface").unwrap()
        assertTrue(hfReceipt.contains("\"target_dialect\":\"huggingface\""))
        assertTrue(hfReceipt.contains("config.json"))

        val woven = SynopTranslateKmp.weaveAll(ir).unwrap()
        for (d in listOf(
            "synop_rust",
            "synop_python",
            "pytorch",
            "huggingface",
            "jax_flax_linen",
            "jax_flax_nnx",
            "jax_pure",
        )) {
            assertTrue(woven.contains("\"$d\":{"), "Missing woven target $d")
        }

        val plan = SynopTranslateKmp.buildWeightPlan(ir, "jax_flax_linen").unwrap()
        assertTrue(plan.planJson.contains("\"target_dialect\":\"jax_flax_linen\""))
        assertTrue(plan.pythonScript.contains("def remap_weights("))
    }

    @Test
    fun purifyAndVerifyRewritesImpureNodes() {
        val report = SynopTranslateKmp.purifyAndVerify(impureIrJson).unwrap()
        assertTrue(report.contains("\"passed\":true"))
        assertTrue(report.contains("\"rewrites_applied\":2"))
        assertTrue(report.contains("inplace_to_ssa"))
        assertTrue(report.contains("stateful_rng_to_philox"))
    }

    @Test
    fun layout2d4dQkvAndRopeRoundTripsAreExact() {
        val mat2d = FloatArray(12) { it * 0.5f - 1.25f }
        val t2d = SynopTranslateKmp.transpose2dF32(mat2d, rows = 3, cols = 4).unwrap()
        assertEquals(mat2d[2 * 4 + 1], t2d[1 * 3 + 2])
        assertContentEquals(mat2d, SynopTranslateKmp.transpose2dF32(t2d, rows = 4, cols = 3).unwrap())

        val conv = FloatArray(24) { (it + 1).toFloat() }
        val hwio = SynopTranslateKmp.transposeOihwToHwioF32(conv, o = 2, i = 3, kh = 2, kw = 2).unwrap()
        assertFalse(conv.contentEquals(hwio))
        val oihw = SynopTranslateKmp.transposeHwioToOihwF32(hwio, kh = 2, kw = 2, i = 3, o = 2).unwrap()
        assertContentEquals(conv, oihw)

        val q = FloatArray(4 * 3) { 10.0f + it }
        val k = FloatArray(2 * 3) { 100.0f + it }
        val v = FloatArray(2 * 3) { 200.0f + it }
        val fused = SynopTranslateKmp.fuseQkvF32(q, k, v, qDim = 4, kDim = 2, vDim = 2, inDim = 3).unwrap()
        val split = SynopTranslateKmp.splitFusedQkvF32(fused, qDim = 4, kDim = 2, vDim = 2, inDim = 3).unwrap()
        assertContentEquals(q, split.q)
        assertContentEquals(k, split.k)
        assertContentEquals(v, split.v)

        val rope = FloatArray(2 * 4 * 3) { it * 0.25f }
        val half = SynopTranslateKmp.ropeInterleavedToHalfF32(rope, numHeads = 2, headDim = 4, inDim = 3).unwrap()
        assertFalse(rope.contentEquals(half))
        val back = SynopTranslateKmp.ropeHalfToInterleavedF32(half, numHeads = 2, headDim = 4, inDim = 3).unwrap()
        assertContentEquals(rope, back)
    }

    @Test
    fun equivalenceCertificationAndRewriteRegistryWorkEndToEnd() {
        val a = floatArrayOf(1.0f, -2.0f, 3.5f, 0.25f)
        val bClose = floatArrayOf(1.00001f, -1.99999f, 3.50002f, 0.250001f)
        val eqOk = SynopTranslateKmp.verifyEquivalenceF32(a, bClose, rtol = 1e-4, atol = 1e-5).unwrap()
        assertTrue(eqOk.passed)
        assertEquals(4L, eqOk.numElements)
        assertEquals(0L, eqOk.nonFiniteCount)
        assertTrue(eqOk.cosineSimilarity > 0.999999)

        val eqNan = SynopTranslateKmp.verifyEquivalenceF32(
            a,
            floatArrayOf(1.0f, Float.NaN, 3.5f, 0.25f),
            rtol = 1e-2,
            atol = 1e-2,
        ).unwrap()
        assertFalse(eqNan.passed)
        assertEquals(1L, eqNan.nonFiniteCount)

        val cert = SynopTranslateKmp.certifyModelHub(
            irJson = certSwigluIrJson,
            batchDims = longArrayOf(1L, 2L, 4L),
            seed = 1337L,
            includeJson = true,
        ).unwrap()
        assertTrue(cert.certified)
        assertTrue(cert.allFinite)
        assertTrue(cert.gradCheckPassed)
        assertFalse(cert.normHasCritical)
        assertEquals(3L, cert.dimsTestedCount)
        assertTrue(cert.gradMaxRelErr < 1e-4)
        assertTrue(cert.reportJson.contains("\"dims_tested\":[1,2,4]"))

        val certNoJson = SynopTranslateKmp.certifyModelHub(
            irJson = certSwigluIrJson,
            batchDims = longArrayOf(1L, 2L, 4L),
            seed = 1337L,
            includeJson = false,
        ).unwrap()
        assertTrue(certNoJson.certified)
        assertEquals("", certNoJson.reportJson)

        val ops = SynopTranslateKmp.listRewriteOpsJson().unwrap()
        assertTrue(ops.contains("synop::layer::linear"))
        assertTrue(ops.contains("synop::op::silu"))

        val siluRule = SynopTranslateKmp.symbolThroughHubJson("pytorch", "F.silu", "jax_flax_linen").unwrap()
        assertTrue(siluRule.contains("\"target_expr\":\"jnn.silu\""))

        val badSym = SynopTranslateKmp.symbolThroughHubJson("pytorch", "nonexistent_op_xyz", "jax_flax_linen")
        assertTrue(badSym.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, badSym.errorOrNull()?.status)

        val dimProj = SynopTranslateKmp.kwargThroughHubJson(
            "pytorch",
            "synop::op::softmax",
            "dim",
            "jax_flax_linen",
        ).unwrap()
        assertTrue(dimProj.contains("\"target_kwarg\":\"axis\""))
        assertTrue(dimProj.contains("\"dropped\":false"))
    }
}
