using System;
using System.Runtime.CompilerServices;
using System.Text.Json;
using SynOP.Native;
using SynOP.Safety;
using SynOP.Translate;
using Xunit;

namespace SynOP.Tests
{
    public sealed class TranslateTests
    {
        private const string TinyLlamaConfigJson = @"{
            ""model_type"": ""llama"",
            ""architectures"": [""LlamaForCausalLM""],
            ""vocab_size"": 128,
            ""hidden_size"": 32,
            ""intermediate_size"": 64,
            ""num_hidden_layers"": 2,
            ""num_attention_heads"": 4,
            ""num_key_value_heads"": 2,
            ""rms_norm_eps"": 1e-6,
            ""rope_theta"": 10000.0,
            ""tie_word_embeddings"": true
        }";

        [Fact]
        public void TranslatePodSizesMatchC99StaticAsserts()
        {
            Assert.Equal(48, Unsafe.SizeOf<SynopEquivalenceReport>());
            Assert.Equal(32, Unsafe.SizeOf<SynopHubCertSummary>());
        }

        [Fact]
        public void CatalogsHfIngestTranspileWeaveAllAndWeightPlanWorkEndToEnd()
        {
            // 1. SupportedDialectsJson (all 7 dialects)
            string dialectsJson = SynopTranslationHub.SupportedDialectsJson().Unwrap();
            string[] expectedDialects =
            {
                "synop_rust",
                "synop_python",
                "pytorch",
                "huggingface",
                "jax_flax_linen",
                "jax_flax_nnx",
                "jax_pure",
            };
            using (JsonDocument doc = JsonDocument.Parse(dialectsJson))
            {
                Assert.Equal(JsonValueKind.Array, doc.RootElement.ValueKind);
                Assert.Equal(7, doc.RootElement.GetArrayLength());
            }
            foreach (string dialect in expectedDialects)
            {
                Assert.Contains(dialect, dialectsJson);
            }

            // 2. SupportedHfFamiliesJson
            string familiesJson = SynopTranslationHub.SupportedHfFamiliesJson().Unwrap();
            using (JsonDocument doc = JsonDocument.Parse(familiesJson))
            {
                Assert.Equal(JsonValueKind.Array, doc.RootElement.ValueKind);
                Assert.True(doc.RootElement.GetArrayLength() >= 9);
            }
            foreach (string family in new[] { "llama", "qwen3", "gemma3", "deepseek_v3", "mixtral", "mamba2", "vit", "whisper", "flux" })
            {
                Assert.Contains(family, familiesJson);
            }

            // 3. IngestHfConfig (explicit model name & default null model name)
            string irNamed = SynopTranslationHub.IngestHfConfig(TinyLlamaConfigJson, "TinyLlamaCSharp").Unwrap();
            Assert.Contains("\"name\":\"TinyLlamaCSharp\"", irNamed);
            Assert.Contains("\"architecture_family\":\"llama\"", irNamed);

            string irDefault = SynopTranslationHub.IngestHfConfig(TinyLlamaConfigJson).Unwrap();
            Assert.Contains("\"name\":\"LlamaForCausalLM\"", irDefault);

            // 5. TranspileIr (Canonical IR -> HuggingFace)
            string hfReceipt = SynopTranslationHub.TranspileIr(irNamed, "huggingface").Unwrap();
            using (JsonDocument doc = JsonDocument.Parse(hfReceipt))
            {
                Assert.Equal("huggingface", doc.RootElement.GetProperty("target_dialect").GetString());
                Assert.True(doc.RootElement.GetProperty("extra_files").TryGetProperty("config.json", out _));
            }

            // 6. TranspileHfConfig (HF config -> Flax Linen directly)
            string flaxReceipt = SynopTranslationHub
                .TranspileHfConfig(TinyLlamaConfigJson, "jax_flax_linen", "TinyLlamaFlaxCSharp")
                .Unwrap();
            using (JsonDocument doc = JsonDocument.Parse(flaxReceipt))
            {
                Assert.Equal("jax_flax_linen", doc.RootElement.GetProperty("target_dialect").GetString());
                string code = doc.RootElement.GetProperty("code").GetString() ?? string.Empty;
                Assert.Contains("flax.linen", code);
            }
            Assert.Contains("transpose_2d", flaxReceipt);

            // 7. WeaveAll (single purification -> all 7 dialects)
            string wovenJson = SynopTranslationHub.WeaveAll(irNamed).Unwrap();
            using (JsonDocument doc = JsonDocument.Parse(wovenJson))
            {
                JsonElement targets = doc.RootElement.GetProperty("targets");
                foreach (string dialect in expectedDialects)
                {
                    Assert.True(targets.TryGetProperty(dialect, out JsonElement entry), $"Missing woven target: {dialect}");
                    Assert.Equal(dialect, entry.GetProperty("target_dialect").GetString());
                    Assert.False(string.IsNullOrWhiteSpace(entry.GetProperty("code").GetString()));
                }
            }

            // 8. BuildWeightPlan (JSON plan + standalone Python safetensors script)
            WeightPlanResult weightPlan = SynopTranslationHub.BuildWeightPlan(irNamed, "jax_flax_linen").Unwrap();
            Assert.Contains("\"target_dialect\":\"jax_flax_linen\"", weightPlan.PlanJson);
            Assert.Contains("transpose_2d", weightPlan.PlanJson);
            Assert.Contains("from safetensors.numpy import load_file, save_file", weightPlan.PythonScript);
            Assert.Contains("def remap_weights(", weightPlan.PythonScript);
        }

        [Fact]
        public void PurifyAndVerifyRewritesInplaceOpsAndStatefulRng()
        {
            const string impureIr = @"{
                ""schema_version"": 1,
                ""name"": ""ImpureCSharpBlock"",
                ""source_dialect"": ""pytorch"",
                ""architecture_family"": ""custom"",
                ""inputs"": [{""name"": ""x"", ""shape"": [-1, 8], ""dtype"": ""f32""}],
                ""outputs"": [{""name"": ""out"", ""shape"": [-1, 8], ""dtype"": ""f32""}],
                ""layers"": [],
                ""nodes"": [
                    {""id"": ""n0"", ""inputs"": [""x""], ""output_shape"": [-1, 8], ""output_dtype"": ""f32"", ""mask_safe"": false, ""op"": ""inplace_flagged"", ""original_op"": ""relu_""},
                    {""id"": ""noise"", ""inputs"": [], ""output_shape"": [1, 8], ""output_dtype"": ""f32"", ""mask_safe"": false, ""op"": ""random_normal"", ""prng_key"": """", ""shape"": [1, 8]},
                    {""id"": ""out"", ""inputs"": [""n0"", ""noise""], ""output_shape"": [-1, 8], ""output_dtype"": ""f32"", ""mask_safe"": false, ""op"": ""add""}
                ],
                ""params"": [],
                ""metadata"": {},
                ""rewrites"": []
            }";

            string reportJson = SynopTranslationHub.PurifyAndVerify(impureIr).Unwrap();
            using JsonDocument doc = JsonDocument.Parse(reportJson);
            Assert.True(doc.RootElement.GetProperty("passed").GetBoolean());
            Assert.Equal(2, doc.RootElement.GetProperty("rewrites_applied").GetInt32());
            Assert.Equal(JsonValueKind.Object, doc.RootElement.GetProperty("purified_model").ValueKind);
            Assert.Contains("inplace_to_ssa", reportJson);
            Assert.Contains("stateful_rng_to_philox", reportJson);
        }

        [Fact]
        public void WeightLayoutKernelsRoundTripExactly()
        {
            // 9. 2D Transpose [3, 4] -> [4, 3] -> [3, 4]
            float[] mat2d = new float[12];
            for (int i = 0; i < mat2d.Length; i++)
            {
                mat2d[i] = i * 0.5f - 1.25f;
            }
            float[] t2d = SynopTranslationHub.Transpose2dF32(mat2d, 3, 4).Unwrap();
            Assert.Equal(12, t2d.Length);
            Assert.Equal(mat2d[2 * 4 + 1], t2d[1 * 3 + 2]);
            float[] rt2d = SynopTranslationHub.Transpose2dF32(t2d, 4, 3).Unwrap();
            Assert.Equal(mat2d, rt2d);

            // 10 & 11. 4D Conv2d OIHW [2, 3, 2, 2] <-> HWIO [2, 2, 3, 2]
            float[] conv = new float[24];
            for (int i = 0; i < conv.Length; i++)
            {
                conv[i] = i + 1.0f;
            }
            float[] hwio = SynopTranslationHub.TransposeOihwToHwioF32(conv, 2, 3, 2, 2).Unwrap();
            Assert.Equal(24, hwio.Length);
            Assert.NotEqual(conv, hwio);
            float[] oihw = SynopTranslationHub.TransposeHwioToOihwF32(hwio, 2, 2, 3, 2).Unwrap();
            Assert.Equal(conv, oihw);

            // 12 & 13. QKV Fuse <-> Split (GQA: qDim=4, kDim=2, vDim=2, inDim=3)
            const int qDim = 4;
            const int kDim = 2;
            const int vDim = 2;
            const int inDim = 3;
            float[] q = new float[qDim * inDim];
            float[] k = new float[kDim * inDim];
            float[] v = new float[vDim * inDim];
            for (int i = 0; i < q.Length; i++) q[i] = 10.0f + i;
            for (int i = 0; i < k.Length; i++) k[i] = 100.0f + i;
            for (int i = 0; i < v.Length; i++) v[i] = 200.0f + i;

            float[] fused = SynopTranslationHub.FuseQkvF32(q, k, v, qDim, kDim, vDim, inDim).Unwrap();
            Assert.Equal((qDim + kDim + vDim) * inDim, fused.Length);
            SplitQkvResult split = SynopTranslationHub.SplitFusedQkvF32(fused, qDim, kDim, vDim, inDim).Unwrap();
            Assert.Equal(q, split.Q);
            Assert.Equal(k, split.K);
            Assert.Equal(v, split.V);

            // 14 & 15. RoPE interleaved <-> split-half (numHeads=2, headDim=4, inDim=3)
            const int numHeads = 2;
            const int headDim = 4;
            const int ropeInDim = 3;
            float[] rope = new float[numHeads * headDim * ropeInDim];
            for (int i = 0; i < rope.Length; i++)
            {
                rope[i] = i * 0.25f;
            }
            float[] half = SynopTranslationHub.RopeInterleavedToHalfF32(rope, numHeads, headDim, ropeInDim).Unwrap();
            Assert.Equal(rope.Length, half.Length);
            Assert.NotEqual(rope, half);
            float[] back = SynopTranslationHub.RopeHalfToInterleavedF32(half, numHeads, headDim, ropeInDim).Unwrap();
            Assert.Equal(rope, back);
        }

        [Fact]
        public void VerifyEquivalenceAndCertifyModelHubWorkEndToEnd()
        {
            // 16. VerifyEquivalenceF32: pass, fail, and NaN
            float[] a = { 1.0f, -2.0f, 3.5f, 0.25f };
            float[] bClose = { 1.00001f, -1.99999f, 3.50002f, 0.250001f };
            EquivalenceReport eqOk = SynopTranslationHub.VerifyEquivalenceF32(a, bClose, 1e-4, 1e-5).Unwrap();
            Assert.True(eqOk.Passed);
            Assert.Equal(4UL, eqOk.NumElements);
            Assert.Equal(0UL, eqOk.NonFiniteCount);
            Assert.True(eqOk.CosineSimilarity > 0.999999);

            float[] bFar = { 1.5f, -2.0f, 3.5f, 0.25f };
            EquivalenceReport eqFail = SynopTranslationHub.VerifyEquivalenceF32(a, bFar, 1e-4, 1e-5).Unwrap();
            Assert.False(eqFail.Passed);
            Assert.True(eqFail.MaxAbsErr > 0.49);

            float[] bNan = { 1.0f, float.NaN, 3.5f, 0.25f };
            EquivalenceReport eqNan = SynopTranslationHub.VerifyEquivalenceF32(a, bNan, 1e-2, 1e-2).Unwrap();
            Assert.False(eqNan.Passed);
            Assert.Equal(1UL, eqNan.NonFiniteCount);

            // 17. CertifyModelHub across batch dims {1, 2, 4} (with JSON and with includeJson = false)
            const string certIr = @"{
                ""schema_version"": 1,
                ""name"": ""TinySwiGluCSharpCert"",
                ""source_dialect"": ""synop_rust"",
                ""architecture_family"": ""mlp"",
                ""inputs"": [{""name"": ""x"", ""shape"": [-1, 8], ""dtype"": ""f32""}],
                ""outputs"": [{""name"": ""out"", ""shape"": [-1, 4], ""dtype"": ""f32""}],
                ""layers"": [
                    {""name"": ""norm"", ""kind"": ""rmsnorm"", ""dim"": 8, ""eps"": 1e-6},
                    {""name"": ""mlp"", ""kind"": ""swiglu_mlp"", ""hidden_size"": 8, ""intermediate_size"": 16, ""bias"": false},
                    {""name"": ""proj"", ""kind"": ""linear"", ""in_features"": 8, ""out_features"": 4, ""bias"": true}
                ],
                ""nodes"": [
                    {""id"": ""h0"", ""inputs"": [""x""], ""output_shape"": [-1, 8], ""output_dtype"": ""f32"", ""mask_safe"": false, ""op"": ""call_layer"", ""layer_name"": ""norm""},
                    {""id"": ""h1"", ""inputs"": [""h0""], ""output_shape"": [-1, 8], ""output_dtype"": ""f32"", ""mask_safe"": false, ""op"": ""call_layer"", ""layer_name"": ""mlp""},
                    {""id"": ""h2"", ""inputs"": [""x"", ""h1""], ""output_shape"": [-1, 8], ""output_dtype"": ""f32"", ""mask_safe"": false, ""op"": ""residual_add""},
                    {""id"": ""out"", ""inputs"": [""h2""], ""output_shape"": [-1, 4], ""output_dtype"": ""f32"", ""mask_safe"": false, ""op"": ""call_layer"", ""layer_name"": ""proj""}
                ],
                ""params"": [],
                ""metadata"": {},
                ""rewrites"": []
            }";

            int[] batchDims = { 1, 2, 4 };
            HubCertResult cert = SynopTranslationHub.CertifyModelHub(certIr, batchDims, seed: 1337UL, includeJson: true).Unwrap();
            Assert.True(cert.Certified);
            Assert.True(cert.AllFinite);
            Assert.True(cert.GradCheckPassed);
            Assert.False(cert.NormHasCritical);
            Assert.Equal(3UL, cert.DimsTestedCount);
            Assert.True(cert.GradMaxRelErr < 1e-4);
            Assert.NotNull(cert.ReportJson);
            Assert.Contains("\"dims_tested\":[1,2,4]", cert.ReportJson!);
            Assert.Contains("\"all_finite\":true", cert.ReportJson!);
            Assert.Contains("\"grad_check_passed\":true", cert.ReportJson!);

            HubCertResult certNoJson = SynopTranslationHub.CertifyModelHub(certIr, batchDims, seed: 1337UL, includeJson: false).Unwrap();
            Assert.True(certNoJson.Certified);
            Assert.Equal(3UL, certNoJson.DimsTestedCount);
            Assert.Null(certNoJson.ReportJson);
        }

        [Fact]
        public void RewriteRegistryRoutesSymbolsAndKwargsThroughHub()
        {
            // 18. ListRewriteOpsJson
            string opsJson = SynopTranslationHub.ListRewriteOpsJson().Unwrap();
            using (JsonDocument doc = JsonDocument.Parse(opsJson))
            {
                Assert.Equal(JsonValueKind.Array, doc.RootElement.ValueKind);
                Assert.True(doc.RootElement.GetArrayLength() >= 4);
            }
            Assert.Contains("synop::layer::linear", opsJson);
            Assert.Contains("synop::op::silu", opsJson);
            Assert.Contains("synop::inplace::relu", opsJson);
            Assert.Contains("synop::rng::randn", opsJson);

            // 19. TranslateSymbolThroughHubJson
            string siluRule = SynopTranslationHub
                .TranslateSymbolThroughHubJson("pytorch", "F.silu", "jax_flax_linen")
                .Unwrap();
            using (JsonDocument doc = JsonDocument.Parse(siluRule))
            {
                Assert.Equal("synop::op::silu", doc.RootElement.GetProperty("canonical_op").GetString());
                Assert.Equal("jnn.silu", doc.RootElement.GetProperty("target_expr").GetString());
            }

            string reluInplaceRule = SynopTranslationHub
                .TranslateSymbolThroughHubJson("pytorch", "relu_", "jax_flax_linen")
                .Unwrap();
            using (JsonDocument doc = JsonDocument.Parse(reluInplaceRule))
            {
                Assert.True(doc.RootElement.GetProperty("purifies_inplace").GetBoolean());
                Assert.Equal("synop::op::relu", doc.RootElement.GetProperty("purified_op").GetString());
            }

            string rngRule = SynopTranslationHub
                .TranslateSymbolThroughHubJson("pytorch", "torch.randn", "jax_flax_linen")
                .Unwrap();
            using (JsonDocument doc = JsonDocument.Parse(rngRule))
            {
                Assert.True(doc.RootElement.GetProperty("requires_rng_key").GetBoolean());
            }

            SynopResult<string> unknownSym = SynopTranslationHub
                .TranslateSymbolThroughHubJson("pytorch", "nonexistent_op_xyz", "jax_flax_linen");
            Assert.True(unknownSym.IsErr);
            Assert.Equal(SynopStatus.ErrInvalidArg, unknownSym.Error.Code);

            // 20. TranslateKwargThroughHubJson
            string dimProj = SynopTranslationHub
                .TranslateKwargThroughHubJson("pytorch", "synop::op::softmax", "dim", "jax_flax_linen")
                .Unwrap();
            using (JsonDocument doc = JsonDocument.Parse(dimProj))
            {
                Assert.Equal("axis", doc.RootElement.GetProperty("canonical_kwarg").GetString());
                Assert.Equal("axis", doc.RootElement.GetProperty("target_kwarg").GetString());
                Assert.False(doc.RootElement.GetProperty("dropped").GetBoolean());
            }

            string inFeatProj = SynopTranslationHub
                .TranslateKwargThroughHubJson("pytorch", "synop::layer::linear", "in_features", "jax_flax_linen")
                .Unwrap();
            using (JsonDocument doc = JsonDocument.Parse(inFeatProj))
            {
                Assert.True(doc.RootElement.GetProperty("dropped").GetBoolean());
                Assert.Equal(JsonValueKind.Null, doc.RootElement.GetProperty("target_kwarg").ValueKind);
            }

            string epsProj = SynopTranslationHub
                .TranslateKwargThroughHubJson("pytorch", "synop::layer::layernorm", "eps", "jax_flax_linen")
                .Unwrap();
            using (JsonDocument doc = JsonDocument.Parse(epsProj))
            {
                Assert.Equal("epsilon", doc.RootElement.GetProperty("target_kwarg").GetString());
            }
        }
    }
}
