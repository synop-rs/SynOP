#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "synop/synop.hpp"

namespace {

void check_contains(const std::string& haystack, const char* needle) {
    assert(haystack.find(needle) != std::string::npos);
}

void test_catalogs_and_hf_ingest_and_weave() {
    auto dialects = synop::translate::supported_dialects_json();
    assert(dialects.has_value());
    for (const char* d : {
             "synop_rust",
             "synop_python",
             "pytorch",
             "huggingface",
             "jax_flax_linen",
             "jax_flax_nnx",
             "jax_pure",
         }) {
        check_contains(dialects.value(), d);
    }

    auto families = synop::translate::supported_hf_families_json();
    assert(families.has_value());
    for (const char* fam : {"llama", "qwen3", "gemma3", "deepseek_v3", "mixtral", "mamba2", "vit", "whisper", "flux"}) {
        check_contains(families.value(), fam);
    }

    const char* llama_cfg = R"({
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
    })";

    // Ingest HF config with override name
    auto ir = synop::translate::ingest_hf_config(llama_cfg, "TinyLlamaCpp");
    assert(ir.has_value());
    check_contains(ir.value(), "\"name\":\"TinyLlamaCpp\"");
    check_contains(ir.value(), "\"architecture_family\":\"llama\"");

    // Ingest HF config without override name (NULL model_name_opt)
    auto ir_default = synop::translate::ingest_hf_config(llama_cfg);
    assert(ir_default.has_value());
    check_contains(ir_default.value(), "\"name\":\"LlamaForCausalLM\"");

    // Direct HF config -> Flax Linen transpilation
    auto flax_receipt =
        synop::translate::transpile_hf_config(llama_cfg, "jax_flax_linen", "TinyLlamaFlax");
    assert(flax_receipt.has_value());
    check_contains(flax_receipt.value(), "\"target_dialect\":\"jax_flax_linen\"");
    check_contains(flax_receipt.value(), "flax.linen");
    check_contains(flax_receipt.value(), "transpose_2d");

    // Canonical IR -> HuggingFace transpilation (emits extra_files["config.json"])
    auto hf_receipt = synop::translate::transpile_ir(ir.value(), "huggingface");
    assert(hf_receipt.has_value());
    check_contains(hf_receipt.value(), "\"target_dialect\":\"huggingface\"");
    check_contains(hf_receipt.value(), "config.json");

    // 7-target weave_all through the SynOP Central Hub
    auto woven = synop::translate::weave_all(ir.value());
    assert(woven.has_value());
    check_contains(woven.value(), "\"synop_rust\":{");
    check_contains(woven.value(), "\"synop_python\":{");
    check_contains(woven.value(), "\"pytorch\":{");
    check_contains(woven.value(), "\"huggingface\":{");
    check_contains(woven.value(), "\"jax_flax_linen\":{");
    check_contains(woven.value(), "\"jax_flax_nnx\":{");
    check_contains(woven.value(), "\"jax_pure\":{");

    // Build weight remap plan + Python safetensors script
    auto wplan = synop::translate::build_weight_plan(ir.value(), "jax_flax_linen");
    assert(wplan.has_value());
    check_contains(wplan.value().plan_json, "\"target_dialect\":\"jax_flax_linen\"");
    check_contains(wplan.value().plan_json, "transpose_2d");
    check_contains(wplan.value().python_script, "from safetensors.numpy import load_file, save_file");
    check_contains(wplan.value().python_script, "def remap_weights(");
}

void test_purify_and_verify() {
    const char* impure_ir = R"({
        "schema_version": 1,
        "name": "ImpureBlock",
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
    })";

    auto report = synop::translate::purify_and_verify(impure_ir);
    assert(report.has_value());
    check_contains(report.value(), "\"passed\":true");
    check_contains(report.value(), "\"rewrites_applied\":2");
    check_contains(report.value(), "inplace_to_ssa");
    check_contains(report.value(), "stateful_rng_to_philox");
    check_contains(report.value(), "\"purified_model\":{");
}

void test_weight_layout_roundtrips() {
    // 1. 2D transpose [3, 4] -> [4, 3] -> [3, 4]
    std::vector<float> mat2d(12);
    for (size_t i = 0; i < mat2d.size(); ++i) {
        mat2d[i] = static_cast<float>(i) * 0.5f - 1.25f;
    }
    auto t2d = synop::translate::transpose_2d_f32(mat2d, 3, 4);
    assert(t2d.has_value());
    assert(t2d.value().size() == 12);
    assert(t2d.value()[1 * 3 + 2] == mat2d[2 * 4 + 1]);
    auto rt2d = synop::translate::transpose_2d_f32(t2d.value(), 4, 3);
    assert(rt2d.has_value());
    assert(rt2d.value() == mat2d);

    // 2. 4D Conv2d OIHW [2, 3, 2, 2] <-> HWIO [2, 2, 3, 2]
    std::vector<float> conv(24);
    for (size_t i = 0; i < conv.size(); ++i) {
        conv[i] = static_cast<float>(i + 1);
    }
    auto hwio = synop::translate::transpose_oihw_to_hwio_f32(conv, 2, 3, 2, 2);
    assert(hwio.has_value());
    assert(hwio.value().size() == 24);
    assert(hwio.value() != conv);
    auto oihw = synop::translate::transpose_hwio_to_oihw_f32(hwio.value(), 2, 2, 3, 2);
    assert(oihw.has_value());
    assert(oihw.value() == conv);

    // 3. QKV fuse <-> split (GQA: q_dim=4, k_dim=2, v_dim=2, in_dim=3)
    const size_t q_dim = 4, k_dim = 2, v_dim = 2, in_dim = 3;
    std::vector<float> q(q_dim * in_dim), k(k_dim * in_dim), v(v_dim * in_dim);
    for (size_t i = 0; i < q.size(); ++i) q[i] = 10.0f + static_cast<float>(i);
    for (size_t i = 0; i < k.size(); ++i) k[i] = 100.0f + static_cast<float>(i);
    for (size_t i = 0; i < v.size(); ++i) v[i] = 200.0f + static_cast<float>(i);

    auto fused = synop::translate::fuse_qkv_f32(q, k, v, q_dim, k_dim, v_dim, in_dim);
    assert(fused.has_value());
    assert(fused.value().size() == (q_dim + k_dim + v_dim) * in_dim);

    auto split = synop::translate::split_fused_qkv_f32(fused.value(), q_dim, k_dim, v_dim, in_dim);
    assert(split.has_value());
    assert(split.value().q == q);
    assert(split.value().k == k);
    assert(split.value().v == v);

    // 4. RoPE interleaved <-> split-half (num_heads=2, head_dim=4, in_dim=3)
    const size_t num_heads = 2, head_dim = 4, rope_in = 3;
    std::vector<float> rope(num_heads * head_dim * rope_in);
    for (size_t i = 0; i < rope.size(); ++i) {
        rope[i] = static_cast<float>(i) * 0.25f;
    }
    auto half = synop::translate::rope_interleaved_to_half_f32(rope, num_heads, head_dim, rope_in);
    assert(half.has_value());
    assert(half.value().size() == rope.size());
    assert(half.value() != rope);
    auto back = synop::translate::rope_half_to_interleaved_f32(half.value(), num_heads, head_dim, rope_in);
    assert(back.has_value());
    assert(back.value() == rope);
}

void test_equivalence_and_hub_certification() {
    // 1. Numerical equivalence (pass, fail, NaN)
    const std::array<float, 4> a{1.0f, -2.0f, 3.5f, 0.25f};
    const std::array<float, 4> b_close{1.00001f, -1.99999f, 3.50002f, 0.250001f};
    auto eq_ok = synop::translate::verify_equivalence_f32(a, b_close, 1e-4, 1e-5);
    assert(eq_ok.has_value());
    assert(eq_ok.value().passed == 1u);
    assert(eq_ok.value().num_elements == 4u);
    assert(eq_ok.value().non_finite_count == 0u);
    assert(eq_ok.value().cosine_similarity > 0.999999);

    const std::array<float, 4> b_far{1.5f, -2.0f, 3.5f, 0.25f};
    auto eq_fail = synop::translate::verify_equivalence_f32(a, b_far, 1e-4, 1e-5);
    assert(eq_fail.has_value());
    assert(eq_fail.value().passed == 0u);
    assert(eq_fail.value().max_abs_err > 0.49);

    const std::array<float, 4> b_nan{1.0f, std::numeric_limits<float>::quiet_NaN(), 3.5f, 0.25f};
    auto eq_nan = synop::translate::verify_equivalence_f32(a, b_nan, 1e-2, 1e-2);
    assert(eq_nan.has_value());
    assert(eq_nan.value().passed == 0u);
    assert(eq_nan.value().non_finite_count == 1u);

    // 2. Live Hub Certification across batch_dims = {1, 2, 4}
    const char* cert_ir = R"({
        "schema_version": 1,
        "name": "TinySwiGluCppCert",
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
    })";

    const std::array<size_t, 3> batch_dims{1, 2, 4};
    auto cert = synop::translate::certify_model_hub(cert_ir, batch_dims, 1337, true);
    assert(cert.has_value());
    assert(cert.value().summary.certified == 1u);
    assert(cert.value().summary.all_finite == 1u);
    assert(cert.value().summary.grad_check_passed == 1u);
    assert(cert.value().summary.norm_has_critical == 0u);
    assert(cert.value().summary.dims_tested_count == 3u);
    assert(cert.value().summary.grad_max_rel_err < 1e-4);
    check_contains(cert.value().report_json, "\"dims_tested\":[1,2,4]");
    check_contains(cert.value().report_json, "\"all_finite\":true");
    check_contains(cert.value().report_json, "\"grad_check_passed\":true");

    // Also verify optional NULL out_json_opt path
    auto cert_no_json = synop::translate::certify_model_hub(cert_ir, batch_dims, 1337, false);
    assert(cert_no_json.has_value());
    assert(cert_no_json.value().summary.certified == 1u);
    assert(cert_no_json.value().report_json.empty());
}

void test_hub_rewrite_registry_and_null_firewall() {
    auto ops = synop::translate::list_rewrite_ops_json();
    assert(ops.has_value());
    check_contains(ops.value(), "synop::layer::linear");
    check_contains(ops.value(), "synop::op::silu");
    check_contains(ops.value(), "synop::inplace::relu");
    check_contains(ops.value(), "synop::rng::randn");

    // Symbol translation: PyTorch -> SynOP Hub -> Flax Linen
    auto silu_rule =
        synop::translate::symbol_through_hub_json("pytorch", "F.silu", "jax_flax_linen");
    assert(silu_rule.has_value());
    check_contains(silu_rule.value(), "\"canonical_op\":\"synop::op::silu\"");
    check_contains(silu_rule.value(), "\"target_expr\":\"jnn.silu\"");

    // In-place purification via Hub RewriteRegistry
    auto relu_rule =
        synop::translate::symbol_through_hub_json("pytorch", "relu_", "jax_flax_linen");
    assert(relu_rule.has_value());
    check_contains(relu_rule.value(), "\"purifies_inplace\":true");
    check_contains(relu_rule.value(), "\"purified_op\":\"synop::op::relu\"");

    // Stateful RNG lifting via Hub RewriteRegistry
    auto rng_rule =
        synop::translate::symbol_through_hub_json("pytorch", "torch.randn", "jax_flax_linen");
    assert(rng_rule.has_value());
    check_contains(rng_rule.value(), "\"requires_rng_key\":true");

    // Unknown symbol must return structured error
    auto bad_sym =
        synop::translate::symbol_through_hub_json("pytorch", "nonexistent_op_xyz", "jax_flax_linen");
    assert(!bad_sym.has_value());
    assert(bad_sym.error().code == SYNOP_ERR_INVALID_ARG);

    // Kwarg translation through Hub
    auto dim_proj = synop::translate::kwarg_through_hub_json(
        "pytorch",
        "synop::op::softmax",
        "dim",
        "jax_flax_linen"
    );
    assert(dim_proj.has_value());
    check_contains(dim_proj.value(), "\"canonical_kwarg\":\"axis\"");
    check_contains(dim_proj.value(), "\"target_kwarg\":\"axis\"");
    check_contains(dim_proj.value(), "\"dropped\":false");

    auto in_feat_proj = synop::translate::kwarg_through_hub_json(
        "pytorch",
        "synop::layer::linear",
        "in_features",
        "jax_flax_linen"
    );
    assert(in_feat_proj.has_value());
    check_contains(in_feat_proj.value(), "\"dropped\":true");
    check_contains(in_feat_proj.value(), "\"target_kwarg\":null");

    auto eps_proj = synop::translate::kwarg_through_hub_json(
        "pytorch",
        "synop::layer::layernorm",
        "eps",
        "jax_flax_linen"
    );
    assert(eps_proj.has_value());
    check_contains(eps_proj.value(), "\"target_kwarg\":\"epsilon\"");

    // Direct C99 NULL-pointer firewall & NULL-safe string free checks
    assert(synop_translate_supported_dialects_json(nullptr) == SYNOP_ERR_NULL_POINTER);
    assert(synop_translate_ingest_hf_config(nullptr, nullptr, nullptr) == SYNOP_ERR_NULL_POINTER);
    assert(synop_translate_verify_equivalence_f32(nullptr, nullptr, 4, 1e-4, 1e-5, nullptr) ==
           SYNOP_ERR_NULL_POINTER);
    synop_string_free(nullptr);
}

} // namespace

int main() {
    static_assert(sizeof(SynopEquivalenceReport) == 48, "SynopEquivalenceReport ABI size");
    static_assert(alignof(SynopEquivalenceReport) == 8, "SynopEquivalenceReport ABI align");
    static_assert(sizeof(SynopHubCertSummary) == 32, "SynopHubCertSummary ABI size");
    static_assert(alignof(SynopHubCertSummary) == 8, "SynopHubCertSummary ABI align");

    test_catalogs_and_hf_ingest_and_weave();
    test_purify_and_verify();
    test_weight_layout_roundtrips();
    test_equivalence_and_hub_certification();
    test_hub_rewrite_registry_and_null_firewall();

    std::printf("[C++20 synop-translate FFI + RAII test] PASS (all 20 C99 symbols verified)\n");
    return 0;
}
