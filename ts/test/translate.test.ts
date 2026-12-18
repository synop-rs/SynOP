import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { translate, SynopTranslateHub } from "../src/index.js";

const TINY_LLAMA_CONFIG = {
  model_type: "llama",
  architectures: ["LlamaForCausalLM"],
  vocab_size: 256,
  hidden_size: 32,
  intermediate_size: 64,
  num_hidden_layers: 2,
  num_attention_heads: 4,
  num_key_value_heads: 2,
  rms_norm_eps: 1e-6,
  rope_theta: 10000.0,
  tie_word_embeddings: true,
};

const TINY_DEEPSEEK_CONFIG = {
  model_type: "deepseek_v3",
  architectures: ["DeepseekV3ForCausalLM"],
  vocab_size: 256,
  hidden_size: 32,
  intermediate_size: 64,
  moe_intermediate_size: 32,
  num_hidden_layers: 2,
  num_attention_heads: 4,
  kv_lora_rank: 16,
  q_lora_rank: 16,
  qk_rope_head_dim: 8,
  n_routed_experts: 4,
  num_experts_per_tok: 2,
  rms_norm_eps: 1e-6,
};

const TINY_VIT_CONFIG = {
  model_type: "vit",
  architectures: ["ViTForImageClassification"],
  image_size: 32,
  patch_size: 8,
  num_channels: 3,
  hidden_size: 32,
  intermediate_size: 64,
  num_hidden_layers: 2,
  num_attention_heads: 4,
  num_labels: 10,
  layer_norm_eps: 1e-6,
};

const TINY_MAMBA_CONFIG = {
  model_type: "mamba",
  architectures: ["MambaForCausalLM"],
  vocab_size: 256,
  hidden_size: 32,
  state_size: 8,
  conv_kernel: 4,
  num_hidden_layers: 2,
  rms_norm_eps: 1e-5,
};

function buildCertifiableMlpIr(): string {
  return JSON.stringify({
    schema_version: 1,
    name: "TinyCertifiableHubMlp",
    source_dialect: "pytorch",
    architecture_family: "mlp",
    inputs: [{ name: "x", shape: [-1, 8], dtype: "f32" }],
    outputs: [{ name: "y", shape: [-1, 4], dtype: "f32" }],
    layers: [
      { name: "norm0", kind: "rmsnorm", dim: 8, eps: 1e-5 },
      { name: "mlp0", kind: "swiglu_mlp", hidden_size: 8, intermediate_size: 16, bias: false },
      { name: "head", kind: "linear", in_features: 8, out_features: 4, bias: true },
    ],
    nodes: [
      {
        id: "h0",
        inputs: ["x"],
        output_shape: [-1, 8],
        output_dtype: "f32",
        mask_safe: false,
        op: "call_layer",
        layer_name: "norm0",
      },
      {
        id: "h1",
        inputs: ["h0"],
        output_shape: [-1, 8],
        output_dtype: "f32",
        mask_safe: false,
        op: "call_layer",
        layer_name: "mlp0",
      },
      {
        id: "h2",
        inputs: ["x", "h1"],
        output_shape: [-1, 8],
        output_dtype: "f32",
        mask_safe: false,
        op: "residual_add",
      },
      {
        id: "y",
        inputs: ["h2"],
        output_shape: [-1, 4],
        output_dtype: "f32",
        mask_safe: false,
        op: "call_layer",
        layer_name: "head",
      },
    ],
    params: [],
    rewrites: [],
    metadata: {},
  });
}

function buildImpureIr(): string {
  return JSON.stringify({
    schema_version: 1,
    name: "ImpureRngInplaceNet",
    source_dialect: "pytorch",
    architecture_family: "custom_mlp",
    inputs: [{ name: "x", shape: [-1, 8], dtype: "f32" }],
    outputs: [{ name: "y", shape: [-1, 8], dtype: "f32" }],
    layers: [{ name: "fc", kind: "linear", in_features: 8, out_features: 8, bias: true }],
    nodes: [
      {
        id: "h0",
        inputs: ["x"],
        output_shape: [-1, 8],
        output_dtype: "f32",
        mask_safe: false,
        op: "call_layer",
        layer_name: "fc",
      },
      {
        id: "h1",
        inputs: ["h0"],
        output_shape: [-1, 8],
        output_dtype: "f32",
        mask_safe: false,
        op: "inplace_flagged",
        original_op: "relu_",
      },
      {
        id: "noise",
        inputs: [],
        output_shape: [-1, 8],
        output_dtype: "f32",
        mask_safe: false,
        op: "random_normal",
        prng_key: "",
        shape: [-1, 8],
      },
      {
        id: "y",
        inputs: ["h1", "noise"],
        output_shape: [-1, 8],
        output_dtype: "f32",
        mask_safe: false,
        op: "inplace_flagged",
        original_op: "add_",
      },
    ],
    params: [],
    rewrites: [],
    metadata: {},
  });
}

describe("Interop Axis 1: synop-translate Central Hub (Node-API v9)", () => {
  it("exposes supported dialects (7) and HuggingFace families (20+) via namespace and facade", () => {
    assert.equal(SynopTranslateHub, translate.SynopTranslateHub);

    const dialects = translate.supportedDialects();
    assert.equal(dialects.length, 7);
    for (const expected of [
      "synop_rust",
      "synop_python",
      "pytorch",
      "huggingface",
      "jax_flax_linen",
      "jax_flax_nnx",
      "jax_pure",
    ]) {
      assert.ok(dialects.includes(expected), `missing dialect ${expected}`);
    }

    const families = translate.supportedHfFamilies();
    assert.ok(families.length >= 20, `expected >=20 HF families, got ${families.length}`);
    for (const fam of ["llama", "deepseek_v3", "vit", "mamba", "qwen3", "gemma3"]) {
      assert.ok(families.includes(fam), `missing HF family ${fam}`);
    }
  });

  it("ingests HF Llama, DeepSeek-V3, ViT, and Mamba and weaves each to all 7 target dialects", () => {
    const cases: Array<{
      name: string;
      family: string;
      cfg: Record<string, unknown>;
      expectFlaxTransform: string;
    }> = [
      {
        name: "TinyLlamaTs",
        family: "llama",
        cfg: TINY_LLAMA_CONFIG,
        expectFlaxTransform: "transpose_2d",
      },
      {
        name: "TinyDeepSeekV3Ts",
        family: "deepseek_v3",
        cfg: TINY_DEEPSEEK_CONFIG,
        expectFlaxTransform: "transpose_2d",
      },
      {
        name: "TinyVitTs",
        family: "vit",
        cfg: TINY_VIT_CONFIG,
        expectFlaxTransform: "transpose_4d_oihw_to_hwio",
      },
      {
        name: "TinyMambaTs",
        family: "mamba",
        cfg: TINY_MAMBA_CONFIG,
        expectFlaxTransform: "transpose_2d",
      },
    ];

    for (const tc of cases) {
      const irJson = translate.ingestHfConfigJson(tc.cfg, tc.name);
      const parsedIr = JSON.parse(irJson) as { name: string; architecture_family: string };
      assert.equal(parsedIr.name, tc.name);
      assert.equal(parsedIr.architecture_family, tc.family);

      const woven = translate.weaveAll(irJson);
      assert.equal(woven.model_name, tc.name);
      assert.equal(woven.architecture_family, tc.family);
      assert.equal(woven.verification.passed, true);
      assert.equal(woven.verification.critical_count, 0);
      assert.equal(woven.verification.coverage_pct, 100);

      const targetKeys = Object.keys(woven.targets);
      assert.equal(targetKeys.length, 7, `${tc.name}: expected 7 target dialects`);

      const rustReceipt = woven.targets["synop_rust"];
      const pyReceipt = woven.targets["pytorch"];
      const hfReceipt = woven.targets["huggingface"];
      const flaxReceipt = woven.targets["jax_flax_linen"];
      const nnxReceipt = woven.targets["jax_flax_nnx"];
      const jaxPureReceipt = woven.targets["jax_pure"];
      const synopPyReceipt = woven.targets["synop_python"];

      assert.ok(rustReceipt && rustReceipt.file_extension === "rs");
      assert.ok(rustReceipt.code.length > 50);
      assert.ok(pyReceipt && pyReceipt.file_extension === "py" && pyReceipt.code.includes("nn.Module"));
      assert.ok(hfReceipt && typeof hfReceipt.extra_files["config.json"] === "string");
      assert.ok(flaxReceipt && flaxReceipt.code.includes("flax.linen"));
      assert.ok(nnxReceipt && nnxReceipt.code.includes("nnx"));
      assert.ok(jaxPureReceipt && jaxPureReceipt.code.includes("jax"));
      assert.ok(synopPyReceipt && synopPyReceipt.file_extension === "py");

      assert.ok(
        flaxReceipt.weight_plan_json.includes(tc.expectFlaxTransform),
        `${tc.name}: expected ${tc.expectFlaxTransform} in flax weight plan`,
      );
      assert.ok(flaxReceipt.weight_remap_script.includes("def remap_weights"));
      assert.ok(flaxReceipt.receipt_markdown.includes(tc.name));
    }
  });

  it("supports single-target transpileHfConfig, transpileIr, and buildWeightRemapPlan", () => {
    const receipt = translate.transpileHfConfig(TINY_LLAMA_CONFIG, "jax_flax_nnx", "LlamaNnxTs");
    assert.equal(receipt.model_name, "LlamaNnxTs");
    assert.equal(receipt.source_dialect, "huggingface");
    assert.equal(receipt.target_dialect, "jax_flax_nnx");
    assert.equal(receipt.file_extension, "py");
    assert.ok(receipt.code.includes("nnx"));
    assert.ok(receipt.weight_entry_count > 0);
    assert.ok(receipt.receipt_markdown.includes("LlamaNnxTs"));

    const roundtripPyTorch = translate.transpileIr(receipt.canonical_ir_json, "pytorch");
    assert.equal(roundtripPyTorch.target_dialect, "pytorch");
    assert.ok(roundtripPyTorch.code.includes("class LlamaNnxTs"));

    const planBundle = translate.buildWeightRemapPlan(receipt.canonical_ir_json, "jax_flax_linen");
    assert.equal(planBundle.target_dialect, "jax_flax_linen");
    assert.ok(planBundle.entry_count > 0);
    assert.ok(planBundle.plan_json.includes("transpose_2d"));
    assert.ok(planBundle.python_script.includes("safetensors.numpy"));
  });

  it("purifies in-place ops (relu_, add_) and lifts stateful RNG to deterministic Philox keys", () => {
    const impureIr = buildImpureIr();
    const ver = translate.purifyAndVerify(impureIr);

    assert.equal(ver.passed, true);
    assert.equal(ver.critical_count, 0);
    assert.equal(ver.coverage_pct, 100);
    assert.equal(ver.rewrites_applied, 3);
    assert.equal(ver.rewrites.length, 3);

    const kinds = ver.rewrites.map((r) => r.kind);
    assert.equal(kinds.filter((k) => k === "inplace_to_ssa").length, 2);
    assert.equal(kinds.filter((k) => k === "stateful_rng_to_philox").length, 1);

    assert.ok(!ver.canonical_ir_json.includes("inplace_flagged"));
    assert.ok(ver.canonical_ir_json.includes("synop_philox_key_"));

    // Purified IR compiles cleanly to JAX Flax Linen
    const flaxReceipt = translate.transpileIr(ver.canonical_ir_json, "jax_flax_linen");
    assert.equal(flaxReceipt.target_dialect, "jax_flax_linen");
    assert.ok(flaxReceipt.code.length > 50);
  });

  it("performs exact Float32Array weight layout round-trips (2D, Conv2d 4D, QKV, RoPE)", () => {
    // 1. 2D transpose [2, 3] <-> [3, 2]
    const w2d = new Float32Array([1, 2, 3, 4, 5, 6]);
    const w2dT = translate.transpose2dF32(w2d, 2, 3);
    assert.deepEqual(Array.from(w2dT), [1, 4, 2, 5, 3, 6]);
    const w2dRt = translate.transpose2dF32(w2dT, 3, 2);
    assert.deepEqual(Array.from(w2dRt), Array.from(w2d));

    // 2. 4D Conv2d OIHW [2, 3, 2, 2] <-> HWIO [2, 2, 3, 2]
    const convOihw = Float32Array.from({ length: 2 * 3 * 2 * 2 }, (_, idx) => idx * 0.5 - 3.0);
    const convHwio = translate.transposeOihwToHwioF32(convOihw, 2, 3, 2, 2);
    assert.equal(convHwio.length, convOihw.length);
    const convRt = translate.transposeHwioToOihwF32(convHwio, 2, 2, 3, 2);
    assert.deepEqual(Array.from(convRt), Array.from(convOihw));

    // 3. Asymmetric GQA QKV split <-> fuse ([8 + 4 + 4, 6])
    const qDim = 8;
    const kDim = 4;
    const vDim = 4;
    const inDim = 6;
    const fused = Float32Array.from(
      { length: (qDim + kDim + vDim) * inDim },
      (_, idx) => idx + 1,
    );
    const [q, k, v] = translate.splitFusedQkvF32(fused, qDim, kDim, vDim, inDim);
    assert.equal(q.length, qDim * inDim);
    assert.equal(k.length, kDim * inDim);
    assert.equal(v.length, vDim * inDim);
    const refused = translate.fuseQkvF32(q, k, v, qDim, kDim, vDim, inDim);
    assert.deepEqual(Array.from(refused), Array.from(fused));

    // 4. RoPE interleaved <-> split-half ([numHeads=2, headDim=4, inDim=3])
    const ropeOrig = Float32Array.from({ length: 2 * 4 * 3 }, (_, idx) => idx * 0.25);
    const ropeHalf = translate.ropeInterleavedToHalfF32(ropeOrig, 2, 4, 3);
    assert.notDeepEqual(Array.from(ropeHalf), Array.from(ropeOrig));
    const ropeRt = translate.ropeHalfToInterleavedF32(ropeHalf, 2, 4, 3);
    assert.deepEqual(Array.from(ropeRt), Array.from(ropeOrig));

    // 5. Validation errors propagate cleanly as JS Error
    assert.throws(() => translate.transpose2dF32(new Float32Array([1, 2, 3]), 2, 2));
    assert.throws(() => translate.ropeInterleavedToHalfF32(new Float32Array(6), 1, 3, 2));
  });

  it("certifies a canonical model live at the Hub across batch dims [1, 2, 4]", () => {
    const irJson = buildCertifiableMlpIr();
    const cert1 = translate.certifyModelHub(irJson, { batchDims: [1, 2, 4], seed: 1337 });
    const cert2 = translate.certifyModelHub(irJson, { batchDims: [1, 2, 4], seed: 1337 });

    assert.equal(cert1.model_name, "TinyCertifiableHubMlp");
    assert.equal(cert1.certified, true);
    assert.deepEqual(cert1.dims_tested, [1, 2, 4]);
    assert.equal(cert1.all_finite, true);
    assert.equal(cert1.grad_check_passed, true);
    assert.equal(cert1.norm_has_critical, false);
    assert.equal(cert1.output_l2_by_dim.length, 3);
    for (const entry of cert1.output_l2_by_dim) {
      assert.ok(entry.l2 !== null && Number.isFinite(entry.l2) && entry.l2 > 0);
    }

    // Deterministic reproducibility with identical seed
    assert.deepEqual(cert1, cert2);
  });

  it("evaluates numerical equivalence reports (pass, fail, NaN/Inf, length mismatch)", () => {
    const base = new Float32Array([1.0, -2.5, 0.25, 4.0]);
    const close = new Float32Array([1.0 + 1e-6, -2.5 - 1e-6, 0.25, 4.0 + 1e-6]);
    const far = new Float32Array([1.0, -2.5, 0.25, 4.5]);
    const withNan = new Float32Array([1.0, Number.NaN, 0.25, 4.0]);

    const passRep = translate.verifyEquivalenceF32(base, close, { rtol: 1e-4, atol: 1e-5 });
    assert.equal(passRep.passed, true);
    assert.equal(passRep.num_elements, 4);
    assert.equal(passRep.non_finite_count, 0);
    assert.ok(passRep.max_abs_err !== null && passRep.max_abs_err < 1e-5);
    assert.ok(passRep.cosine_similarity > 0.999999);

    const failRep = translate.verifyEquivalenceF32(base, far, { rtol: 1e-4, atol: 1e-5 });
    assert.equal(failRep.passed, false);
    assert.equal(failRep.non_finite_count, 0);
    assert.ok(failRep.max_abs_err !== null && Math.abs(failRep.max_abs_err - 0.5) < 1e-5);

    const nanRep = translate.verifyEquivalenceF32(base, withNan);
    assert.equal(nanRep.passed, false);
    assert.equal(nanRep.non_finite_count, 1);
    assert.equal(nanRep.max_abs_err, null);

    assert.throws(() =>
      translate.verifyEquivalenceF32(new Float32Array([1, 2]), new Float32Array([1, 2, 3])),
    );
  });

  it("queries the 58-op RewriteRegistry (symbols, kwargs, in-place/RNG rules, and preambles)", () => {
    const ops = translate.listCanonicalRewriteOps();
    assert.equal(ops.length, 58, `expected 58 canonical rewrite ops, got ${ops.length}`);
    assert.ok(ops.includes("synop::layer::linear"));
    assert.ok(ops.includes("synop::op::concat"));
    assert.ok(ops.includes("synop::inplace::relu"));
    assert.ok(ops.includes("synop::rng::randn"));

    assert.equal(translate.resolveCanonicalOp("pytorch", "torch.cat"), "synop::op::concat");
    assert.equal(translate.resolveCanonicalOp("jax_flax_nnx", "jax.nn.gelu"), "synop::op::gelu");
    assert.equal(translate.resolveCanonicalOp("pytorch", "nonexistent_custom_op_xyz"), null);

    // Hub-and-spoke symbol projections
    const catJax = translate.translateSymbolThroughHub("pytorch", "torch.cat", "jax_flax_nnx");
    assert.ok(catJax !== null);
    assert.equal(catJax.canonical_op, "synop::op::concat");
    assert.equal(catJax.target_expr, "jnp.concatenate");
    assert.equal(catJax.purifies_inplace, false);

    const reluPurified = translate.translateSymbolThroughHub("pytorch", "relu_", "jax_flax_linen");
    assert.ok(reluPurified !== null);
    assert.equal(reluPurified.purifies_inplace, true);
    assert.equal(reluPurified.purified_op, "synop::op::relu");
    assert.equal(reluPurified.target_expr, "jnn.relu");

    const rngRule = translate.translateSymbolThroughHub("pytorch", "torch.randn", "jax_flax_nnx");
    assert.ok(rngRule !== null);
    assert.equal(rngRule.requires_rng_key, true);
    assert.equal(rngRule.call_style, "rng_split");
    assert.equal(rngRule.target_expr, "jax.random.normal");

    const siluSynop = translate.translateSymbolThroughHub("pytorch", "F.silu", "synop_python");
    assert.ok(siluSynop !== null);
    assert.equal(siluSynop.target_expr, "sc.activation");
    assert.equal(siluSynop.call_style, "synop_activation");
    assert.equal(siluSynop.style_tag, "silu");

    assert.equal(
      translate.translateSymbolThroughHub("pytorch", "definitely_unknown_symbol", "jax_pure"),
      null,
    );

    // Kwarg projections
    const dimToAxis = translate.translateKwargThroughHub(
      "pytorch",
      "synop::op::concat",
      "dim",
      "jax_flax_nnx",
    );
    assert.equal(dimToAxis.canonical_kwarg, "axis");
    assert.equal(dimToAxis.target_kwarg, "axis");
    assert.equal(dimToAxis.dropped, false);

    const inFeatDrop = translate.translateKwargThroughHub(
      "pytorch",
      "synop::layer::linear",
      "in_features",
      "jax_flax_linen",
    );
    assert.equal(inFeatDrop.dropped, true);
    assert.equal(inFeatDrop.target_kwarg, null);

    const biasToUseBias = translate.translateKwargThroughHub(
      "pytorch",
      "synop::layer::linear",
      "bias",
      "jax_flax_linen",
    );
    assert.equal(biasToUseBias.target_kwarg, "use_bias");

    const epsToEpsilon = translate.translateKwargThroughHub(
      "pytorch",
      "synop::layer::rmsnorm",
      "eps",
      "jax_flax_nnx",
    );
    assert.equal(epsToEpsilon.target_kwarg, "epsilon");

    const rngsDrop = translate.translateKwargThroughHub(
      "jax_flax_nnx",
      "synop::layer::linear",
      "rngs",
      "pytorch",
    );
    assert.equal(rngsDrop.dropped, true);

    // Preambles across all 7 dialects
    for (const dialect of translate.supportedDialects()) {
      const pre = translate.dialectPreamble(dialect);
      assert.equal(pre.dialect, dialect);
      assert.ok(pre.imports.length > 0);
      assert.ok(pre.forward_method.length > 0);
      assert.ok(pre.init_method.length > 0);
    }

    const nnxPre = translate.dialectPreamble("jax_flax_nnx");
    assert.equal(nnxPre.needs_rngs_in_init, true);
    assert.equal(nnxPre.jax_jit_sensitive, true);
    assert.equal(nnxPre.base_class, "nnx.Module");

    const linenPre = translate.dialectPreamble("jax_flax_linen");
    assert.equal(linenPre.init_method, "setup");
    assert.equal(linenPre.forward_method, "__call__");
  });
});
