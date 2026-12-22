"""End-to-end tests for SynOP Central Hub Transpiler (`synop.translate`).

Verifies the Hub-and-Spoke architecture (`N -> SynOP Central Hub -> N`):
- Real Python `ast` ingestion (PyTorch, JAX Flax Linen, JAX Flax NNX, SynOP Python)
- Automatic purification at the Rust hub (`inplace_to_ssa`, `stateful_rng_to_philox`)
- 11 HuggingFace `config.json` families woven to all 7 target dialects
- Bidirectional weight layout algebra (`OutIn <-> InOut`, `OIHW <-> HWIO`, QKV, RoPE)
- Live numerical equivalence between SynOP Rust `HubOracle` and live `torch` (`batch={1,2,4}`)
- Live `transformers.PreTrainedModel` instantiation and forward pass
"""

from __future__ import annotations

import ast
import json

import pytest

import synop
from synop import translate


PYTORCH_RESIDUAL_MLP = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualGatedMlp(nn.Module):
    def __init__(self, dim=8, hidden=16):
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x):
        h = self.norm(x)
        h = self.fc1(h)
        h = F.silu(h)
        h = self.fc2(h)
        out = x + h
        return out
"""

PYTORCH_IMPURE_MODEL = """
import torch
import torch.nn as nn

class ImpureResidualNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 8, bias=True)
        self.fc2 = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        h = self.fc1(x)
        h.relu_()
        noise = torch.randn(1, 8)
        h += noise
        out = self.fc2(h)
        return out
"""

FLAX_LINEN_COMPACT_MLP = """
import jax.numpy as jnp
import flax.linen as nn

class FlaxCompactMlp(nn.Module):
    hidden_size: int = 8
    inter_size: int = 16

    @nn.compact
    def __call__(self, x):
        h = nn.Dense(self.inter_size, name="fc1")(x)
        h = nn.silu(h)
        out = nn.Dense(self.hidden_size, name="fc2")(h)
        return out
"""

FLAX_NNX_MLP = """
from flax import nnx
import jax

class NnxBlock(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.norm = nnx.RMSNorm(8, epsilon=1e-6, rngs=rngs)
        self.fc1 = nnx.Linear(8, 12, rngs=rngs)
        self.fc2 = nnx.Linear(12, 8, rngs=rngs)

    def __call__(self, x):
        h = self.norm(x)
        h = jax.nn.gelu(self.fc1(h))
        return x + self.fc2(h)
"""

SYNOP_PYTHON_MODEL = """
import synop.nn as snn
import synop.compute as sc

class SynopCanonicalNet:
    def __init__(self):
        self.norm = snn.RmsNorm(8, eps=1e-6)
        self.proj_in = snn.Linear(8, 16, bias=True)
        self.proj_out = snn.Linear(16, 8, bias=True)

    def __call__(self, x):
        h = self.norm(x)
        h = sc.activation(self.proj_in(h), "silu")
        return x + self.proj_out(h)
"""

CUSTOM_OP_MODEL = """
import torch
import torch.nn as nn

class ModelWithCustomPlugin(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 8, bias=True)
        self.exotic = ExoticVendorKernel(mode="fast")

    def forward(self, x):
        h = self.fc1(x)
        return self.exotic(h)
"""


def test_supported_dialects_and_hf_families() -> None:
    dialects = translate.supported_dialects()
    assert len(dialects) == 7
    assert set(dialects) == {
        "synop_rust",
        "synop_python",
        "pytorch",
        "huggingface",
        "jax_flax_linen",
        "jax_flax_nnx",
        "jax_pure",
    }
    families = translate.supported_hf_families()
    assert len(families) >= 11
    for fam in ("llama", "qwen2", "deepseek_v3", "mixtral", "mamba", "vit", "whisper", "dit"):
        assert fam in families
    assert hasattr(synop, "translate")


def test_impure_pytorch_purified_at_synop_hub_and_woven_to_all_7_targets() -> None:
    assert translate.detect_source_dialect(PYTORCH_IMPURE_MODEL) == "pytorch"

    woven = translate.weave_all_targets(PYTORCH_IMPURE_MODEL, verify_syntax=True)
    assert len(woven) == 7

    sample = woven["jax_flax_linen"]
    ver = sample.verification
    assert ver["passed"] is True
    assert ver["rewrites_applied"] >= 3
    rewrite_kinds = {r["kind"] for r in ver["rewrites"]}
    assert "inplace_to_ssa" in rewrite_kinds
    assert "stateful_rng_to_philox" in rewrite_kinds

    # All 6 Python targets must be valid compilable Python; Rust target must contain SynOP struct
    for dialect_name, receipt in woven.items():
        assert receipt.code.strip()
        if dialect_name == "synop_rust":
            assert "pub struct ImpureResidualNet" in receipt.code
            assert receipt.file_extension == "rs"
        else:
            assert receipt.syntax_valid is True
            assert receipt.file_extension == "py"
            ast.parse(receipt.weight_remap_script)


def test_hub_certification_and_oracle_self_consistency() -> None:
    receipt = translate.transpile_code(
        PYTORCH_RESIDUAL_MLP,
        target="pytorch",
        verify_syntax=True,
        certify_hub=True,
        verify_live_torch=False,
        batch_dims=(1, 2, 4),
        seed=77,
    )
    assert receipt.source_dialect == "pytorch"
    assert receipt.target_dialect == "pytorch"
    assert receipt.syntax_valid is True
    assert receipt.verification["passed"] is True
    assert receipt.verification["coverage_pct"] == pytest.approx(100.0)

    # Hub certification (NormChecker + GradientChecker across batch_dims={1,2,4})
    cert = receipt.certification
    assert cert is not None
    assert cert["certified"] is True
    assert cert["all_finite"] is True
    assert cert["grad_check_passed"] is True
    assert cert["norm_has_critical"] is False
    assert cert["dims_tested"] == [1, 2, 4]
    assert "Hub Certified" in receipt.to_markdown()


def test_live_pytorch_numerical_equivalence_and_hub_certification() -> None:
    pytest.importorskip("torch")
    receipt = translate.transpile_code(
        PYTORCH_RESIDUAL_MLP,
        target="pytorch",
        verify_syntax=True,
        certify_hub=True,
        verify_live_torch=True,
        batch_dims=(1, 2, 4),
        seed=77,
    )
    eq = receipt.live_equivalence
    assert eq is not None
    assert eq["all_passed"] is True
    assert eq["loaded_param_count"] == 5  # norm.weight, fc1.w/b, fc2.w/b
    assert eq["worst_max_abs_err"] < 1e-5
    assert eq["min_cosine_similarity"] > 0.999999

    md = receipt.to_markdown()
    assert "Hub Certified" in md
    assert "Live Numerical Equivalence" in md


def test_flax_linen_to_pytorch_and_synop_rust_with_weight_transposition() -> None:
    assert translate.detect_source_dialect(FLAX_LINEN_COMPACT_MLP) == "jax_flax_linen"

    # Flax Linen -> SynOP Hub -> PyTorch + Hub certification (zero-dep)
    pt_receipt = translate.transpile_code(
        FLAX_LINEN_COMPACT_MLP,
        target="pytorch",
        input_dim=8,
        verify_syntax=True,
        certify_hub=True,
        verify_live_torch=False,
        batch_dims=(1, 2, 4),
        seed=123,
    )
    assert pt_receipt.source_dialect == "jax_flax_linen"
    assert pt_receipt.certification is not None and pt_receipt.certification["certified"] is True

    # Project canonical weights from SynOP Hub -> Flax Linen (`OutIn [16, 8]` -> `InOut [8, 16]`)
    params = translate.init_deterministic_params_f32(pt_receipt.canonical_ir_json, seed=123)
    ir = pt_receipt.canonical_ir()
    src_tensors = {
        p["name"]: (p["shape"], params[p["name"]])
        for p in ir["params"]
        if p["name"] in params
    }
    flax_weights = translate.apply_weight_remap_f32(
        pt_receipt.canonical_ir_json,
        "jax_flax_linen",
        src_tensors,
    )
    assert "params/fc1/kernel" in flax_weights
    shape, data = flax_weights["params/fc1/kernel"]
    assert shape == [8, 16]  # Transposed from canonical [16, 8]!
    orig_w = params["fc1.weight"]
    expected_t = translate.transpose_2d_f32(orig_w, 16, 8)
    assert data == pytest.approx(expected_t, abs=1e-6)


def test_live_flax_linen_and_nnx_to_pytorch_equivalence() -> None:
    pytest.importorskip("torch")
    linen_receipt = translate.transpile_code(
        FLAX_LINEN_COMPACT_MLP,
        target="pytorch",
        input_dim=8,
        verify_syntax=True,
        certify_hub=True,
        verify_live_torch=True,
        batch_dims=(1, 2, 4),
        seed=123,
    )
    assert linen_receipt.live_equivalence is not None
    assert linen_receipt.live_equivalence["all_passed"] is True
    assert linen_receipt.live_equivalence["worst_max_abs_err"] < 1e-5

    nnx_receipt = translate.transpile_code(
        FLAX_NNX_MLP,
        target="pytorch",
        verify_syntax=True,
        certify_hub=True,
        verify_live_torch=True,
        batch_dims=(1, 3),
        seed=9,
    )
    assert nnx_receipt.certification is not None and nnx_receipt.certification["certified"] is True
    assert nnx_receipt.live_equivalence is not None
    assert nnx_receipt.live_equivalence["all_passed"] is True
    assert nnx_receipt.live_equivalence["worst_max_abs_err"] < 1e-5


def test_flax_nnx_and_synop_python_central_weave() -> None:
    assert translate.detect_source_dialect(FLAX_NNX_MLP) == "jax_flax_nnx"
    receipt = translate.transpile_code(
        FLAX_NNX_MLP,
        target="pytorch",
        verify_syntax=True,
        certify_hub=True,
        verify_live_torch=False,
        batch_dims=(1, 3),
        seed=9,
    )
    assert receipt.certification is not None and receipt.certification["certified"] is True

    # SynOP Python single central source -> weave ALL 7 targets!
    assert translate.detect_source_dialect(SYNOP_PYTHON_MODEL) == "synop_python"
    woven = translate.weave_all_targets(SYNOP_PYTHON_MODEL, verify_syntax=True)
    assert len(woven) == 7
    assert woven["synop_rust"].source_dialect == "synop_python"
    assert "from flax import nnx" in woven["jax_flax_nnx"].code
    assert "def apply(" in woven["jax_pure"].code


@pytest.mark.parametrize(
    "cfg",
    [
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
            "tie_word_embeddings": True,
        },
        {
            "model_type": "deepseek_v3",
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "kv_lora_rank": 8,
            "q_lora_rank": 8,
            "qk_rope_head_dim": 8,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
        },
        {
            "model_type": "vit",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "image_size": 16,
            "patch_size": 4,
            "num_channels": 3,
        },
        {
            "model_type": "mamba",
            "vocab_size": 128,
            "hidden_size": 32,
            "state_size": 8,
            "conv_kernel": 4,
            "num_hidden_layers": 2,
        },
    ],
)
def test_hf_config_weaves_to_all_7_dialects(cfg: dict) -> None:
    cfg_json = json.dumps(cfg)
    woven = translate.weave_all_targets(cfg_json, is_hf_config=True, verify_syntax=True)
    assert len(woven) == 7
    hf_receipt = woven["huggingface"]
    assert "config.json" in hf_receipt.extra_files
    assert hf_receipt.syntax_valid is True
    assert "PreTrainedModel" in hf_receipt.code


def test_live_huggingface_pretrained_model_execution() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    llama_cfg = json.dumps(
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": True,
        }
    )
    hf_receipt = translate.transpile_hf_config(
        llama_cfg,
        target="huggingface",
        model_name="LiveTinyLlama",
        verify_syntax=True,
    )
    assert "config.json" in hf_receipt.extra_files
    live = translate.verify_huggingface_live(
        hf_receipt.code,
        hf_receipt.extra_files["config.json"],
        batch_size=2,
        seq_len=5,
    )
    assert live["passed"] is True
    assert live["all_finite"] is True
    assert live["output_shape"] == [2, 5, 64]


def test_weight_layout_algebra_roundtrips() -> None:
    # 4D Conv2d OIHW <-> HWIO exact round-trip
    o, i, kh, kw = 3, 2, 2, 2
    src4 = [float(idx + 1) * 0.25 for idx in range(o * i * kh * kw)]
    hwio = translate.transpose_oihw_to_hwio_f32(src4, o, i, kh, kw)
    back4 = translate.transpose_hwio_to_oihw_f32(hwio, kh, kw, i, o)
    assert back4 == pytest.approx(src4, abs=1e-7)

    # Fused QKV split <-> fuse exact round-trip (f32 precision)
    q_dim, k_dim, v_dim, in_dim = 8, 4, 4, 6
    fused = [float(idx) * 0.125 for idx in range((q_dim + k_dim + v_dim) * in_dim)]
    q, k, v = translate.split_fused_qkv_f32(fused, q_dim, k_dim, v_dim, in_dim)
    re_fused = translate.fuse_qkv_f32(q, k, v, q_dim, k_dim, v_dim, in_dim)
    assert re_fused == pytest.approx(fused, abs=1e-6)

    # RoPE interleaved <-> split-half exact round-trip
    nh, hd, ind = 2, 4, 6
    rope_src = [float(idx + 1) * 0.5 for idx in range(nh * hd * ind)]
    half = translate.rope_interleaved_to_half_f32(rope_src, nh, hd, ind)
    rope_back = translate.rope_half_to_interleaved_f32(half, nh, hd, ind)
    assert rope_back == pytest.approx(rope_src, abs=1e-7)


def test_custom_op_surfaces_warning_and_coverage_honestly() -> None:
    receipt = translate.transpile_code(
        CUSTOM_OP_MODEL,
        target="synop_rust",
        verify_syntax=True,
    )
    ver = receipt.verification
    assert ver["passed"] is True
    assert ver["custom_op_count"] >= 1
    assert ver["warn_count"] >= 1
    assert ver["coverage_pct"] < 100.0
    assert any("custom" in w.lower() for w in receipt.warnings)


DYNAMIC_KV_MOE_PYTORCH = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicKvMoEBlock(nn.Module):
    def __init__(self, dim=8, num_layers=2):
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.layers = nn.ModuleList([nn.Linear(dim, dim, bias=True) for _ in range(num_layers)])
        self.out_proj = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x, past_cache=None, use_cache=False, add_noise=False):
        h = self.norm(x)
        for idx, layer in enumerate(self.layers):
            delta = layer(h)
            delta.relu_()
            h += delta
            if add_noise:
                noise = torch.randn_like(h)
                h += noise
        if h.sum() > 0:
            summary = h.mean(dim=-1, keepdim=True)
            h = h + summary
        cat = torch.cat([h, x], dim=-1)
        out = self.out_proj(F.gelu(cat))
        if use_cache:
            new_cache = h if past_cache is None else torch.cat([past_cache, h], dim=0)
            return out, new_cache
        return out
"""

DYNAMIC_LIVE_SKIP_PYTORCH = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicSkipLoopNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(6, 6, bias=True)
        self.layers = nn.ModuleList([
            nn.Linear(6, 6, bias=True),
            nn.Linear(6, 6, bias=True),
        ])
        self.head = nn.Linear(12, 4, bias=True)

    def forward(self, x, use_skip=True, use_relu_branch=True):
        h = self.in_proj(x)
        for layer in self.layers:
            delta = layer(h)
            if use_relu_branch:
                delta.relu_()
            else:
                delta = F.silu(delta)
            if use_skip:
                h += delta
            else:
                h = delta
        merged = torch.cat([h, x], dim=-1)
        return self.head(merged)
"""


def test_hub_rewrite_registry_ssot_queries() -> None:
    ops = translate.list_canonical_rewrite_ops()
    assert len(ops) >= 50
    assert "synop::op::concat" in ops
    assert "synop::inplace::add" in ops

    assert translate.resolve_canonical_op("pytorch", "torch.cat") == "synop::op::concat"
    assert translate.resolve_canonical_op("jax_flax_nnx", "jnp.concatenate") == "synop::op::concat"
    assert translate.resolve_canonical_op("synop_python", "sc.cat_dim") == "synop::op::concat"

    rule = translate.translate_symbol_through_hub("pytorch", "torch.cat", "jax_flax_nnx")
    assert rule is not None
    assert rule["canonical_op"] == "synop::op::concat"
    assert rule["target_expr"] == "jnp.concatenate"

    kw = translate.translate_kwarg_through_hub("pytorch", "synop::op::concat", "dim", "jax_flax_nnx")
    assert kw["canonical_kwarg"] == "axis"
    assert kw["target_kwarg"] == "axis"
    assert kw["dropped"] is False


def test_dynamic_control_flow_auto_rewrite_to_jax_flax_synop_and_rust() -> None:
    assert translate.has_dynamic_control_flow(PYTORCH_RESIDUAL_MLP) is False
    assert translate.has_dynamic_control_flow(DYNAMIC_KV_MOE_PYTORCH) is True

    # mode="auto" automatically switches to surgical source rewriting for dynamic control flow!
    nnx_receipt = translate.transpile_code(
        DYNAMIC_KV_MOE_PYTORCH,
        target="jax_flax_nnx",
        mode="auto",
        verify_syntax=True,
    )
    assert nnx_receipt.mode == "rewrite"
    assert nnx_receipt.syntax_valid is True
    assert nnx_receipt.diff.startswith("---")
    code = nnx_receipt.code
    # Dynamic host control flow 100% preserved!
    assert "for idx, layer in enumerate(self.layers):" in code
    assert "if use_cache:" in code
    assert "if add_noise:" in code
    assert "return (out, new_cache)" in code or "return out, new_cache" in code
    # Framework layers, ops, kwargs, in-place, and RNG rewritten through Rust SynOP Hub!
    assert "from flax import nnx" in code
    assert "nnx.Module" in code
    assert "rngs: nnx.Rngs" in code
    assert "nnx.Linear" in code
    assert "nnx.List" in code
    assert "jnp.concatenate" in code
    assert "axis=-1" in code
    assert "keepdims=True" in code
    assert "jnn.relu" in code
    assert "jax.random.split" in code
    assert "jax.random.normal" in code
    assert "h +=" not in code
    assert ".relu_()" not in code
    # Data-dependent branch `if h.sum() > 0:` explicitly warned for JAX JIT!
    assert any("data-dependent branch" in w for w in nnx_receipt.warnings)
    assert nnx_receipt.weight_entry_count >= 5
    ast.parse(nnx_receipt.weight_remap_script)

    # Also verify Flax Linen, SynOP Python, and SynOP Rust structural rewrite
    linen_rw = translate.rewrite_source(DYNAMIC_KV_MOE_PYTORCH, target="jax_flax_linen", verify_syntax=True)
    assert linen_rw.syntax_valid is True
    assert "def setup(self):" in linen_rw.code
    assert "nn.Dense" in linen_rw.code

    synop_rw = translate.rewrite_source(DYNAMIC_KV_MOE_PYTORCH, target="synop_python", verify_syntax=True)
    assert synop_rw.syntax_valid is True
    assert "snn.Linear" in synop_rw.code
    assert "sc.cat_dim" in synop_rw.code
    assert "sc.mean_dim" in synop_rw.code
    assert "sc.randn_like" in synop_rw.code

    rust_rw = translate.rewrite_source(DYNAMIC_KV_MOE_PYTORCH, target="synop_rust")
    assert rust_rw.file_extension == "rs"
    assert "pub struct DynamicKvMoEBlock" in rust_rw.code
    assert "for (idx, layer) in enumerate(self.layers)" in rust_rw.code
    assert "if use_cache" in rust_rw.code


def test_live_dynamic_control_flow_pytorch_purified_and_synop_python_equivalence() -> None:
    torch = pytest.importorskip("torch")

    # 1. Compile original impure dynamic PyTorch model
    orig_ns: dict = {}
    exec(compile(DYNAMIC_LIVE_SKIP_PYTORCH, "<orig-dynamic-pt>", "exec"), orig_ns)
    orig_model = orig_ns["DynamicSkipLoopNet"]()
    orig_model.eval()

    # 2. Rewrite to purified PyTorch (in-place `delta.relu_()` & `h += delta` -> pure SSA!)
    pt_receipt = translate.transpile_code(
        DYNAMIC_LIVE_SKIP_PYTORCH,
        target="pytorch",
        mode="auto",
        verify_syntax=True,
    )
    assert pt_receipt.mode == "rewrite"
    assert "h +=" not in pt_receipt.code
    assert ".relu_()" not in pt_receipt.code
    pure_pt_ns: dict = {}
    exec(compile(pt_receipt.code, "<purified-dynamic-pt>", "exec"), pure_pt_ns)
    pure_pt_model = pure_pt_ns["DynamicSkipLoopNet"]()
    pure_pt_model.load_state_dict(orig_model.state_dict())
    pure_pt_model.eval()

    # 3. Rewrite to LIVE SynOP Python (`snn.Linear`, `sc.activation`, `sc.add`, `sc.cat_dim`)!
    synop_rw = translate.rewrite_source(
        DYNAMIC_LIVE_SKIP_PYTORCH,
        target="synop_python",
        verify_syntax=True,
    )
    assert synop_rw.syntax_valid is True
    synop_ns: dict = {}
    exec(compile(synop_rw.code, "<rewritten-dynamic-synop>", "exec"), synop_ns)
    synop_model = synop_ns["DynamicSkipLoopNet"]()

    # Copy exact PyTorch weights into live Rust snn.Linear modules
    with torch.no_grad():
        iw_flat = orig_model.in_proj.weight.detach().cpu().contiguous().reshape(-1).tolist()
        ib_flat = orig_model.in_proj.bias.detach().cpu().contiguous().reshape(-1).tolist()
        synop_model.in_proj.set_weight(synop.Tensor.from_list(iw_flat, list(orig_model.in_proj.weight.shape)))
        synop_model.in_proj.set_bias(synop.Tensor.from_list(ib_flat, list(orig_model.in_proj.bias.shape)))
        for idx, pt_lin in enumerate(orig_model.layers):
            s_lin = synop_model.layers[idx]
            w_flat = pt_lin.weight.detach().cpu().contiguous().reshape(-1).tolist()
            b_flat = pt_lin.bias.detach().cpu().contiguous().reshape(-1).tolist()
            s_lin.set_weight(synop.Tensor.from_list(w_flat, list(pt_lin.weight.shape)))
            s_lin.set_bias(synop.Tensor.from_list(b_flat, list(pt_lin.bias.shape)))
        hw_flat = orig_model.head.weight.detach().cpu().contiguous().reshape(-1).tolist()
        hb_flat = orig_model.head.bias.detach().cpu().contiguous().reshape(-1).tolist()
        synop_model.head.set_weight(synop.Tensor.from_list(hw_flat, list(orig_model.head.weight.shape)))
        synop_model.head.set_bias(synop.Tensor.from_list(hb_flat, list(orig_model.head.bias.shape)))

    # 4. Execute ALL 4 dynamic branch combinations live on PyTorch vs Purified PyTorch vs SynOP Rust!
    torch.manual_seed(1234)
    x_pt = torch.randn(3, 6, dtype=torch.float32)
    x_synop = synop.Tensor.from_list(x_pt.contiguous().reshape(-1).tolist(), [3, 6])

    with torch.no_grad():
        for use_skip in (True, False):
            for use_relu_branch in (True, False):
                y_orig = orig_model(x_pt, use_skip=use_skip, use_relu_branch=use_relu_branch)
                y_pure = pure_pt_model(x_pt, use_skip=use_skip, use_relu_branch=use_relu_branch)
                y_synop = synop_model(x_synop, use_skip=use_skip, use_relu_branch=use_relu_branch)

                orig_flat = y_orig.detach().cpu().contiguous().reshape(-1).tolist()
                pure_flat = y_pure.detach().cpu().contiguous().reshape(-1).tolist()
                synop_flat = y_synop.tolist()

                rep_pt = translate.verify_numerical_equivalence(orig_flat, pure_flat, rtol=1e-5, atol=1e-6)
                assert rep_pt["passed"] is True
                assert rep_pt["max_abs_err"] < 1e-6

                rep_synop = translate.verify_numerical_equivalence(orig_flat, synop_flat, rtol=1e-4, atol=1e-5)
                assert rep_synop["passed"] is True
                assert rep_synop["max_abs_err"] < 1e-5
                assert rep_synop["cosine_similarity"] > 0.999999

