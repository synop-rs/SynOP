"""SynOP `nn.functional` — Neural execution functions built on top of atomic `synop.compute`.

3-Tier Operator Hierarchy:
1. `synop.compute`: atomic, stateless low-level Tensor operations (`Tensor -> Tensor`).
2. `synop.nn.functional` (also `synop.functional`): inherits `synop.compute` primitives and adds
   `GradEngine` / `Tape` differentiation for `nn.Module` execution.
3. `synop.nn.Module`: stateful parameter-owning modules delegating execution to `nn.functional`.
"""

from __future__ import annotations

from typing import Any

from synop._core import Tensor, autograd as _ag, compute as _compute
from synop.l3_tensor_math.engine import LossValue, get_active_engine, has_active_engine

_TrackedTensor = _ag.TrackedTensor


def _unwrap(x: Any) -> Any:
    if hasattr(x, "_value") and hasattr(x, "is_locked_constant"):
        return x._value
    return x


def _is_tracked(x: Any) -> bool:
    return isinstance(_unwrap(x), _TrackedTensor)


def _should_track(*args: Any) -> bool:
    if any(_is_tracked(a) for a in args):
        return True
    return has_active_engine() and get_active_engine().is_grad_enabled


def _to_tracked(tape: Any, x: Any) -> Any:
    u = _unwrap(x)
    if isinstance(u, _TrackedTensor):
        return u
    if hasattr(u, "data") and hasattr(u, "requires_grad"):
        leaf = tape.leaf(u.data, requires_grad=bool(u.requires_grad))
        if has_active_engine():
            get_active_engine().record_param_leaf(u, leaf)
        return leaf
    return tape.leaf(u, requires_grad=False)


def _to_raw(x: Any) -> Tensor:
    u = _unwrap(x)
    if isinstance(u, _TrackedTensor):
        return u.tensor()
    if hasattr(u, "data") and hasattr(u, "requires_grad"):
        return u.data
    return u


def _activation(x: Any, op_name: str) -> Any:
    if _should_track(x):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return getattr(tape, op_name)(_to_tracked(tape, x))
    return _compute.activation(_to_raw(x), op_name)


def relu(x: Any) -> Any:
    return _activation(x, "relu")


def gelu(x: Any) -> Any:
    return _activation(x, "gelu")


def silu(x: Any) -> Any:
    return _activation(x, "silu")


def sigmoid(x: Any) -> Any:
    return _activation(x, "sigmoid")


def tanh(x: Any) -> Any:
    return _activation(x, "tanh")


def add(a: Any, b: Any) -> Any:
    if _should_track(a, b):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.add(_to_tracked(tape, a), _to_tracked(tape, b))
    return _compute.add(_to_raw(a), _to_raw(b))


def sub(a: Any, b: Any) -> Any:
    if _should_track(a, b):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.sub(_to_tracked(tape, a), _to_tracked(tape, b))
    return _compute.sub(_to_raw(a), _to_raw(b))


def scale(a: Any, factor: float) -> Any:
    f = float(factor)
    if _should_track(a):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.scale(_to_tracked(tape, a), f)
    raw = _to_raw(a)
    scaled = [v * f for v in raw.tolist()]
    return Tensor.from_list(scaled, list(raw.shape))


def mul(a: Any, b: Any) -> Any:
    if _should_track(a, b):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.mul(_to_tracked(tape, a), _to_tracked(tape, b))
    return _compute.mul(_to_raw(a), _to_raw(b))


def div(a: Any, b: Any) -> Any:
    """Elementwise or scalar division (`a / b`), blocking zero or non-finite divisors."""
    import math

    ub = _unwrap(b)
    if isinstance(ub, (int, float)):
        fb = float(ub)
        if not math.isfinite(fb) or fb == 0.0:
            raise ValueError("functional.div: zero or non-finite scalar divisor")
        return scale(a, 1.0 / fb)
    raw_b = _to_raw(ub)
    b_vals = raw_b.tolist()
    inv_vals: list[float] = []
    for v in b_vals:
        if not math.isfinite(v) or v == 0.0:
            raise ValueError("functional.div: zero or non-finite tensor divisor")
        inv_vals.append(1.0 / v)
    inv_t = Tensor.from_list(inv_vals, list(raw_b.shape))
    return mul(a, inv_t)


def matmul(a: Any, b: Any) -> Any:
    if _should_track(a, b):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.matmul(_to_tracked(tape, a), _to_tracked(tape, b))
    return _compute.matmul(_to_raw(a), _to_raw(b))


def matmul_epilogue(
    a: Any,
    b: Any,
    transpose_b: bool = False,
    bias: Any | None = None,
    epilogue: str = "none",
    device: Any = "cpu",
) -> Any:
    """Fused Linear + Bias + Activation (`D = epilogue(A @ op(B) + bias)`).

    Device-agnostic (`device`: `"auto"`, `"cpu"`, `"cuda"`, `"rocm"`, `"metal"`,
    `"vulkan"`, `"tpu"`, `"npu"`, or `synop.Device`). Dispatches to hardware
    epilogue kernels where supported (e.g., cuBLASLt `BIAS`/`RELU_BIAS`/`GELU_BIAS`)
    or portable backend fallback; inside a tracked `GradEngine` context, falls back
    to differentiable tape ops.
    """
    if _should_track(a, b) or (bias is not None and _should_track(bias)):
        if transpose_b:
            raise ValueError(
                "functional.matmul_epilogue with transpose_b=True is only supported in inference/untracked mode"
            )
        y = matmul(a, b)
        if bias is not None:
            y = add(y, bias)
        epi = epilogue.strip().lower()
        if epi in ("", "none", "default"):
            return y
        if epi == "relu":
            return relu(y)
        if epi == "gelu":
            return gelu(y)
        raise ValueError(f"unknown matmul epilogue '{epilogue}'")
    return _compute.matmul_epilogue(
        _to_raw(a),
        _to_raw(b),
        transpose_b,
        _to_raw(bias) if bias is not None else None,
        epilogue,
        device,
    )


def softmax(x: Any) -> Any:
    if _should_track(x):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.softmax(_to_tracked(tape, x))
    return _compute.softmax(_to_raw(x))


def rmsnorm(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    if _should_track(x, weight):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.rmsnorm(_to_tracked(tape, x), _to_tracked(tape, weight), eps)
    return _compute.rmsnorm(_to_raw(x), _to_raw(weight), eps)


def cross_entropy(logits: Any, targets: Tensor) -> LossValue:
    eng = get_active_engine()
    u_logits = _unwrap(logits)
    u_targets = _unwrap(targets)
    if isinstance(u_logits, _TrackedTensor):
        tape = eng.ensure_tape()
        loss_val, loss_id = tape.cross_entropy_loss(u_logits, u_targets)
        return LossValue(loss_val, loss_id, eng)
    tape = _ag.Tape()
    tl = tape.leaf(u_logits, requires_grad=False)
    loss_val, loss_id = tape.cross_entropy_loss(tl, u_targets)
    return LossValue(loss_val, loss_id, eng)


def mse_loss(pred: Any, target: Tensor) -> LossValue:
    eng = get_active_engine()
    u_pred = _unwrap(pred)
    u_target = _unwrap(target)
    if isinstance(u_pred, _TrackedTensor):
        tape = eng.ensure_tape()
        loss_val, loss_id = tape.mse_loss(u_pred, u_target)
        return LossValue(loss_val, loss_id, eng)
    tape = _ag.Tape()
    tp = tape.leaf(u_pred, requires_grad=False)
    loss_val, loss_id = tape.mse_loss(tp, u_target)
    return LossValue(loss_val, loss_id, eng)


from synop.l4_nn_inspect.functional_ext import (
    adaln_zero,
    causal_conv3d,
    conformer_conv_module,
    ctc_loss,
    dino_koleo_loss,
    flex_attention,
    fno2d_spectral_conv,
    gated_deltanet,
    gla,
    gnn_segment_softmax,
    mamba2_ssd,
    mhc_sinkhorn_residual,
    moe_swiglu_ffn,
    mrope_3d,
    natten_2d,
    patchify_3d,
    roi_align_2d,
    video_sta_3d,
)

from synop.l4_nn_inspect.nn_losses import (
    binary_cross_entropy,
    binary_cross_entropy_with_logits,
    cosine_embedding_loss,
    gaussian_nll_loss,
    hinge_embedding_loss,
    huber_loss,
    kl_div,
    l1_loss,
    margin_ranking_loss,
    multi_margin_loss,
    multilabel_margin_loss,
    multilabel_soft_margin_loss,
    nll_loss,
    poisson_nll_loss,
    smooth_l1_loss,
    soft_margin_loss,
    triplet_margin_loss,
)
from synop.l4_nn_inspect.functional_nn import (
    adaptive_avg_pool1d,
    adaptive_avg_pool2d,
    adaptive_avg_pool3d,
    adaptive_max_pool2d,
    affine_grid,
    avg_pool1d,
    avg_pool2d,
    avg_pool3d,
    batch_norm,
    celu,
    conv1d,
    conv2d,
    conv3d,
    conv_transpose1d,
    conv_transpose2d,
    conv_transpose3d,
    cosine_similarity,
    dropout,
    elu,
    embedding,
    fold,
    glu,
    grid_sample,
    group_norm,
    hardsigmoid,
    hardswish,
    hardtanh,
    instance_norm,
    interpolate,
    layer_norm,
    leaky_relu,
    linear,
    log_softmax,
    max_pool1d,
    max_pool2d,
    max_pool3d,
    mish,
    normalize,
    one_hot,
    pad,
    pairwise_distance,
    pixel_shuffle,
    pixel_unshuffle,
    prelu,
    relu6,
    rms_norm,
    scaled_dot_product_attention,
    selu,
    softplus,
    softsign,
    unfold,
)

__all__ = [
    "relu",
    "gelu",
    "silu",
    "sigmoid",
    "tanh",
    "add",
    "sub",
    "scale",
    "mul",
    "div",
    "matmul",
    "matmul_epilogue",
    "softmax",
    "rmsnorm",
    "cross_entropy",
    "mse_loss",
    "nll_loss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "l1_loss",
    "smooth_l1_loss",
    "huber_loss",
    "kl_div",
    "cosine_embedding_loss",
    "margin_ranking_loss",
    "triplet_margin_loss",
    "poisson_nll_loss",
    "gaussian_nll_loss",
    "hinge_embedding_loss",
    "soft_margin_loss",
    "multi_margin_loss",
    "multilabel_margin_loss",
    "multilabel_soft_margin_loss",
    "adaln_zero",
    "mrope_3d",
    "roi_align_2d",
    "causal_conv3d",
    "patchify_3d",
    "conformer_conv_module",
    "ctc_loss",
    "gnn_segment_softmax",
    "fno2d_spectral_conv",
    "gla",
    "gated_deltanet",
    "mamba2_ssd",
    "natten_2d",
    "video_sta_3d",
    "flex_attention",
    "moe_swiglu_ffn",
    "mhc_sinkhorn_residual",
    "dino_koleo_loss",
]
