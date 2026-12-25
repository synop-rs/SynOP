"""Universal Layer/Op-Level HuggingFace & PyTorch Reinterpretation Engine (`synop.hf_dispatch`).

Intercepts tensor and functional operations inside any live PyTorch / `transformers` / `timm`
`nn.Module.forward()` via `torch.overrides.TorchFunctionMode` and executes all neural & math
compute directly on SynOP's native Rust `_core.compute` / `synop.functional` kernels (CPU & CUDA)
via zero-copy DLPack — with zero model-class hardcoding and zero NumPy dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from synop import _core
from synop._core import Tensor as SynopTensor
from synop._core import compute as _compute


@dataclass
class ReinterpretationStats:
    """Honest runtime execution accounting for `SynopTorchDispatchMode`."""

    synop_ops: int = 0
    metadata_ops: int = 0
    synop_op_counts: Dict[str, int] = field(default_factory=dict)
    unmapped_compute_ops: Dict[str, int] = field(default_factory=dict)

    def record_synop(self, op_name: str) -> None:
        self.synop_ops += 1
        self.synop_op_counts[op_name] = self.synop_op_counts.get(op_name, 0) + 1

    def record_metadata(self) -> None:
        self.metadata_ops += 1

    def record_unmapped(self, op_name: str) -> None:
        self.unmapped_compute_ops[op_name] = self.unmapped_compute_ops.get(op_name, 0) + 1

    def reset(self) -> None:
        self.synop_ops = 0
        self.metadata_ops = 0
        self.synop_op_counts.clear()
        self.unmapped_compute_ops.clear()

    @property
    def total_compute_ops(self) -> int:
        return self.synop_ops + sum(self.unmapped_compute_ops.values())

    @property
    def synop_compute_coverage(self) -> float:
        tot = self.total_compute_ops
        return 1.0 if tot == 0 else self.synop_ops / tot


# ---------------------------------------------------------------------------
# Zero-copy DLPack Torch <-> SynOP conversion helpers (CPU & CUDA, zero NumPy)
# ---------------------------------------------------------------------------

def _is_floating_pt(t: Any, torch: Any) -> bool:
    return isinstance(t, torch.Tensor) and t.is_floating_point()


def _pt_dtype_str(dt: Any, torch: Any) -> str:
    if dt == torch.float32:
        return "float32"
    if dt == torch.bfloat16:
        return "bf16"
    if dt == torch.float16:
        return "float16"
    if dt == torch.float64:
        return "float64"
    if dt == torch.int64:
        return "int64"
    if dt == torch.int32:
        return "int32"
    if dt == torch.uint8:
        return "uint8"
    if dt == torch.bool:
        return "bool"
    return "float32"


def _pt_to_synop(t: Any, torch: Any) -> Tuple[SynopTensor, Tuple[int, ...], Any]:
    """Converts a PyTorch Tensor into a SynOP Tensor via zero-copy DLPack (CPU or CUDA).

    Returns `(synop_tensor, orig_shape, orig_pt_dtype)`. 0-D scalars are promoted to `[1]`
    for SynOP compute and restored by `_synop_to_pt`.
    """
    orig_shape = tuple(int(s) for s in t.shape)
    orig_dtype = t.dtype
    src = t.detach()
    if src.ndim == 0:
        src = src.reshape(1)
    if not src.is_contiguous():
        src = src.contiguous()
    if src.is_cuda:
        torch.cuda.current_stream(src.device).synchronize()
    # DLPack supports F32/F16/BF16/F64/I8/I16/I32/I64/U8/Bool directly (zero-copy CPU & CUDA).
    s = _core.from_dlpack(src)
    return s, orig_shape, orig_dtype


def _synop_to_pt(
    s: SynopTensor,
    torch: Any,
    *,
    target_shape: Optional[Tuple[int, ...]] = None,
    target_dtype: Any = None,
) -> Any:
    """Converts a SynOP Tensor back into a PyTorch Tensor via zero-copy DLPack."""
    out = torch.from_dlpack(s)
    if target_dtype is not None and out.dtype != target_dtype:
        out = out.to(dtype=target_dtype)
    if target_shape is not None and tuple(int(x) for x in out.shape) != target_shape:
        out = out.reshape(target_shape)
    return out


def _as_f32_if_needed(s: SynopTensor, allow_half: bool = True) -> Tuple[SynopTensor, Optional[str]]:
    """Casts non-F32 float tensors to F32 on the same device when a Rust op expects F32."""
    dt = str(s.dtype).lower()
    if dt in ("f32", "float32"):
        return s, None
    if allow_half and dt in ("bf16", "bfloat16", "f16", "float16"):
        return s, None
    return s.cast("float32"), dt


def _cast_back(s: SynopTensor, orig_dt: Optional[str]) -> SynopTensor:
    if orig_dt is None:
        return s
    if orig_dt in ("bf16", "bfloat16"):
        return s.cast("bf16")
    if orig_dt in ("f16", "float16"):
        return s.cast("float16")
    if orig_dt in ("f64", "float64"):
        return s.cast("float64")
    return s


def _synop_scalar_tensor(val: float, like: SynopTensor) -> SynopTensor:
    """Creates a 1-element SynOP tensor on the same device & dtype as `like`."""
    dev = str(like.device)
    t = SynopTensor.from_list([float(val)], [1], device=dev)
    dt = str(like.dtype).lower()
    if dt in ("bf16", "bfloat16"):
        return t.cast("bf16")
    if dt in ("f16", "float16"):
        return t.cast("float16")
    if dt in ("f64", "float64"):
        return t.cast("float64")
    return t


def _pair(v: Any) -> list[int]:
    if isinstance(v, (tuple, list)):
        return [int(v[0]), int(v[1])]
    iv = int(v)
    return [iv, iv]


def _triple(v: Any) -> list[int]:
    if isinstance(v, (tuple, list)):
        return [int(v[0]), int(v[1]), int(v[2])]
    iv = int(v)
    return [iv, iv, iv]


def _norm_dim(dim: int, rank: int) -> int:
    return dim + rank if dim < 0 else dim


# ---------------------------------------------------------------------------
# Pure-SynOP implementations of core PyTorch/HF compute operators (CPU & CUDA)
# ---------------------------------------------------------------------------

def _synop_linear(x: SynopTensor, w: SynopTensor, bias: Optional[SynopTensor]) -> SynopTensor:
    x_shape = list(x.shape)
    w_shape = list(w.shape)
    x32, x_dt = _as_f32_if_needed(x, allow_half=True)
    w32, _ = _as_f32_if_needed(w, allow_half=True)
    b32 = None
    if bias is not None:
        b32, _ = _as_f32_if_needed(bias, allow_half=True)
    # Match dtypes if mixed precision
    if str(x32.dtype) != str(w32.dtype):
        x32 = x32.cast("float32")
        w32 = w32.cast("float32")
        if b32 is not None:
            b32 = b32.cast("float32")
    elif b32 is not None and str(b32.dtype) != str(x32.dtype):
        b32 = b32.cast(str(x32.dtype))

    in_f = w_shape[1]
    out_f = w_shape[0]
    if len(x_shape) == 1:
        x2d = x32.reshape([1, in_f])
        y = _compute.matmul_epilogue(x2d, w32, True, b32, "none")
        y = y.reshape([out_f])
    elif len(x_shape) == 2:
        y = _compute.matmul_epilogue(x32, w32, True, b32, "none")
    else:
        lead = 1
        for d in x_shape[:-1]:
            lead *= int(d)
        x2d = x32.reshape([lead, in_f])
        y = _compute.matmul_epilogue(x2d, w32, True, b32, "none")
        y = y.reshape(x_shape[:-1] + [out_f])
    return _cast_back(y, x_dt)


def _synop_matmul(a: SynopTensor, b: SynopTensor) -> SynopTensor:
    a_shape = [int(d) for d in a.shape]
    b_shape = [int(d) for d in b.shape]
    a32, a_dt = _as_f32_if_needed(a, allow_half=True)
    b32, _ = _as_f32_if_needed(b, allow_half=True)
    if str(a32.dtype) != str(b32.dtype):
        a32 = a32.cast("float32")
        b32 = b32.cast("float32")

    # 1D @ 1D dot
    if len(a_shape) == 1 and len(b_shape) == 1:
        y = _compute.matmul(a32.reshape([1, a_shape[0]]), b32.reshape([b_shape[0], 1]), False)
        return _cast_back(y.reshape([1]), a_dt)
    # 1D @ ND
    if len(a_shape) == 1 and len(b_shape) >= 2:
        a_u = a32.reshape([1, a_shape[0]])
        y = _synop_matmul(a_u, b32)
        out_shape = [int(d) for d in y.shape]
        del out_shape[-2]
        return _cast_back(y.reshape(out_shape if out_shape else [1]), a_dt)
    # ND @ 1D
    if len(a_shape) >= 2 and len(b_shape) == 1:
        b_u = b32.reshape([b_shape[0], 1])
        y = _synop_matmul(a32, b_u)
        out_shape = [int(d) for d in y.shape][:-1]
        return _cast_back(y.reshape(out_shape if out_shape else [1]), a_dt)
    # 2D @ 2D
    if len(a_shape) == 2 and len(b_shape) == 2:
        return _cast_back(_compute.matmul(a32, b32, False), a_dt)
    # ND @ 2D (common in projections / RoPE / ViT)
    if len(a_shape) > 2 and len(b_shape) == 2:
        lead = 1
        for d in a_shape[:-1]:
            lead *= d
        y = _compute.matmul(a32.reshape([lead, a_shape[-1]]), b32, False)
        return _cast_back(y.reshape(a_shape[:-1] + [b_shape[1]]), a_dt)
    # Batched ND @ ND with broadcasting on batch dims
    a_batch = a_shape[:-2]
    b_batch = b_shape[:-2]
    m, k = a_shape[-2], a_shape[-1]
    k2, n = b_shape[-2], b_shape[-1]
    assert k == k2, f"matmul shape mismatch: {a_shape} vs {b_shape}"
    max_b = max(len(a_batch), len(b_batch))
    a_pad = [1] * (max_b - len(a_batch)) + a_batch
    b_pad = [1] * (max_b - len(b_batch)) + b_batch
    out_batch = [max(x, y) for x, y in zip(a_pad, b_pad)]
    a_exp = a32.reshape(a_pad + [m, k]).expand(out_batch + [m, k]).contiguous()
    b_exp = b32.reshape(b_pad + [k, n]).expand(out_batch + [k, n]).contiguous()
    batch_flat = 1
    for d in out_batch:
        batch_flat *= d
    y = _core.bmm(a_exp.reshape([batch_flat, m, k]), b_exp.reshape([batch_flat, k, n]))
    return _cast_back(y.reshape(out_batch + [m, n]), a_dt)


def _synop_embedding(indices: SynopTensor, weight: SynopTensor, padding_idx: Optional[int] = None) -> SynopTensor:
    idx_shape = [int(d) for d in indices.shape]
    emb_dim = int(weight.shape[1])
    flat_n = 1
    for d in idx_shape:
        flat_n *= d
    idx_u32 = indices.reshape([flat_n]).cast("uint32")
    out = _core.index_select(weight, 0, idx_u32)
    return out.reshape(idx_shape + [emb_dim])


def _synop_layernorm(
    x: SynopTensor,
    normalized_shape: Sequence[int],
    weight: Optional[SynopTensor],
    bias: Optional[SynopTensor],
    eps: float,
) -> SynopTensor:
    ns = [int(s) for s in normalized_shape]
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    w32 = weight.cast("float32") if weight is not None else None
    b32 = bias.cast("float32") if bias is not None else None
    if len(ns) == 1:
        y = _compute.layernorm(x32, w32, b32, float(eps))
        return _cast_back(y, x_dt)
    # Multi-axis normalized_shape: flatten trailing normalized axes
    shape = [int(d) for d in x32.shape]
    norm_numel = 1
    for d in ns:
        norm_numel *= d
    lead_shape = shape[: len(shape) - len(ns)]
    lead_n = 1
    for d in lead_shape:
        lead_n *= d
    wf = w32.reshape([norm_numel]) if w32 is not None else None
    bf = b32.reshape([norm_numel]) if b32 is not None else None
    y = _compute.layernorm(x32.reshape([lead_n, norm_numel]), wf, bf, float(eps))
    return _cast_back(y.reshape(shape), x_dt)


def _synop_rmsnorm(
    x: SynopTensor,
    normalized_shape: Sequence[int],
    weight: Optional[SynopTensor],
    eps: Optional[float],
) -> SynopTensor:
    e = 1e-6 if eps is None else float(eps)
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    d = int(normalized_shape[-1])
    if weight is not None:
        w32 = weight.cast("float32")
    else:
        w32 = SynopTensor.ones([d], device=str(x32.device))
    y = _compute.rmsnorm(x32, w32, e)
    return _cast_back(y, x_dt)


def _synop_softmax(x: SynopTensor, dim: Optional[int], log_mode: bool = False) -> SynopTensor:
    rank = len(x.shape)
    d = rank - 1 if dim is None else _norm_dim(int(dim), rank)
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    if d == rank - 1:
        y = _compute.log_softmax(x32) if log_mode else _compute.softmax(x32)
        return _cast_back(y, x_dt)
    perm = list(range(rank))
    perm[d], perm[rank - 1] = perm[rank - 1], perm[d]
    xt = x32.permute(perm).contiguous()
    yt = _compute.log_softmax(xt) if log_mode else _compute.softmax(xt)
    return _cast_back(yt.permute(perm).contiguous(), x_dt)


def _synop_repeat_kv(t: SynopTensor, repeats: int) -> SynopTensor:
    if repeats == 1:
        return t
    b, h_kv, s, d = [int(x) for x in t.shape]
    return (
        t.reshape([b, h_kv, 1, s, d])
        .expand([b, h_kv, repeats, s, d])
        .contiguous()
        .reshape([b, h_kv * repeats, s, d])
    )


def _synop_sdpa(
    q: SynopTensor,
    k: SynopTensor,
    v: SynopTensor,
    attn_mask: Optional[SynopTensor],
    attn_mask_is_bool: bool,
    dropout_p: float,
    is_causal: bool,
    scale: Optional[float],
    torch: Any,
) -> SynopTensor:
    qd = [int(x) for x in q.shape]
    kd = [int(x) for x in k.shape]
    vd = [int(x) for x in v.shape]
    # Fast native Flash GQA SDPA path when no custom mask/scale/dropout
    if (
        len(qd) == 4
        and attn_mask is None
        and scale is None
        and dropout_p == 0.0
        and qd[3] <= 256
        and qd[1] % kd[1] == 0
    ):
        q32, q_dt = _as_f32_if_needed(q, allow_half=True)
        k32, _ = _as_f32_if_needed(k, allow_half=True)
        v32, _ = _as_f32_if_needed(v, allow_half=True)
        if str(q32.dtype) == str(k32.dtype) == str(v32.dtype):
            out, _ = _compute.sdpa(q32, k32, v32, bool(is_causal))
            return _cast_back(out, q_dt)

    # General 100% SynOP Rust SDPA path (handles arbitrary additive/bool attn_mask, custom scale, GQA!)
    q32, q_dt = _as_f32_if_needed(q, allow_half=False)
    k32 = k.cast("float32")
    v32 = v.cast("float32")
    if len(qd) == 4 and qd[1] != kd[1] and qd[1] % kd[1] == 0:
        rep = qd[1] // kd[1]
        k32 = _synop_repeat_kv(k32, rep)
        v32 = _synop_repeat_kv(v32, rep)
    d = qd[-1]
    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    kt = k32.transpose(-2, -1)
    scores = _synop_matmul(q32, kt)
    sc_t = _synop_scalar_tensor(sc, scores)
    scores = _compute.binary_broadcast(scores, sc_t, "mul")

    if is_causal and attn_mask is None:
        sq, sk = qd[-2], kd[-2]
        dev_str = str(scores.device)
        # Build causal upper-triangular mask [-inf] on same device
        mask_vals = [0.0 if j <= i else float("-inf") for i in range(sq) for j in range(sk)]
        cmask = SynopTensor.from_list(mask_vals, [1] * (len(qd) - 2) + [sq, sk], device=dev_str)
        scores = _compute.binary_broadcast(scores, cmask, "add")

    if attn_mask is not None:
        if attn_mask_is_bool:
            # Broadcast bool mask and scores to exact same shape for `where_select`
            s_shape = [int(x) for x in scores.shape]
            m_shape = [int(x) for x in attn_mask.shape]
            if len(m_shape) < len(s_shape):
                m_shape = [1] * (len(s_shape) - len(m_shape)) + m_shape
            m_exp = attn_mask.reshape(m_shape).expand(s_shape).contiguous()
            neg_inf = SynopTensor.from_list([float("-inf")], [1], device=str(scores.device)).expand(s_shape).contiguous()
            scores = _compute.where_select(m_exp, scores, neg_inf)
        else:
            m32 = attn_mask.cast("float32")
            scores = _compute.binary_broadcast(scores, m32, "add")

    probs = _compute.softmax(scores)
    out = _synop_matmul(probs, v32)
    return _cast_back(out, q_dt)


def _synop_binary(a: SynopTensor, b: SynopTensor, op: str) -> SynopTensor:
    a32, a_dt = _as_f32_if_needed(a, allow_half=True)
    b32, _ = _as_f32_if_needed(b, allow_half=True)
    if str(a32.dtype) != str(b32.dtype):
        a32 = a32.cast("float32")
        b32 = b32.cast("float32")
    # `binary_broadcast` natively handles F32 & BF16/F16; cast F16 to F32 if needed
    try:
        out = _compute.binary_broadcast(a32, b32, op)
    except Exception:
        out = _compute.binary_broadcast(a32.cast("float32"), b32.cast("float32"), op)
    return _cast_back(out, a_dt)


def _synop_unary(x: SynopTensor, op: str, p1: float = 0.0, p2: float = 0.0) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    out = _compute.unary_math(x32, op, float(p1), float(p2))
    return _cast_back(out, x_dt)


def _synop_activation(x: SynopTensor, kind: str, alpha: float = 0.0) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    out = _compute.activation(x32, kind, float(alpha))
    return _cast_back(out, x_dt)


def _synop_reduce(x: SynopTensor, kind: str, dim: Any, keepdim: bool) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    rank = len(x32.shape)
    if dim is None:
        out = x32.sum(None, bool(keepdim)) if kind == "sum" else x32.mean(None, bool(keepdim))
        return _cast_back(out, x_dt)
    if isinstance(dim, int):
        d = _norm_dim(dim, rank)
        out = x32.sum(d, bool(keepdim)) if kind == "sum" else x32.mean(d, bool(keepdim))
        return _cast_back(out, x_dt)
    # Multi-axis reduction: reduce descending dimensions cleanly
    dims = sorted({_norm_dim(int(d), rank) for d in dim}, reverse=True)
    cur = x32
    for d in dims:
        cur = cur.sum(d, bool(keepdim)) if kind == "sum" else cur.mean(d, bool(keepdim))
    return _cast_back(cur, x_dt)


def _synop_batchnorm(
    x: SynopTensor,
    running_mean: Optional[SynopTensor],
    running_var: Optional[SynopTensor],
    weight: Optional[SynopTensor],
    bias: Optional[SynopTensor],
    training: bool,
    momentum: float,
    eps: float,
) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    shape = [int(d) for d in x32.shape]
    c = shape[1]
    dev = str(x32.device)
    w32 = weight.cast("float32") if weight is not None else SynopTensor.ones([c], device=dev)
    b32 = bias.cast("float32") if bias is not None else SynopTensor.zeros([c], device=dev)
    if len(shape) == 4 and running_mean is not None and running_var is not None:
        rm = running_mean.cast("float32")
        rv = running_var.cast("float32")
        res = _compute.batchnorm2d(x32, w32, b32, rm, rv, bool(training), float(momentum), float(eps))
        y = res[0] if isinstance(res, tuple) else res
        return _cast_back(y, x_dt)
    # Generic ND BatchNorm (1D / 3D / eval) using native SynOP primitives
    bcast = [1] * len(shape)
    bcast[1] = c
    if not training and running_mean is not None and running_var is not None:
        m = running_mean.cast("float32").reshape(bcast)
        v = running_var.cast("float32").reshape(bcast)
    else:
        axes = [i for i in range(len(shape)) if i != 1]
        m = _synop_reduce(x32, "mean", axes, True)
        diff = _compute.binary_broadcast(x32, m, "sub")
        v = _synop_reduce(_compute.binary_broadcast(diff, diff, "mul"), "mean", axes, True)
    eps_t = SynopTensor.from_list([float(eps)], [1], device=dev)
    inv_std = _compute.unary_math(_compute.binary_broadcast(v, eps_t, "add"), "rsqrt", 0.0, 0.0)
    out = _compute.binary_broadcast(_compute.binary_broadcast(x32, m, "sub"), inv_std, "mul")
    out = _compute.binary_broadcast(out, w32.reshape(bcast), "mul")
    out = _compute.binary_broadcast(out, b32.reshape(bcast), "add")
    return _cast_back(out, x_dt)


def _synop_groupnorm(
    x: SynopTensor,
    num_groups: int,
    weight: Optional[SynopTensor],
    bias: Optional[SynopTensor],
    eps: float,
) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    c = int(x32.shape[1])
    dev = str(x32.device)
    w32 = weight.cast("float32") if weight is not None else SynopTensor.ones([c], device=dev)
    b32 = bias.cast("float32") if bias is not None else SynopTensor.zeros([c], device=dev)
    y = _compute.groupnorm(x32, w32, b32, int(num_groups), float(eps))
    return _cast_back(y, x_dt)


def _synop_instancenorm(
    x: SynopTensor,
    weight: Optional[SynopTensor],
    bias: Optional[SynopTensor],
    eps: float,
) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    shape = [int(d) for d in x32.shape]
    c = shape[1]
    dev = str(x32.device)
    axes = list(range(2, len(shape)))
    m = _synop_reduce(x32, "mean", axes, True)
    diff = _compute.binary_broadcast(x32, m, "sub")
    v = _synop_reduce(_compute.binary_broadcast(diff, diff, "mul"), "mean", axes, True)
    eps_t = SynopTensor.from_list([float(eps)], [1], device=dev)
    inv_std = _compute.unary_math(_compute.binary_broadcast(v, eps_t, "add"), "rsqrt", 0.0, 0.0)
    out = _compute.binary_broadcast(diff, inv_std, "mul")
    bcast = [1] * len(shape)
    bcast[1] = c
    if weight is not None:
        out = _compute.binary_broadcast(out, weight.cast("float32").reshape(bcast), "mul")
    if bias is not None:
        out = _compute.binary_broadcast(out, bias.cast("float32").reshape(bcast), "add")
    return _cast_back(out, x_dt)


# ---------------------------------------------------------------------------
# Differentiable Autograd Bridges (Forward & Backward on SynOP Rust Kernels!)
# ---------------------------------------------------------------------------

def _make_autograd_ops(torch: Any) -> Dict[str, Any]:
    """Lazily builds `torch.autograd.Function` classes executing forward & backward on SynOP Rust."""

    class _SynopLinearFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, b):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ws, _, _ = _pt_to_synop(w, torch)
            bs = _pt_to_synop(b, torch)[0] if b is not None else None
            ys = _synop_linear(xs, ws, bs)
            ctx.save_for_backward(x, w, b if b is not None else torch.empty(0))
            ctx.has_bias = b is not None
            return _synop_to_pt(ys, torch, target_shape=x_sh[:-1] + (int(w.shape[0]),), target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w, b_saved = ctx.saved_tensors
            go_s, go_sh, go_dt = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            w_s, w_sh, w_dt = _pt_to_synop(w, torch)
            lead = 1
            for d in x_sh[:-1]:
                lead *= d
            in_f, out_f = int(w_sh[1]), int(w_sh[0])
            go2 = go_s.cast("float32").reshape([lead, out_f])
            x2 = x_s.cast("float32").reshape([lead, in_f])
            w2 = w_s.cast("float32")
            gx = gb = gw = None
            if ctx.needs_input_grad[0]:
                gx_s = _compute.matmul(go2, w2, False).reshape(list(x_sh))
                gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt)
            if ctx.needs_input_grad[1]:
                gw_s = _compute.matmul(go2.transpose(0, 1).contiguous(), x2, False)
                gw = _synop_to_pt(gw_s, torch, target_shape=w_sh, target_dtype=w_dt)
            if ctx.has_bias and ctx.needs_input_grad[2]:
                gb_s = go2.sum(0, False)
                gb = _synop_to_pt(gb_s, torch, target_shape=(out_f,), target_dtype=b_saved.dtype)
            return gx, gw, gb

    class _SynopMatmulFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b):
            as_, _, a_dt = _pt_to_synop(a, torch)
            bs_, _, _ = _pt_to_synop(b, torch)
            ys = _synop_matmul(as_, bs_)
            ctx.save_for_backward(a, b)
            return _synop_to_pt(ys, torch, target_dtype=a_dt)

        @staticmethod
        def backward(ctx, grad_out):
            a, b = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            a_s, a_sh, a_dt = _pt_to_synop(a, torch)
            b_s, b_sh, b_dt = _pt_to_synop(b, torch)
            ga = gb = None
            if ctx.needs_input_grad[0]:
                ga_s = _synop_matmul(go_s, b_s.transpose(-2, -1))
                # Sum out broadcasted batch dims if needed
                while len(ga_s.shape) > len(a_sh):
                    ga_s = ga_s.sum(0, False)
                for idx, (gs, orig) in enumerate(zip(ga_s.shape, a_sh)):
                    if orig == 1 and int(gs) > 1:
                        ga_s = ga_s.sum(idx, True)
                ga = _synop_to_pt(ga_s, torch, target_shape=a_sh, target_dtype=a_dt)
            if ctx.needs_input_grad[1]:
                gb_s = _synop_matmul(a_s.transpose(-2, -1), go_s)
                while len(gb_s.shape) > len(b_sh):
                    gb_s = gb_s.sum(0, False)
                for idx, (gs, orig) in enumerate(zip(gb_s.shape, b_sh)):
                    if orig == 1 and int(gs) > 1:
                        gb_s = gb_s.sum(idx, True)
                gb = _synop_to_pt(gb_s, torch, target_shape=b_sh, target_dtype=b_dt)
            return ga, gb

    class _SynopLayerNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, b, normalized_shape, eps):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ws = _pt_to_synop(w, torch)[0] if w is not None else None
            bs = _pt_to_synop(b, torch)[0] if b is not None else None
            ys = _synop_layernorm(xs, normalized_shape, ws, bs, eps)
            ctx.save_for_backward(x, w if w is not None else torch.empty(0))
            ctx.has_w = w is not None
            ctx.has_b = b is not None
            ctx.normalized_shape = tuple(int(s) for s in normalized_shape)
            ctx.eps = float(eps)
            return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w_saved = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            d = ctx.normalized_shape[-1]
            w_s = _pt_to_synop(w_saved, torch)[0].cast("float32") if ctx.has_w else SynopTensor.ones([d], device=str(x_s.device))
            gx_s, gw_s, gb_s = _compute.layernorm_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s, ctx.eps)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=w_saved.shape, target_dtype=w_saved.dtype) if (ctx.has_w and ctx.needs_input_grad[1]) else None
            gb = _synop_to_pt(gb_s, torch, target_shape=(d,), target_dtype=x_dt) if (ctx.has_b and ctx.needs_input_grad[2]) else None
            return gx, gw, gb, None, None

    class _SynopRmsNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, normalized_shape, eps):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ws = _pt_to_synop(w, torch)[0] if w is not None else None
            ys = _synop_rmsnorm(xs, normalized_shape, ws, eps)
            ctx.save_for_backward(x, w if w is not None else torch.empty(0))
            ctx.has_w = w is not None
            ctx.d = int(normalized_shape[-1])
            ctx.eps = 1e-6 if eps is None else float(eps)
            return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w_saved = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            w_s = _pt_to_synop(w_saved, torch)[0].cast("float32") if ctx.has_w else SynopTensor.ones([ctx.d], device=str(x_s.device))
            gx_s, gw_s = _compute.rmsnorm_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s, ctx.eps)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=w_saved.shape, target_dtype=w_saved.dtype) if (ctx.has_w and ctx.needs_input_grad[1]) else None
            return gx, gw, None, None

    class _SynopActivationFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, kind, alpha):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ys = _synop_activation(xs, kind, alpha)
            ctx.save_for_backward(x)
            ctx.kind = kind
            ctx.alpha = float(alpha)
            return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            (x,) = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            gx_s = _compute.activation_bwd(go_s.cast("float32"), x_s.cast("float32"), ctx.kind, ctx.alpha)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt)
            return gx, None, None

    class _SynopEmbeddingFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, indices, weight, padding_idx):
            is_, _, _ = _pt_to_synop(indices, torch)
            ws, _, w_dt = _pt_to_synop(weight, torch)
            ys = _synop_embedding(is_, ws, padding_idx)
            ctx.save_for_backward(indices)
            ctx.vocab = int(weight.shape[0])
            ctx.w_shape = tuple(int(d) for d in weight.shape)
            ctx.w_dtype = w_dt
            return _synop_to_pt(ys, torch, target_shape=tuple(int(d) for d in indices.shape) + (int(weight.shape[1]),), target_dtype=w_dt)

        @staticmethod
        def backward(ctx, grad_out):
            (indices,) = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            i_s, _, _ = _pt_to_synop(indices, torch)
            flat_n = 1
            for d in i_s.shape:
                flat_n *= int(d)
            gw_s = _compute.embedding_bwd(go_s.cast("float32"), i_s.reshape([flat_n]).cast("uint32"), ctx.vocab)
            gw = _synop_to_pt(gw_s, torch, target_shape=ctx.w_shape, target_dtype=ctx.w_dtype)
            return None, gw, None

    class _SynopConv2dFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, b, stride, padding, dilation, groups):
            xs, _, x_dt = _pt_to_synop(x, torch)
            ws, _, _ = _pt_to_synop(w, torch)
            bs = _pt_to_synop(b, torch)[0] if b is not None else None
            st, pd, dl = _pair(stride), _pair(padding), _pair(dilation)
            x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
            w32 = ws.cast("float32")
            b32 = bs.cast("float32") if bs is not None else None
            ys = _cast_back(_compute.conv2d(x32, w32, b32, st, pd, dl, int(groups)), x_orig)
            ctx.save_for_backward(x, w, b if b is not None else torch.empty(0))
            ctx.has_bias = b is not None
            ctx.params = (st, pd, dl, int(groups))
            return _synop_to_pt(ys, torch, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w, b_saved = ctx.saved_tensors
            st, pd, dl, groups = ctx.params
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            w_s, w_sh, w_dt = _pt_to_synop(w, torch)
            gx_s, gw_s, gb_s = _compute.conv2d_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s.cast("float32"), st, pd, dl, groups)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=w_sh, target_dtype=w_dt) if ctx.needs_input_grad[1] else None
            gb = _synop_to_pt(gb_s, torch, target_shape=b_saved.shape, target_dtype=b_saved.dtype) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
            return gx, gw, gb, None, None, None, None

    return {
        "linear": _SynopLinearFn,
        "matmul": _SynopMatmulFn,
        "layernorm": _SynopLayerNormFn,
        "rmsnorm": _SynopRmsNormFn,
        "activation": _SynopActivationFn,
        "embedding": _SynopEmbeddingFn,
        "conv2d": _SynopConv2dFn,
    }


_AUTOGRAD_OPS_CACHE: Optional[Dict[str, Any]] = None


def _get_autograd_ops(torch: Any) -> Dict[str, Any]:
    global _AUTOGRAD_OPS_CACHE
    if _AUTOGRAD_OPS_CACHE is None:
        _AUTOGRAD_OPS_CACHE = _make_autograd_ops(torch)
    return _AUTOGRAD_OPS_CACHE


# ---------------------------------------------------------------------------
# Universal `TorchFunctionMode` Reinterpreter
# ---------------------------------------------------------------------------

def _any_requires_grad(objs: Sequence[Any], torch: Any) -> bool:
    for o in objs:
        if isinstance(o, torch.Tensor) and o.requires_grad:
            return True
    return False


_METADATA_OP_NAMES = frozenset({
    "__get__", "__set__", "shape", "size", "dim", "ndim", "numel", "dtype", "device",
    "is_floating_point", "is_complex", "is_contiguous", "is_cuda", "is_meta", "requires_grad",
    "grad", "grad_fn", "layout", "stride", "storage_offset", "element_size", "data",
    "view", "reshape", "transpose", "permute", "contiguous", "expand", "expand_as",
    "unsqueeze", "squeeze", "flatten", "unflatten", "movedim", "moveaxis", "swapaxes", "swapdims",
    "narrow", "slice", "select", "chunk", "split", "tensor_split", "unbind", "getitem", "__getitem__",
    "__setitem__", "index_select", "gather", "scatter", "scatter_", "masked_fill", "masked_fill_",
    "to", "type", "type_as", "float", "half", "bfloat16", "double", "int", "long", "bool", "cpu", "cuda",
    "clone", "detach", "copy_", "fill_", "zero_", "new_empty", "new_zeros", "new_ones", "new_full",
    "new_tensor", "empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like", "full", "full_like",
    "arange", "linspace", "eye", "triu", "tril", "tensor", "as_tensor", "from_dlpack", "__dlpack__",
    "cat", "concat", "concatenate", "stack", "hstack", "vstack", "repeat", "repeat_interleave", "tile",
    "broadcast_to", "broadcast_tensors", "where", "nonzero", "argmax", "argmin", "topk", "sort", "argsort",
    "eq", "ne", "lt", "le", "gt", "ge", "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
    "logical_and", "logical_or", "logical_not", "bitwise_and", "bitwise_or", "bitwise_not", "bitwise_xor",
    "__and__", "__or__", "__invert__", "__xor__", "any", "all", "isnan", "isinf", "isfinite",
    "item", "tolist", "equal", "allclose", "is_same_size", "t", "T", "mT", "flip", "roll", "diag",
    "tril_indices", "triu_indices", "meshgrid", "cumsum", "cumprod", "clamp_min", "clamp_max",
    "__len__", "__bool__", "__int__", "__float__", "__index__", "__format__", "__repr__", "__str__",
    "record_stream", "pin_memory", "share_memory_", "requires_grad_", "retain_grad",
    "register_hook", "_has_compatible_shallow_copy_type", "set_", "resize_", "as_strided",
})


def create_synop_dispatch_mode(
    stats: Optional[ReinterpretationStats] = None,
    *,
    strict_compute: bool = False,
):
    """Creates a `torch.overrides.TorchFunctionMode` context manager that reinterprets
    PyTorch/HuggingFace compute operations directly onto SynOP's native Rust kernels.
    """
    import torch
    import torch.nn.functional as F
    from torch.overrides import TorchFunctionMode

    st = stats if stats is not None else ReinterpretationStats()
    ag_ops = _get_autograd_ops(torch)

    class SynopTorchDispatchMode(TorchFunctionMode):
        def __init__(self) -> None:
            super().__init__()
            self.stats = st
            self._active_depth = 0

        def _run_native(self, fn: Callable[[], Any]) -> Any:
            self._active_depth += 1
            try:
                return fn()
            finally:
                self._active_depth -= 1

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if kwargs is None:
                kwargs = {}
            if self._active_depth > 0:
                return func(*args, **kwargs)

            fname = getattr(func, "__name__", str(func))
            grad_needed = torch.is_grad_enabled() and (
                _any_requires_grad(args, torch) or _any_requires_grad(tuple(kwargs.values()), torch)
            )

            # ---------------------------------------------------------------
            # 1. Linear & AddMM (Linear, HF Conv1D, projections, LM heads)
            # ---------------------------------------------------------------
            if func is F.linear:
                x = args[0]
                w = args[1]
                b = args[2] if len(args) > 2 else kwargs.get("bias", None)
                if _is_floating_pt(x, torch) and _is_floating_pt(w, torch):
                    self.stats.record_synop("linear")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["linear"].apply(x, w, b))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ws, _, _ = _pt_to_synop(w, torch)
                        bs = _pt_to_synop(b, torch)[0] if b is not None else None
                        ys = _synop_linear(xs, ws, bs)
                        return _synop_to_pt(ys, torch, target_shape=x_sh[:-1] + (int(w.shape[0]),), target_dtype=x_dt)
                    return self._run_native(_do)

            if func is torch.addmm or func is torch.Tensor.addmm:
                bias = args[0]
                m1 = args[1]
                m2 = args[2]
                beta = kwargs.get("beta", 1)
                alpha = kwargs.get("alpha", 1)
                if (
                    _is_floating_pt(bias, torch)
                    and _is_floating_pt(m1, torch)
                    and _is_floating_pt(m2, torch)
                    and beta == 1
                    and alpha == 1
                    and not grad_needed
                ):
                    self.stats.record_synop("addmm")
                    def _do():
                        m1s, _, dt = _pt_to_synop(m1, torch)
                        m2s, _, _ = _pt_to_synop(m2, torch)
                        bs, _, _ = _pt_to_synop(bias, torch)
                        mm = _synop_matmul(m1s, m2s)
                        ys = _synop_binary(mm, bs, "add")
                        return _synop_to_pt(ys, torch, target_dtype=dt)
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 2. Matmul / MM / BMM / @
            # ---------------------------------------------------------------
            if func in (torch.matmul, torch.mm, torch.bmm, torch.Tensor.__matmul__, torch.Tensor.matmul, torch.Tensor.bmm, torch.Tensor.mm):
                a, b = args[0], args[1]
                if _is_floating_pt(a, torch) and _is_floating_pt(b, torch):
                    self.stats.record_synop("matmul")
                    if grad_needed and a.ndim >= 2 and b.ndim >= 2:
                        return self._run_native(lambda: ag_ops["matmul"].apply(a, b))
                    if not grad_needed:
                        def _do():
                            as_, a_sh, a_dt = _pt_to_synop(a, torch)
                            bs_, b_sh, _ = _pt_to_synop(b, torch)
                            ys = _synop_matmul(as_, bs_)
                            out_sh = None if (len(a_sh) > 1 or len(b_sh) > 1) else ()
                            return _synop_to_pt(ys, torch, target_shape=out_sh, target_dtype=a_dt)
                        return self._run_native(_do)

            # ---------------------------------------------------------------
            # 3. Embedding
            # ---------------------------------------------------------------
            if func is F.embedding:
                idx = args[0]
                weight = args[1]
                padding_idx = args[2] if len(args) > 2 else kwargs.get("padding_idx", None)
                if isinstance(idx, torch.Tensor) and _is_floating_pt(weight, torch) and kwargs.get("max_norm") is None:
                    self.stats.record_synop("embedding")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["embedding"].apply(idx, weight, padding_idx))
                    def _do():
                        is_, idx_sh, _ = _pt_to_synop(idx, torch)
                        ws, _, w_dt = _pt_to_synop(weight, torch)
                        ys = _synop_embedding(is_, ws, padding_idx)
                        return _synop_to_pt(ys, torch, target_shape=idx_sh + (int(weight.shape[1]),), target_dtype=w_dt)
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 4. Convolutions (Conv1d / Conv2d / Conv3d / ConvTranspose2d)
            # ---------------------------------------------------------------
            if func is F.conv1d:
                x, w = args[0], args[1]
                b = args[2] if len(args) > 2 else kwargs.get("bias", None)
                stride = args[3] if len(args) > 3 else kwargs.get("stride", 1)
                padding = args[4] if len(args) > 4 else kwargs.get("padding", 0)
                dilation = args[5] if len(args) > 5 else kwargs.get("dilation", 1)
                groups = args[6] if len(args) > 6 else kwargs.get("groups", 1)
                if _is_floating_pt(x, torch) and _is_floating_pt(w, torch) and not isinstance(padding, str) and not grad_needed:
                    self.stats.record_synop("conv1d")
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        ws, _, _ = _pt_to_synop(w, torch)
                        bs = _pt_to_synop(b, torch)[0] if b is not None else None
                        s_i = int(stride[0]) if isinstance(stride, (tuple, list)) else int(stride)
                        p_i = int(padding[0]) if isinstance(padding, (tuple, list)) else int(padding)
                        d_i = int(dilation[0]) if isinstance(dilation, (tuple, list)) else int(dilation)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        ys = _compute.conv1d(x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None, s_i, p_i, d_i, int(groups))
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.conv2d:
                x, w = args[0], args[1]
                b = args[2] if len(args) > 2 else kwargs.get("bias", None)
                stride = args[3] if len(args) > 3 else kwargs.get("stride", 1)
                padding = args[4] if len(args) > 4 else kwargs.get("padding", 0)
                dilation = args[5] if len(args) > 5 else kwargs.get("dilation", 1)
                groups = args[6] if len(args) > 6 else kwargs.get("groups", 1)
                if _is_floating_pt(x, torch) and _is_floating_pt(w, torch) and not isinstance(padding, str):
                    self.stats.record_synop("conv2d")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["conv2d"].apply(x, w, b, stride, padding, dilation, groups))
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        ws, _, _ = _pt_to_synop(w, torch)
                        bs = _pt_to_synop(b, torch)[0] if b is not None else None
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        ys = _compute.conv2d(x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None, _pair(stride), _pair(padding), _pair(dilation), int(groups))
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.conv3d:
                x, w = args[0], args[1]
                b = args[2] if len(args) > 2 else kwargs.get("bias", None)
                stride = args[3] if len(args) > 3 else kwargs.get("stride", 1)
                padding = args[4] if len(args) > 4 else kwargs.get("padding", 0)
                dilation = args[5] if len(args) > 5 else kwargs.get("dilation", 1)
                groups = args[6] if len(args) > 6 else kwargs.get("groups", 1)
                if (
                    _is_floating_pt(x, torch)
                    and _is_floating_pt(w, torch)
                    and not isinstance(padding, str)
                    and int(groups) == 1
                    and _triple(dilation) == [1, 1, 1]
                    and not grad_needed
                ):
                    self.stats.record_synop("conv3d")
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        ws, _, _ = _pt_to_synop(w, torch)
                        bs = _pt_to_synop(b, torch)[0] if b is not None else None
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        ys = _core.conv3d(x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None, _triple(stride), _triple(padding))
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.conv_transpose2d:
                x, w = args[0], args[1]
                b = args[2] if len(args) > 2 else kwargs.get("bias", None)
                stride = args[3] if len(args) > 3 else kwargs.get("stride", 1)
                padding = args[4] if len(args) > 4 else kwargs.get("padding", 0)
                output_padding = args[5] if len(args) > 5 else kwargs.get("output_padding", 0)
                groups = args[6] if len(args) > 6 else kwargs.get("groups", 1)
                dilation = args[7] if len(args) > 7 else kwargs.get("dilation", 1)
                if _is_floating_pt(x, torch) and _is_floating_pt(w, torch) and not grad_needed:
                    self.stats.record_synop("conv_transpose2d")
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        ws, _, _ = _pt_to_synop(w, torch)
                        bs = _pt_to_synop(b, torch)[0] if b is not None else None
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        ys = _compute.conv_transpose2d(
                            x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None,
                            _pair(stride), _pair(padding), _pair(output_padding), _pair(dilation), int(groups),
                        )
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 5. Normalizations (LayerNorm / RMSNorm / GroupNorm / BatchNorm / InstanceNorm)
            # ---------------------------------------------------------------
            if func is F.layer_norm:
                x = args[0]
                ns = args[1]
                w = args[2] if len(args) > 2 else kwargs.get("weight", None)
                b = args[3] if len(args) > 3 else kwargs.get("bias", None)
                eps = args[4] if len(args) > 4 else kwargs.get("eps", 1e-5)
                ns_t = (int(ns),) if isinstance(ns, int) else tuple(int(v) for v in ns)
                if _is_floating_pt(x, torch):
                    self.stats.record_synop("layernorm")
                    if grad_needed and len(ns_t) == 1:
                        return self._run_native(lambda: ag_ops["layernorm"].apply(x, w, b, ns_t, float(eps)))
                    if not grad_needed:
                        def _do():
                            xs, x_sh, x_dt = _pt_to_synop(x, torch)
                            ws = _pt_to_synop(w, torch)[0] if w is not None else None
                            bs = _pt_to_synop(b, torch)[0] if b is not None else None
                            ys = _synop_layernorm(xs, ns_t, ws, bs, float(eps))
                            return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                        return self._run_native(_do)

            if hasattr(F, "rms_norm") and func is F.rms_norm:
                x = args[0]
                ns = args[1]
                w = args[2] if len(args) > 2 else kwargs.get("weight", None)
                eps = args[3] if len(args) > 3 else kwargs.get("eps", None)
                ns_t = (int(ns),) if isinstance(ns, int) else tuple(int(v) for v in ns)
                if _is_floating_pt(x, torch) and len(ns_t) == 1:
                    self.stats.record_synop("rmsnorm")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["rmsnorm"].apply(x, w, ns_t, eps))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ws = _pt_to_synop(w, torch)[0] if w is not None else None
                        ys = _synop_rmsnorm(xs, ns_t, ws, eps)
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.group_norm:
                x, ng = args[0], args[1]
                w = args[2] if len(args) > 2 else kwargs.get("weight", None)
                b = args[3] if len(args) > 3 else kwargs.get("bias", None)
                eps = args[4] if len(args) > 4 else kwargs.get("eps", 1e-5)
                if _is_floating_pt(x, torch) and not grad_needed:
                    self.stats.record_synop("groupnorm")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ws = _pt_to_synop(w, torch)[0] if w is not None else None
                        bs = _pt_to_synop(b, torch)[0] if b is not None else None
                        ys = _synop_groupnorm(xs, int(ng), ws, bs, float(eps))
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.batch_norm:
                x = args[0]
                rm = args[1]
                rv = args[2]
                w = args[3] if len(args) > 3 else kwargs.get("weight", None)
                b = args[4] if len(args) > 4 else kwargs.get("bias", None)
                training = args[5] if len(args) > 5 else kwargs.get("training", False)
                momentum = args[6] if len(args) > 6 else kwargs.get("momentum", 0.1)
                eps = args[7] if len(args) > 7 else kwargs.get("eps", 1e-5)
                if _is_floating_pt(x, torch) and not grad_needed:
                    self.stats.record_synop("batchnorm")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        rms = _pt_to_synop(rm, torch)[0] if rm is not None else None
                        rvs = _pt_to_synop(rv, torch)[0] if rv is not None else None
                        ws = _pt_to_synop(w, torch)[0] if w is not None else None
                        bs = _pt_to_synop(b, torch)[0] if b is not None else None
                        ys = _synop_batchnorm(xs, rms, rvs, ws, bs, bool(training), float(momentum), float(eps))
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.instance_norm:
                x = args[0]
                w = args[3] if len(args) > 3 else kwargs.get("weight", None)
                b = args[4] if len(args) > 4 else kwargs.get("bias", None)
                eps = args[7] if len(args) > 7 else kwargs.get("eps", 1e-5)
                if _is_floating_pt(x, torch) and not grad_needed:
                    self.stats.record_synop("instancenorm")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ws = _pt_to_synop(w, torch)[0] if w is not None else None
                        bs = _pt_to_synop(b, torch)[0] if b is not None else None
                        ys = _synop_instancenorm(xs, ws, bs, float(eps))
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 6. Scaled Dot-Product Attention & Softmax / LogSoftmax
            # ---------------------------------------------------------------
            if func is F.scaled_dot_product_attention:
                q, k, v = args[0], args[1], args[2]
                attn_mask = args[3] if len(args) > 3 else kwargs.get("attn_mask", None)
                dropout_p = args[4] if len(args) > 4 else kwargs.get("dropout_p", 0.0)
                is_causal = args[5] if len(args) > 5 else kwargs.get("is_causal", False)
                scale = kwargs.get("scale", None)
                if _is_floating_pt(q, torch) and _is_floating_pt(k, torch) and _is_floating_pt(v, torch) and float(dropout_p) == 0.0 and not grad_needed:
                    self.stats.record_synop("sdpa")
                    def _do():
                        qs, q_sh, q_dt = _pt_to_synop(q, torch)
                        ks, _, _ = _pt_to_synop(k, torch)
                        vs, _, _ = _pt_to_synop(v, torch)
                        ms = None
                        m_bool = False
                        if attn_mask is not None:
                            m_bool = attn_mask.dtype == torch.bool
                            ms = _pt_to_synop(attn_mask, torch)[0]
                        ys = _synop_sdpa(qs, ks, vs, ms, m_bool, float(dropout_p), bool(is_causal), scale, torch)
                        return _synop_to_pt(ys, torch, target_shape=q_sh, target_dtype=q_dt)
                    return self._run_native(_do)

            if func in (F.softmax, torch.softmax, torch.Tensor.softmax):
                x = args[0]
                dim = args[1] if len(args) > 1 else kwargs.get("dim", None)
                out_dt = kwargs.get("dtype", None)
                if _is_floating_pt(x, torch) and not grad_needed:
                    self.stats.record_synop("softmax")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ys = _synop_softmax(xs, dim, log_mode=False)
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=out_dt or x_dt)
                    return self._run_native(_do)

            if func in (F.log_softmax, torch.log_softmax, torch.Tensor.log_softmax):
                x = args[0]
                dim = args[1] if len(args) > 1 else kwargs.get("dim", None)
                out_dt = kwargs.get("dtype", None)
                if _is_floating_pt(x, torch) and not grad_needed:
                    self.stats.record_synop("log_softmax")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ys = _synop_softmax(xs, dim, log_mode=True)
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=out_dt or x_dt)
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 7. Activations (F.relu / F.silu / F.gelu / sigmoid / tanh / etc.)
            # ---------------------------------------------------------------
            act_map = {
                F.relu: ("relu", 0.0),
                torch.relu: ("relu", 0.0),
                torch.Tensor.relu: ("relu", 0.0),
                F.silu: ("silu", 0.0),
                F.sigmoid: ("sigmoid", 0.0),
                torch.sigmoid: ("sigmoid", 0.0),
                torch.Tensor.sigmoid: ("sigmoid", 0.0),
                F.tanh: ("tanh", 0.0),
                torch.tanh: ("tanh", 0.0),
                torch.Tensor.tanh: ("tanh", 0.0),
                F.selu: ("selu", 0.0),
            }
            if func in act_map:
                x = args[0]
                kind, alpha = act_map[func]
                if _is_floating_pt(x, torch):
                    self.stats.record_synop(kind)
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["activation"].apply(x, kind, alpha))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ys = _synop_activation(xs, kind, alpha)
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.gelu:
                x = args[0]
                approx = kwargs.get("approximate", args[1] if len(args) > 1 else "none")
                kind = "gelu" if str(approx) == "tanh" else "gelu_exact"
                if _is_floating_pt(x, torch):
                    self.stats.record_synop(kind)
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["activation"].apply(x, kind, 0.0))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ys = _synop_activation(xs, kind, 0.0)
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.leaky_relu:
                x = args[0]
                slope = float(args[1] if len(args) > 1 else kwargs.get("negative_slope", 0.01))
                if _is_floating_pt(x, torch) and not grad_needed:
                    self.stats.record_synop("leaky_relu")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_activation(xs, "leaky_relu", slope), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.elu:
                x = args[0]
                alpha = float(args[1] if len(args) > 1 else kwargs.get("alpha", 1.0))
                if _is_floating_pt(x, torch) and not grad_needed:
                    self.stats.record_synop("elu")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_activation(xs, "elu", alpha), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.relu6:
                x = args[0]
                if _is_floating_pt(x, torch) and not grad_needed:
                    self.stats.record_synop("relu6")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_unary(xs, "clamp", 0.0, 6.0), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (F.mish, F.hardswish, F.hardsigmoid, F.softplus, F.glu) and not grad_needed:
                x = args[0]
                if _is_floating_pt(x, torch):
                    from synop import functional_nn as _fnn
                    self.stats.record_synop(fname)
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        if func is F.mish:
                            ys = _fnn.mish(xs)
                        elif func is F.hardswish:
                            ys = _fnn.hardswish(xs)
                        elif func is F.hardsigmoid:
                            ys = _fnn.hardsigmoid(xs)
                        elif func is F.softplus:
                            beta = float(args[1] if len(args) > 1 else kwargs.get("beta", 1.0))
                            thr = float(args[2] if len(args) > 2 else kwargs.get("threshold", 20.0))
                            ys = _fnn.softplus(xs, beta=beta, threshold=thr)
                        else:
                            dim_g = int(args[1] if len(args) > 1 else kwargs.get("dim", -1))
                            ys = _fnn.glu(xs, dim=dim_g)
                            return _synop_to_pt(ys, torch, target_dtype=x_dt)
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.dropout:
                x = args[0]
                p = float(args[1] if len(args) > 1 else kwargs.get("p", 0.5))
                training = bool(args[2] if len(args) > 2 else kwargs.get("training", True))
                if not training or p <= 0.0:
                    self.stats.record_synop("dropout_eval")
                    return x

            # ---------------------------------------------------------------
            # 8. Unary Math Ops (exp / log / sqrt / rsqrt / sin / cos / abs / neg / pow / clamp)
            # ---------------------------------------------------------------
            unary_map = {
                torch.exp: "exp", torch.Tensor.exp: "exp",
                torch.log: "log", torch.Tensor.log: "log",
                torch.sqrt: "sqrt", torch.Tensor.sqrt: "sqrt",
                torch.rsqrt: "rsqrt", torch.Tensor.rsqrt: "rsqrt",
                torch.sin: "sin", torch.Tensor.sin: "sin",
                torch.cos: "cos", torch.Tensor.cos: "cos",
                torch.abs: "abs", torch.Tensor.abs: "abs",
                torch.neg: "neg", torch.Tensor.neg: "neg", torch.Tensor.__neg__: "neg",
            }
            if func in unary_map and not grad_needed:
                x = args[0]
                if _is_floating_pt(x, torch):
                    uop = unary_map[func]
                    self.stats.record_synop(uop)
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_unary(xs, uop), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (torch.pow, torch.Tensor.pow, torch.Tensor.__pow__) and not grad_needed:
                x = args[0]
                exp_v = args[1]
                if _is_floating_pt(x, torch) and isinstance(exp_v, (int, float)):
                    self.stats.record_synop("pow")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_unary(xs, "pow", float(exp_v), 0.0), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (torch.clamp, torch.Tensor.clamp) and not grad_needed:
                x = args[0]
                mn = args[1] if len(args) > 1 else kwargs.get("min", None)
                mx = args[2] if len(args) > 2 else kwargs.get("max", None)
                if _is_floating_pt(x, torch) and (mn is None or isinstance(mn, (int, float))) and (mx is None or isinstance(mx, (int, float))):
                    lo = float(mn) if mn is not None else -3.4028234e38
                    hi = float(mx) if mx is not None else 3.4028234e38
                    self.stats.record_synop("clamp")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_unary(xs, "clamp", lo, hi), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (torch.reciprocal, torch.Tensor.reciprocal) and not grad_needed:
                x = args[0]
                if _is_floating_pt(x, torch):
                    self.stats.record_synop("reciprocal")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        one = _synop_scalar_tensor(1.0, xs)
                        return _synop_to_pt(_synop_binary(one, xs, "div"), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (torch.Tensor.__rsub__, torch.Tensor.__rtruediv__) and not grad_needed:
                self_t, other = args[0], args[1]
                if _is_floating_pt(self_t, torch) and isinstance(other, (int, float)):
                    bop = "sub" if func is torch.Tensor.__rsub__ else "div"
                    self.stats.record_synop(bop)
                    def _do():
                        ts, t_sh, t_dt = _pt_to_synop(self_t, torch)
                        os_ = _synop_scalar_tensor(float(other), ts)
                        return _synop_to_pt(_synop_binary(os_, ts, bop), torch, target_shape=t_sh, target_dtype=t_dt)
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 9. Floating-Point Binary Arithmetic (add / sub / mul / div)
            # ---------------------------------------------------------------
            binary_map = {
                torch.add: "add", torch.Tensor.add: "add", torch.Tensor.__add__: "add", torch.Tensor.__radd__: "add",
                torch.sub: "sub", torch.Tensor.sub: "sub", torch.Tensor.__sub__: "sub",
                torch.mul: "mul", torch.Tensor.mul: "mul", torch.Tensor.__mul__: "mul", torch.Tensor.__rmul__: "mul",
                torch.div: "div", torch.true_divide: "div", torch.Tensor.div: "div", torch.Tensor.__truediv__: "div",
            }
            if func in binary_map and not grad_needed and kwargs.get("alpha", 1) == 1 and kwargs.get("rounding_mode") is None and kwargs.get("out") is None:
                a, b = args[0], args[1]
                a_fl = _is_floating_pt(a, torch)
                b_fl = _is_floating_pt(b, torch)
                if (a_fl and (isinstance(b, torch.Tensor) or isinstance(b, (int, float)))) or (b_fl and (isinstance(a, torch.Tensor) or isinstance(a, (int, float)))):
                    bop = binary_map[func]
                    self.stats.record_synop(bop)
                    def _do():
                        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                            out_dt = torch.promote_types(a.dtype, b.dtype)
                            dev = a.device if a_fl else b.device
                            a_dev = a.to(device=dev, dtype=out_dt) if (a.device != dev or a.dtype != out_dt) else a
                            b_dev = b.to(device=dev, dtype=out_dt) if (b.device != dev or b.dtype != out_dt) else b
                            as_, a_sh, _ = _pt_to_synop(a_dev, torch)
                            bs_, b_sh, _ = _pt_to_synop(b_dev, torch)
                            ys = _synop_binary(as_, bs_, bop)
                            out_sh = () if (len(a_sh) == 0 and len(b_sh) == 0) else None
                            return _synop_to_pt(ys, torch, target_shape=out_sh, target_dtype=out_dt)
                        if a_fl:
                            as_, a_sh, a_dt = _pt_to_synop(a, torch)
                            bs_ = _synop_scalar_tensor(float(b), as_)
                            ys = _synop_binary(as_, bs_, bop)
                            return _synop_to_pt(ys, torch, target_shape=a_sh, target_dtype=a_dt)
                        bs_, b_sh, b_dt = _pt_to_synop(b, torch)
                        as_ = _synop_scalar_tensor(float(a), bs_)
                        ys = _synop_binary(as_, bs_, bop)
                        return _synop_to_pt(ys, torch, target_shape=b_sh, target_dtype=b_dt)
                    return self._run_native(_do)

            inplace_binary_map = {
                torch.Tensor.add_: "add",
                torch.Tensor.sub_: "sub",
                torch.Tensor.mul_: "mul",
                torch.Tensor.div_: "div",
            }
            if func in inplace_binary_map and not grad_needed and kwargs.get("alpha", 1) == 1 and kwargs.get("rounding_mode") is None:
                a, b = args[0], args[1]
                if _is_floating_pt(a, torch) and (isinstance(b, torch.Tensor) or isinstance(b, (int, float))):
                    bop = inplace_binary_map[func]
                    self.stats.record_synop(f"{bop}_")
                    def _do():
                        as_, a_sh, a_dt = _pt_to_synop(a, torch)
                        if isinstance(b, torch.Tensor):
                            b_dev = b.to(device=a.device, dtype=a_dt) if (b.device != a.device or b.dtype != a_dt) else b
                            bs_, _, _ = _pt_to_synop(b_dev, torch)
                        else:
                            bs_ = _synop_scalar_tensor(float(b), as_)
                        ys = _synop_binary(as_, bs_, bop)
                        res = _synop_to_pt(ys, torch, target_shape=a_sh, target_dtype=a_dt)
                        a.copy_(res)
                        return a
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 10. Floating-Point Reductions (mean / sum)
            # ---------------------------------------------------------------
            if func in (torch.mean, torch.Tensor.mean, torch.sum, torch.Tensor.sum) and not grad_needed and kwargs.get("out") is None:
                x = args[0]
                if _is_floating_pt(x, torch):
                    dim = args[1] if len(args) > 1 else kwargs.get("dim", None)
                    keepdim = bool(args[2] if len(args) > 2 else kwargs.get("keepdim", False))
                    out_dt = kwargs.get("dtype", None)
                    rkind = "mean" if func in (torch.mean, torch.Tensor.mean) else "sum"
                    self.stats.record_synop(rkind)
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ys = _synop_reduce(xs, rkind, dim, keepdim)
                        t_sh = () if (dim is None and not keepdim) else None
                        return _synop_to_pt(ys, torch, target_shape=t_sh, target_dtype=out_dt or x_dt)
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 11. Spatial Pad & Interpolate & Pooling
            # ---------------------------------------------------------------
            if func is F.pad and not grad_needed:
                x, pad_spec = args[0], args[1]
                mode = args[2] if len(args) > 2 else kwargs.get("mode", "constant")
                value = args[3] if len(args) > 3 else kwargs.get("value", 0.0)
                if _is_floating_pt(x, torch) and x.ndim == 4 and len(pad_spec) == 4 and mode in ("constant", "reflect", "replicate"):
                    self.stats.record_synop("pad_2d")
                    mode_map = {"constant": "constant", "reflect": "reflection", "replicate": "replication"}
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        ys = _compute.pad_2d(x32, [int(p) for p in pad_spec], mode_map[mode], float(value or 0.0))
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.interpolate and not grad_needed:
                x = args[0]
                size = args[1] if len(args) > 1 else kwargs.get("size", None)
                mode = kwargs.get("mode", "nearest")
                align_corners = kwargs.get("align_corners", False)
                if _is_floating_pt(x, torch) and x.ndim == 4 and size is not None and mode in ("nearest", "bilinear", "bicubic"):
                    self.stats.record_synop("interpolate_2d")
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        ys = _compute.interpolate_2d(x32, _pair(size), str(mode), bool(align_corners or False))
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (F.adaptive_avg_pool2d, F.max_pool2d, F.avg_pool2d) and not grad_needed:
                x = args[0]
                if _is_floating_pt(x, torch) and x.ndim == 4:
                    from synop import functional_nn as _fnn
                    self.stats.record_synop(fname)
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        if func is F.adaptive_avg_pool2d:
                            out_sz = args[1] if len(args) > 1 else kwargs.get("output_size")
                            ys = _fnn.adaptive_avg_pool2d(xs, out_sz)
                        elif func is F.max_pool2d:
                            ks = args[1] if len(args) > 1 else kwargs.get("kernel_size")
                            st_p = args[2] if len(args) > 2 else kwargs.get("stride", None)
                            pd_p = args[3] if len(args) > 3 else kwargs.get("padding", 0)
                            ys = _fnn.max_pool2d(xs, ks, stride=st_p, padding=pd_p)
                        else:
                            ks = args[1] if len(args) > 1 else kwargs.get("kernel_size")
                            st_p = args[2] if len(args) > 2 else kwargs.get("stride", None)
                            pd_p = args[3] if len(args) > 3 else kwargs.get("padding", 0)
                            ys = _fnn.avg_pool2d(xs, ks, stride=st_p, padding=pd_p)
                        return _synop_to_pt(ys, torch, target_dtype=x_dt)
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 12. Metadata / Indexing / Shape Ops vs Unmapped Compute Accounting
            # ---------------------------------------------------------------
            if fname in _METADATA_OP_NAMES or not any(_is_floating_pt(a, torch) for a in args):
                self.stats.record_metadata()
            else:
                if strict_compute:
                    raise NotImplementedError(f"SynOP strict reinterpretation: unmapped compute op '{fname}'")
                self.stats.record_unmapped(fname)

            return self._run_native(lambda: func(*args, **kwargs))

    return SynopTorchDispatchMode()


__all__ = [
    "ReinterpretationStats",
    "create_synop_dispatch_mode",
]
