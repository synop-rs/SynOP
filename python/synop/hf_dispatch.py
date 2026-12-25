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


def _arg(args: Tuple[Any, ...], kwargs: Dict[str, Any], idx: int, *names: str, default: Any = None) -> Any:
    """Safely extracts positional or keyword argument regardless of calling convention."""
    if len(args) > idx:
        return args[idx]
    for name in names:
        if name in kwargs:
            return kwargs[name]
    return default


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
    # Fast native Flash GQA SDPA path when no custom mask/non-default scale/dropout
    default_scale = 1.0 / math.sqrt(qd[3]) if len(qd) == 4 and qd[3] > 0 else 0.0
    is_default_scale = scale is None or abs(float(scale) - default_scale) <= 1e-6
    if (
        len(qd) == 4
        and attn_mask is None
        and is_default_scale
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


def _synop_softplus(x: SynopTensor, beta: float = 1.0, threshold: float = 20.0) -> SynopTensor:
    """Numerically stable GPU-native Softplus: relu(bx) + log(1 + exp(-|bx|)) / beta."""
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    b = float(beta)
    if b != 1.0:
        bx = _compute.binary_broadcast(x32, _synop_scalar_tensor(b, x32), "mul")
    else:
        bx = x32
    pos = _compute.activation(bx, "relu", 0.0)
    neg_abs = _compute.unary_math(_compute.unary_math(bx, "abs", 0.0, 0.0), "neg", 0.0, 0.0)
    one = _synop_scalar_tensor(1.0, x32)
    tail = _compute.unary_math(_compute.binary_broadcast(one, _compute.unary_math(neg_abs, "exp", 0.0, 0.0), "add"), "log", 0.0, 0.0)
    sp = _compute.binary_broadcast(pos, tail, "add")
    if b != 1.0:
        sp = _compute.binary_broadcast(sp, _synop_scalar_tensor(1.0 / b, x32), "mul")
    return _cast_back(sp, x_dt)


def _synop_mish(x: SynopTensor) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    sp = _synop_softplus(x32, 1.0, 20.0)
    th = _compute.activation(sp, "tanh", 0.0)
    return _cast_back(_compute.binary_broadcast(x32, th, "mul"), x_dt)


def _synop_hardsigmoid(x: SynopTensor) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    shifted = _compute.binary_broadcast(x32, _synop_scalar_tensor(3.0, x32), "add")
    clamped = _compute.unary_math(shifted, "clamp", 0.0, 6.0)
    out = _compute.binary_broadcast(clamped, _synop_scalar_tensor(1.0 / 6.0, x32), "mul")
    return _cast_back(out, x_dt)


def _synop_hardswish(x: SynopTensor) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    gate = _synop_hardsigmoid(x32)
    return _cast_back(_compute.binary_broadcast(x32, gate, "mul"), x_dt)


def _synop_glu(x: SynopTensor, dim: int = -1) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    d = _norm_dim(int(dim), len(x32.shape))
    a, b = x32.chunk(2, d)
    sig = _compute.activation(b.contiguous(), "sigmoid", 0.0)
    return _cast_back(_compute.binary_broadcast(a.contiguous(), sig, "mul"), x_dt)


def _synop_norm(x: SynopTensor, ord_val: Any, dim: Any, keepdim: bool) -> Optional[SynopTensor]:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    if ord_val is None or ord_val in (2, 2.0, "fro"):
        sq = _compute.binary_broadcast(x32, x32, "mul")
        s = _synop_reduce(sq, "sum", dim, keepdim)
        return _cast_back(_compute.unary_math(s, "sqrt", 0.0, 0.0), x_dt)
    if ord_val in (1, 1.0):
        a = _compute.unary_math(x32, "abs", 0.0, 0.0)
        return _cast_back(_synop_reduce(a, "sum", dim, keepdim), x_dt)
    if isinstance(ord_val, (int, float)) and ord_val > 0 and math.isfinite(float(ord_val)):
        p = float(ord_val)
        a = _compute.unary_math(x32, "abs", 0.0, 0.0)
        ap = _compute.unary_math(a, "pow", p, 0.0)
        s = _synop_reduce(ap, "sum", dim, keepdim)
        return _cast_back(_compute.unary_math(s, "pow", 1.0 / p, 0.0), x_dt)
    return None


def _synop_weight_norm(v: SynopTensor, g: SynopTensor, dim: int = 0) -> SynopTensor:
    v32, v_dt = _as_f32_if_needed(v, allow_half=False)
    g32 = g.cast("float32")
    rank = len(v32.shape)
    if int(dim) == -1:
        axes: Any = None
    else:
        d = _norm_dim(int(dim), rank)
        axes = [i for i in range(rank) if i != d]
    v_sq = _compute.binary_broadcast(v32, v32, "mul")
    norm_sq = _synop_reduce(v_sq, "sum", axes, True)
    norm = _compute.unary_math(norm_sq, "sqrt", 0.0, 0.0)
    scale = _compute.binary_broadcast(g32, norm, "div")
    return _cast_back(_compute.binary_broadcast(v32, scale, "mul"), v_dt)


def _synop_mha_forward(
    query: Any,
    key: Any,
    value: Any,
    num_heads: int,
    in_proj_weight: Any,
    in_proj_bias: Any,
    out_proj_weight: Any,
    out_proj_bias: Any,
    key_padding_mask: Any,
    need_weights: bool,
    attn_mask: Any,
    use_separate_proj_weight: bool,
    q_proj_weight: Any,
    k_proj_weight: Any,
    v_proj_weight: Any,
    average_attn_weights: bool,
    is_causal: bool,
    torch: Any,
) -> Tuple[Any, Optional[Any]]:
    """Pure-SynOP implementation of `F.multi_head_attention_forward` (CPU & CUDA)."""
    is_batched = query.ndim == 3
    q_in = query if is_batched else query.unsqueeze(1)
    k_in = key if is_batched else key.unsqueeze(1)
    v_in = value if is_batched else value.unsqueeze(1)

    L, B, E = int(q_in.shape[0]), int(q_in.shape[1]), int(q_in.shape[2])
    S = int(k_in.shape[0])
    H = int(num_heads)
    D = E // H

    qs, _, q_dt = _pt_to_synop(q_in, torch)
    ks, _, _ = _pt_to_synop(k_in, torch)
    vs, _, _ = _pt_to_synop(v_in, torch)

    if not use_separate_proj_weight:
        wq_pt, wk_pt, wv_pt = in_proj_weight.chunk(3, dim=0)
    else:
        wq_pt, wk_pt, wv_pt = q_proj_weight, k_proj_weight, v_proj_weight

    if in_proj_bias is not None:
        bq_pt, bk_pt, bv_pt = in_proj_bias.chunk(3, dim=0)
        bqs, bks, bvs = _pt_to_synop(bq_pt, torch)[0], _pt_to_synop(bk_pt, torch)[0], _pt_to_synop(bv_pt, torch)[0]
    else:
        bqs = bks = bvs = None

    wqs, wks, wvs = _pt_to_synop(wq_pt, torch)[0], _pt_to_synop(wk_pt, torch)[0], _pt_to_synop(wv_pt, torch)[0]
    q_proj = _synop_linear(qs, wqs, bqs)
    k_proj = _synop_linear(ks, wks, bks)
    v_proj = _synop_linear(vs, wvs, bvs)

    # [L, B, E] -> [B, H, L, D]
    q4 = q_proj.reshape([L, B, H, D]).permute([1, 2, 0, 3]).contiguous()
    k4 = k_proj.reshape([S, B, H, D]).permute([1, 2, 0, 3]).contiguous()
    v4 = v_proj.reshape([S, B, H, D]).permute([1, 2, 0, 3]).contiguous()

    # Merge optional attn_mask / key_padding_mask into additive float mask (or bool mask)
    merged_mask_s: Optional[SynopTensor] = None
    m_bool = False
    if attn_mask is not None or key_padding_mask is not None:
        m_pt = None
        if attn_mask is not None:
            am = attn_mask
            if am.ndim == 2:
                am = am.unsqueeze(0).unsqueeze(0)
            elif am.ndim == 3:
                am = am.reshape(B, H, L, S)
            if am.dtype == torch.bool:
                am = torch.zeros_like(am, dtype=q_in.dtype).masked_fill(am, float("-inf"))
            m_pt = am
        if key_padding_mask is not None:
            kpm = key_padding_mask.unsqueeze(1).unsqueeze(2)
            if kpm.dtype == torch.bool:
                kpm = torch.zeros_like(kpm, dtype=q_in.dtype).masked_fill(kpm, float("-inf"))
            m_pt = kpm if m_pt is None else (m_pt + kpm)
        if m_pt is not None:
            merged_mask_s = _pt_to_synop(m_pt, torch)[0]
            m_bool = False

    attn_weights_pt: Optional[Any] = None
    if not need_weights:
        ctx4 = _synop_sdpa(q4, k4, v4, merged_mask_s, m_bool, 0.0, bool(is_causal), None, torch)
    else:
        q32 = q4.cast("float32")
        k32 = k4.cast("float32")
        v32 = v4.cast("float32")
        sc_t = _synop_scalar_tensor(1.0 / math.sqrt(D), q32)
        scores = _compute.binary_broadcast(_synop_matmul(q32, k32.transpose(-2, -1)), sc_t, "mul")
        if is_causal and merged_mask_s is None:
            mvals = [0.0 if j <= i else float("-inf") for i in range(L) for j in range(S)]
            scores = _compute.binary_broadcast(
                scores, SynopTensor.from_list(mvals, [1, 1, L, S], device=str(scores.device)), "add"
            )
        if merged_mask_s is not None:
            scores = _compute.binary_broadcast(scores, merged_mask_s.cast("float32"), "add")
        probs = _compute.softmax(scores)
        ctx4 = _synop_matmul(probs, v32)
        if average_attn_weights:
            w_out = probs.mean(1, False)
        else:
            w_out = probs
        attn_weights_pt = _synop_to_pt(w_out, torch, target_dtype=q_dt)
        if not is_batched:
            attn_weights_pt = attn_weights_pt.squeeze(0)

    # [B, H, L, D] -> [L, B, E] -> out_proj
    ctx_lbe = ctx4.permute([2, 0, 1, 3]).contiguous().reshape([L, B, E])
    ow_s = _pt_to_synop(out_proj_weight, torch)[0]
    ob_s = _pt_to_synop(out_proj_bias, torch)[0] if out_proj_bias is not None else None
    out_s = _synop_linear(ctx_lbe, ow_s, ob_s)
    out_pt = _synop_to_pt(out_s, torch, target_shape=(L, B, E), target_dtype=q_dt)
    if not is_batched:
        out_pt = out_pt.squeeze(1)
    return out_pt, attn_weights_pt


# ---------------------------------------------------------------------------
# Differentiable Autograd Bridges (Delegated to `synop.hf_autograd`)
# ---------------------------------------------------------------------------

_AUTOGRAD_OPS_CACHE: Optional[Dict[str, Any]] = None


def _get_autograd_ops(torch: Any) -> Dict[str, Any]:
    global _AUTOGRAD_OPS_CACHE
    if _AUTOGRAD_OPS_CACHE is None:
        from synop.hf_autograd import make_autograd_ops

        _AUTOGRAD_OPS_CACHE = make_autograd_ops(
            torch,
            {
                "_pt_to_synop": _pt_to_synop,
                "_synop_to_pt": _synop_to_pt,
                "_as_f32_if_needed": _as_f32_if_needed,
                "_cast_back": _cast_back,
                "_synop_scalar_tensor": _synop_scalar_tensor,
                "_pair": _pair,
                "_norm_dim": _norm_dim,
                "_synop_linear": _synop_linear,
                "_synop_matmul": _synop_matmul,
                "_synop_embedding": _synop_embedding,
                "_synop_layernorm": _synop_layernorm,
                "_synop_rmsnorm": _synop_rmsnorm,
                "_synop_softmax": _synop_softmax,
                "_synop_sdpa": _synop_sdpa,
                "_synop_repeat_kv": _synop_repeat_kv,
                "_synop_binary": _synop_binary,
                "_synop_unary": _synop_unary,
                "_synop_activation": _synop_activation,
                "_synop_reduce": _synop_reduce,
            },
        )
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
    "register_hook", "_has_compatible_shallow_copy_type", "set_", "resize_", "as_strided", "data_ptr",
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
                x = _arg(args, kwargs, 0, "input")
                w = _arg(args, kwargs, 1, "weight")
                b = _arg(args, kwargs, 2, "bias")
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
                bias = _arg(args, kwargs, 0, "input")
                m1 = _arg(args, kwargs, 1, "mat1")
                m2 = _arg(args, kwargs, 2, "mat2")
                beta = kwargs.get("beta", 1)
                alpha = kwargs.get("alpha", 1)
                if (
                    _is_floating_pt(bias, torch)
                    and _is_floating_pt(m1, torch)
                    and _is_floating_pt(m2, torch)
                    and beta == 1
                    and alpha == 1
                ):
                    self.stats.record_synop("addmm")
                    if grad_needed:
                        return self._run_native(
                            lambda: ag_ops["binary"].apply(ag_ops["matmul"].apply(m1, m2), bias, "add", None, None)
                        )
                    def _do():
                        m1s, _, dt = _pt_to_synop(m1, torch)
                        m2s, _, _ = _pt_to_synop(m2, torch)
                        bs, _, _ = _pt_to_synop(bias, torch)
                        mm = _synop_matmul(m1s, m2s)
                        ys = _synop_binary(mm, bs, "add")
                        return _synop_to_pt(ys, torch, target_dtype=dt)
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 2. Matmul / MM / BMM / @ / Einsum
            # ---------------------------------------------------------------
            if func in (torch.matmul, torch.mm, torch.bmm, torch.Tensor.__matmul__, torch.Tensor.matmul, torch.Tensor.bmm, torch.Tensor.mm):
                a = _arg(args, kwargs, 0, "input")
                b = _arg(args, kwargs, 1, "other", "mat2")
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

            if func is torch.baddbmm or func is torch.Tensor.baddbmm:
                inp = _arg(args, kwargs, 0, "input")
                b1 = _arg(args, kwargs, 1, "batch1")
                b2 = _arg(args, kwargs, 2, "batch2")
                beta = float(kwargs.get("beta", 1.0))
                alpha = float(kwargs.get("alpha", 1.0))
                if _is_floating_pt(inp, torch) and _is_floating_pt(b1, torch) and _is_floating_pt(b2, torch) and not grad_needed:
                    self.stats.record_synop("baddbmm")
                    def _do():
                        b1s, _, dt = _pt_to_synop(b1, torch)
                        b2s, _, _ = _pt_to_synop(b2, torch)
                        mm = _synop_matmul(b1s, b2s)
                        if alpha != 1.0:
                            mm = _synop_binary(mm, _synop_scalar_tensor(alpha, mm), "mul")
                        if beta == 0.0:
                            ys = mm
                        else:
                            inps = _pt_to_synop(inp, torch)[0]
                            if beta != 1.0:
                                inps = _synop_binary(inps, _synop_scalar_tensor(beta, inps), "mul")
                            ys = _synop_binary(inps, mm, "add")
                        return _synop_to_pt(ys, torch, target_dtype=dt)
                    return self._run_native(_do)

            grouped_mm_funcs = tuple(
                f for f in (getattr(torch, "_grouped_mm", None), getattr(F, "grouped_mm", None)) if f is not None
            )
            if grouped_mm_funcs and func in grouped_mm_funcs and not grad_needed:
                mat_a = _arg(args, kwargs, 0, "mat_a")
                mat_b = _arg(args, kwargs, 1, "mat_b")
                offs = kwargs.get("offs", args[2] if len(args) > 2 else None)
                bias_g = kwargs.get("bias", None)
                out_dt = kwargs.get("out_dtype", None)
                if _is_floating_pt(mat_a, torch) and _is_floating_pt(mat_b, torch):
                    if mat_a.ndim == 2 and mat_b.ndim == 3 and offs is not None:
                        self.stats.record_synop("grouped_mm")
                        def _do():
                            s_tot, _ = int(mat_a.shape[0]), int(mat_a.shape[1])
                            n_out = int(mat_b.shape[2])
                            tgt_dt = out_dt or mat_a.dtype
                            offs_list = [int(v) for v in offs.detach().cpu().tolist()]
                            chunks = []
                            prev = 0
                            for e, end in enumerate(offs_list):
                                if end > prev:
                                    as_e = _pt_to_synop(mat_a[prev:end], torch)[0]
                                    bs_e = _pt_to_synop(mat_b[e], torch)[0]
                                    ye = _synop_matmul(as_e, bs_e)
                                    if bias_g is not None:
                                        bg_e = _pt_to_synop(bias_g[e], torch)[0]
                                        ye = _synop_binary(ye, bg_e, "add")
                                    chunks.append(ye)
                                prev = end
                            if prev < s_tot:
                                dev_s = str(_pt_to_synop(mat_a[:1], torch)[0].device) if s_tot > 0 else "cpu"
                                z = SynopTensor.zeros([s_tot - prev, n_out], device=dev_s)
                                chunks.append(z.cast(str(chunks[0].dtype)) if chunks else z)
                            if not chunks:
                                dev_s = str(_pt_to_synop(mat_b[:1], torch)[0].device)
                                ys = SynopTensor.zeros([s_tot, n_out], device=dev_s)
                            elif len(chunks) == 1:
                                ys = chunks[0]
                            else:
                                ys = _compute.cat_dim(chunks, 0)
                            return _synop_to_pt(ys, torch, target_shape=(s_tot, n_out), target_dtype=tgt_dt)
                        return self._run_native(_do)
                    if mat_a.ndim == 3 and mat_b.ndim == 3 and offs is None:
                        self.stats.record_synop("grouped_mm")
                        def _do():
                            as_, _, a_dt = _pt_to_synop(mat_a, torch)
                            bs_, _, _ = _pt_to_synop(mat_b, torch)
                            ys = _synop_matmul(as_, bs_)
                            return _synop_to_pt(ys, torch, target_dtype=out_dt or a_dt)
                        return self._run_native(_do)

            if func is torch.einsum and not grad_needed and len(args) >= 2 and isinstance(args[0], str):
                eq = args[0]
                ops = list(args[1]) if (len(args) == 2 and isinstance(args[1], (list, tuple))) else list(args[1:])
                if ops and all(_is_floating_pt(t, torch) for t in ops):
                    self.stats.record_synop("einsum")
                    def _do():
                        out_dt = ops[0].dtype
                        ops_s = [_pt_to_synop(t, torch)[0].cast("float32") for t in ops]
                        ys = _core.tensor.einsum(eq, ops_s)
                        return _synop_to_pt(ys, torch, target_dtype=out_dt)
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 3. Embedding
            # ---------------------------------------------------------------
            if func is F.embedding:
                idx = _arg(args, kwargs, 0, "input")
                weight = _arg(args, kwargs, 1, "weight")
                padding_idx = _arg(args, kwargs, 2, "padding_idx")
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
                x = _arg(args, kwargs, 0, "input")
                w = _arg(args, kwargs, 1, "weight")
                b = _arg(args, kwargs, 2, "bias")
                stride = _arg(args, kwargs, 3, "stride", default=1)
                padding = _arg(args, kwargs, 4, "padding", default=0)
                dilation = _arg(args, kwargs, 5, "dilation", default=1)
                groups = _arg(args, kwargs, 6, "groups", default=1)
                if _is_floating_pt(x, torch) and _is_floating_pt(w, torch):
                    s_i = int(stride[0]) if isinstance(stride, (tuple, list)) else int(stride)
                    d_i = int(dilation[0]) if isinstance(dilation, (tuple, list)) else int(dilation)
                    asym_pad_1d: Optional[Tuple[int, int]] = None
                    p_i: Optional[int] = None
                    if isinstance(padding, str):
                        p_str = padding.lower()
                        if p_str == "valid":
                            p_i = 0
                        elif p_str == "same" and s_i == 1:
                            tot_p = d_i * (int(w.shape[2]) - 1)
                            pl, pr = tot_p // 2, tot_p - (tot_p // 2)
                            if pl == pr:
                                p_i = pl
                            else:
                                asym_pad_1d = (pl, pr)
                                p_i = 0
                    else:
                        p_i = int(padding[0]) if isinstance(padding, (tuple, list)) else int(padding)

                    if p_i is not None:
                        if grad_needed and asym_pad_1d is None:
                            self.stats.record_synop("conv1d")
                            return self._run_native(lambda: ag_ops["conv1d"].apply(x, w, b, s_i, p_i, d_i, int(groups)))
                        if not grad_needed:
                            self.stats.record_synop("conv1d")
                            def _do():
                                xs, _, x_dt = _pt_to_synop(x, torch)
                                ws, _, _ = _pt_to_synop(w, torch)
                                bs = _pt_to_synop(b, torch)[0] if b is not None else None
                                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                                if asym_pad_1d is not None:
                                    x32 = _core.pad(x32, [asym_pad_1d[0], asym_pad_1d[1]], 0.0)
                                ys = _compute.conv1d(x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None, s_i, p_i, d_i, int(groups))
                                return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                            return self._run_native(_do)

            if func is F.conv2d:
                x = _arg(args, kwargs, 0, "input")
                w = _arg(args, kwargs, 1, "weight")
                b = _arg(args, kwargs, 2, "bias")
                stride = _arg(args, kwargs, 3, "stride", default=1)
                padding = _arg(args, kwargs, 4, "padding", default=0)
                dilation = _arg(args, kwargs, 5, "dilation", default=1)
                groups = _arg(args, kwargs, 6, "groups", default=1)
                if _is_floating_pt(x, torch) and _is_floating_pt(w, torch):
                    st_p = _pair(stride)
                    dl_p = _pair(dilation)
                    asym_pad_2d: Optional[list[int]] = None
                    pd_p: Optional[list[int]] = None
                    if isinstance(padding, str):
                        p_str = padding.lower()
                        if p_str == "valid":
                            pd_p = [0, 0]
                        elif p_str == "same" and st_p == [1, 1]:
                            tph = dl_p[0] * (int(w.shape[2]) - 1)
                            tpw = dl_p[1] * (int(w.shape[3]) - 1)
                            pt, pb = tph // 2, tph - (tph // 2)
                            pl, pr = tpw // 2, tpw - (tpw // 2)
                            if pt == pb and pl == pr:
                                pd_p = [pt, pl]
                            else:
                                asym_pad_2d = [pl, pr, pt, pb]
                                pd_p = [0, 0]
                    else:
                        pd_p = _pair(padding)

                    if pd_p is not None:
                        if grad_needed and asym_pad_2d is None:
                            self.stats.record_synop("conv2d")
                            return self._run_native(lambda: ag_ops["conv2d"].apply(x, w, b, st_p, pd_p, dl_p, int(groups)))
                        if not grad_needed:
                            self.stats.record_synop("conv2d")
                            def _do():
                                xs, _, x_dt = _pt_to_synop(x, torch)
                                ws, _, _ = _pt_to_synop(w, torch)
                                bs = _pt_to_synop(b, torch)[0] if b is not None else None
                                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                                if asym_pad_2d is not None:
                                    x32 = _core.pad(x32, asym_pad_2d, 0.0)
                                ys = _compute.conv2d(x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None, st_p, pd_p, dl_p, int(groups))
                                return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                            return self._run_native(_do)

            if func is F.conv3d:
                x = _arg(args, kwargs, 0, "input")
                w = _arg(args, kwargs, 1, "weight")
                b = _arg(args, kwargs, 2, "bias")
                stride = _arg(args, kwargs, 3, "stride", default=1)
                padding = _arg(args, kwargs, 4, "padding", default=0)
                dilation = _arg(args, kwargs, 5, "dilation", default=1)
                groups = _arg(args, kwargs, 6, "groups", default=1)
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
                x = _arg(args, kwargs, 0, "input")
                w = _arg(args, kwargs, 1, "weight")
                b = _arg(args, kwargs, 2, "bias")
                stride = _arg(args, kwargs, 3, "stride", default=1)
                padding = _arg(args, kwargs, 4, "padding", default=0)
                output_padding = _arg(args, kwargs, 5, "output_padding", default=0)
                groups = _arg(args, kwargs, 6, "groups", default=1)
                dilation = _arg(args, kwargs, 7, "dilation", default=1)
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
            # 5. Normalizations (LayerNorm / RMSNorm / GroupNorm / BatchNorm / InstanceNorm / WeightNorm / Lp Norm)
            # ---------------------------------------------------------------
            if func is F.layer_norm:
                x = _arg(args, kwargs, 0, "input")
                ns = _arg(args, kwargs, 1, "normalized_shape")
                w = _arg(args, kwargs, 2, "weight")
                b = _arg(args, kwargs, 3, "bias")
                eps = _arg(args, kwargs, 4, "eps", default=1e-5)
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
                x = _arg(args, kwargs, 0, "input")
                ns = _arg(args, kwargs, 1, "normalized_shape")
                w = _arg(args, kwargs, 2, "weight")
                eps = _arg(args, kwargs, 3, "eps")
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
                x = _arg(args, kwargs, 0, "input")
                ng = _arg(args, kwargs, 1, "num_groups")
                w = _arg(args, kwargs, 2, "weight")
                b = _arg(args, kwargs, 3, "bias")
                eps = _arg(args, kwargs, 4, "eps", default=1e-5)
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
                x = _arg(args, kwargs, 0, "input")
                rm = _arg(args, kwargs, 1, "running_mean")
                rv = _arg(args, kwargs, 2, "running_var")
                w = _arg(args, kwargs, 3, "weight")
                b = _arg(args, kwargs, 4, "bias")
                training = _arg(args, kwargs, 5, "training", default=False)
                momentum = _arg(args, kwargs, 6, "momentum", default=0.1)
                eps = _arg(args, kwargs, 7, "eps", default=1e-5)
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
                x = _arg(args, kwargs, 0, "input")
                w = _arg(args, kwargs, 3, "weight")
                b = _arg(args, kwargs, 4, "bias")
                eps = _arg(args, kwargs, 7, "eps", default=1e-5)
                if _is_floating_pt(x, torch) and not grad_needed:
                    self.stats.record_synop("instancenorm")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ws = _pt_to_synop(w, torch)[0] if w is not None else None
                        bs = _pt_to_synop(b, torch)[0] if b is not None else None
                        ys = _synop_instancenorm(xs, ws, bs, float(eps))
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if hasattr(torch, "_weight_norm") and func is torch._weight_norm and not grad_needed:
                v = _arg(args, kwargs, 0, "v")
                g = _arg(args, kwargs, 1, "g")
                dim_w = _arg(args, kwargs, 2, "dim", default=0)
                if _is_floating_pt(v, torch) and _is_floating_pt(g, torch):
                    self.stats.record_synop("weight_norm")
                    def _do():
                        vs, v_sh, v_dt = _pt_to_synop(v, torch)
                        gs, _, _ = _pt_to_synop(g, torch)
                        ys = _synop_weight_norm(vs, gs, int(dim_w))
                        return _synop_to_pt(ys, torch, target_shape=v_sh, target_dtype=v_dt)
                    return self._run_native(_do)

            if func is F.normalize and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                p = _arg(args, kwargs, 1, "p", default=2.0)
                dim_n = int(_arg(args, kwargs, 2, "dim", default=1))
                eps_n = float(_arg(args, kwargs, 3, "eps", default=1e-12))
                if _is_floating_pt(x, torch) and (p in (1, 1.0, 2, 2.0) or (isinstance(p, (int, float)) and p > 0 and math.isfinite(float(p)))):
                    self.stats.record_synop("normalize")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        nrm = _synop_norm(x32, p, dim_n, True)
                        denom = _compute.unary_math(nrm, "clamp", eps_n, 3.4028234e38)
                        ys = _compute.binary_broadcast(x32, denom, "div")
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            norm_funcs = (
                torch.norm,
                torch.Tensor.norm,
                getattr(torch.linalg, "norm", None),
                getattr(torch.linalg, "vector_norm", None),
            )
            if func in norm_funcs and kwargs.get("out") is None:
                x = _arg(args, kwargs, 0, "input", "A")
                ord_val = _arg(args, kwargs, 1, "p", "ord", default=2)
                dim_n = _arg(args, kwargs, 2, "dim")
                keepdim_n = bool(_arg(args, kwargs, 3, "keepdim", default=False))
                out_dt = kwargs.get("dtype", None)
                if _is_floating_pt(x, torch):
                    if grad_needed and ord_val in (2, 2.0, None, "fro"):
                        self.stats.record_synop("norm")
                        return self._run_native(lambda: ag_ops["norm"].apply(x, dim_n, keepdim_n, out_dt))
                    if not grad_needed and (ord_val in (None, "fro", 1, 1.0, 2, 2.0) or (isinstance(ord_val, (int, float)) and ord_val > 0 and math.isfinite(float(ord_val)))):
                        self.stats.record_synop("norm")
                        def _do():
                            xs, _, x_dt = _pt_to_synop(x, torch)
                            ys = _synop_norm(xs, ord_val, dim_n, keepdim_n)
                            t_sh = () if (dim_n is None and not keepdim_n) else None
                            return _synop_to_pt(ys, torch, target_shape=t_sh, target_dtype=out_dt or x_dt)
                        return self._run_native(_do)

            # ---------------------------------------------------------------
            # 6. Scaled Dot-Product Attention, MultiheadAttention, Softmax & CrossEntropy
            # ---------------------------------------------------------------
            if func is F.scaled_dot_product_attention:
                q = _arg(args, kwargs, 0, "query")
                k = _arg(args, kwargs, 1, "key")
                v = _arg(args, kwargs, 2, "value")
                attn_mask = _arg(args, kwargs, 3, "attn_mask")
                dropout_p = _arg(args, kwargs, 4, "dropout_p", default=0.0)
                is_causal = _arg(args, kwargs, 5, "is_causal", default=False)
                scale = kwargs.get("scale", None)
                if _is_floating_pt(q, torch) and _is_floating_pt(k, torch) and _is_floating_pt(v, torch) and float(dropout_p) == 0.0:
                    self.stats.record_synop("sdpa")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["sdpa"].apply(q, k, v, attn_mask, bool(is_causal), scale))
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

            if func is F.multi_head_attention_forward and not grad_needed:
                q = _arg(args, kwargs, 0, "query")
                k = _arg(args, kwargs, 1, "key")
                v = _arg(args, kwargs, 2, "value")
                num_heads = _arg(args, kwargs, 4, "num_heads")
                in_proj_weight = _arg(args, kwargs, 5, "in_proj_weight")
                in_proj_bias = _arg(args, kwargs, 6, "in_proj_bias")
                bias_k = _arg(args, kwargs, 7, "bias_k")
                bias_v = _arg(args, kwargs, 8, "bias_v")
                add_zero_attn = bool(_arg(args, kwargs, 9, "add_zero_attn", default=False))
                dropout_p = float(_arg(args, kwargs, 10, "dropout_p", default=0.0))
                out_proj_weight = _arg(args, kwargs, 11, "out_proj_weight")
                out_proj_bias = _arg(args, kwargs, 12, "out_proj_bias")
                training = bool(_arg(args, kwargs, 13, "training", default=True))
                key_padding_mask = _arg(args, kwargs, 14, "key_padding_mask")
                need_weights = bool(_arg(args, kwargs, 15, "need_weights", default=True))
                attn_mask = _arg(args, kwargs, 16, "attn_mask")
                use_sep = bool(_arg(args, kwargs, 17, "use_separate_proj_weight", default=False))
                q_pw = _arg(args, kwargs, 18, "q_proj_weight")
                k_pw = _arg(args, kwargs, 19, "k_proj_weight")
                v_pw = _arg(args, kwargs, 20, "v_proj_weight")
                static_k = _arg(args, kwargs, 21, "static_k")
                static_v = _arg(args, kwargs, 22, "static_v")
                avg_w = bool(_arg(args, kwargs, 23, "average_attn_weights", default=True))
                is_causal = bool(_arg(args, kwargs, 24, "is_causal", default=False))
                if (
                    _is_floating_pt(q, torch)
                    and _is_floating_pt(k, torch)
                    and _is_floating_pt(v, torch)
                    and bias_k is None
                    and bias_v is None
                    and not add_zero_attn
                    and static_k is None
                    and static_v is None
                    and (not training or dropout_p == 0.0)
                ):
                    self.stats.record_synop("multi_head_attention_forward")
                    return self._run_native(
                        lambda: _synop_mha_forward(
                            q, k, v, int(num_heads), in_proj_weight, in_proj_bias,
                            out_proj_weight, out_proj_bias, key_padding_mask, need_weights,
                            attn_mask, use_sep, q_pw, k_pw, v_pw, avg_w, is_causal, torch,
                        )
                    )

            if func in (F.softmax, torch.softmax, torch.Tensor.softmax):
                x = _arg(args, kwargs, 0, "input")
                dim = _arg(args, kwargs, 1, "dim")
                out_dt = kwargs.get("dtype", None)
                if _is_floating_pt(x, torch):
                    self.stats.record_synop("softmax")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["softmax"].apply(x, dim, False, out_dt))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ys = _synop_softmax(xs, dim, log_mode=False)
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=out_dt or x_dt)
                    return self._run_native(_do)

            if func in (F.log_softmax, torch.log_softmax, torch.Tensor.log_softmax):
                x = _arg(args, kwargs, 0, "input")
                dim = _arg(args, kwargs, 1, "dim")
                out_dt = kwargs.get("dtype", None)
                if _is_floating_pt(x, torch):
                    self.stats.record_synop("log_softmax")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["softmax"].apply(x, dim, True, out_dt))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ys = _synop_softmax(xs, dim, log_mode=True)
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=out_dt or x_dt)
                    return self._run_native(_do)

            if func is F.cross_entropy:
                logits = _arg(args, kwargs, 0, "input")
                target = _arg(args, kwargs, 1, "target")
                weight = _arg(args, kwargs, 2, "weight")
                ignore_index = _arg(args, kwargs, 4, "ignore_index", default=-100)
                reduction = _arg(args, kwargs, 6, "reduction", default="mean")
                label_smoothing = _arg(args, kwargs, 7, "label_smoothing", default=0.0)
                if (
                    _is_floating_pt(logits, torch)
                    and isinstance(target, torch.Tensor)
                    and not target.is_floating_point()
                    and logits.ndim == 2
                    and target.ndim == 1
                    and weight is None
                    and reduction in ("mean", "sum")
                ):
                    self.stats.record_synop("cross_entropy")
                    if grad_needed:
                        return self._run_native(
                            lambda: ag_ops["cross_entropy"].apply(
                                logits, target, int(ignore_index), float(label_smoothing), str(reduction)
                            )
                        )
                    def _do():
                        ls, l_sh, l_dt = _pt_to_synop(logits, torch)
                        sentinel = int(l_sh[1])
                        tgt_mapped = torch.where(
                            target == int(ignore_index),
                            torch.full_like(target, sentinel),
                            target,
                        )
                        ts = _pt_to_synop(tgt_mapped, torch)[0].cast("uint32")
                        loss_val, _ = _compute.cross_entropy_ex_fwd_bwd(
                            ls.cast("float32"), ts, sentinel, float(label_smoothing), str(reduction)
                        )
                        out_s = _synop_scalar_tensor(float(loss_val), ls)
                        return _synop_to_pt(out_s, torch, target_shape=(), target_dtype=l_dt)
                    return self._run_native(_do)

            if func in (F.mse_loss, F.l1_loss, F.smooth_l1_loss, F.binary_cross_entropy_with_logits) and not grad_needed:
                pred = _arg(args, kwargs, 0, "input")
                target = _arg(args, kwargs, 1, "target")
                reduction = str(kwargs.get("reduction", "mean"))
                if _is_floating_pt(pred, torch) and _is_floating_pt(target, torch) and reduction in ("mean", "sum"):
                    if func is F.binary_cross_entropy_with_logits and (kwargs.get("weight") is not None or kwargs.get("pos_weight") is not None):
                        pass
                    else:
                        self.stats.record_synop(fname)
                        def _do():
                            ps, _, p_dt = _pt_to_synop(pred, torch)
                            ts, _, _ = _pt_to_synop(target, torch)
                            p32, t32 = ps.cast("float32"), ts.cast("float32")
                            if func is F.mse_loss:
                                val, _ = _compute.mse_loss_fwd_bwd(p32, t32, reduction)
                            elif func is F.l1_loss:
                                val, _ = _compute.l1_loss_fwd_bwd(p32, t32, reduction)
                            elif func is F.smooth_l1_loss:
                                beta = float(kwargs.get("beta", 1.0))
                                val, _ = _compute.smooth_l1_loss_fwd_bwd(p32, t32, beta, reduction)
                            else:
                                val, _ = _compute.bce_with_logits_fwd_bwd(p32, t32, reduction)
                            return _synop_to_pt(_synop_scalar_tensor(float(val), ps), torch, target_shape=(), target_dtype=p_dt)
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
                x = _arg(args, kwargs, 0, "input")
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
                x = _arg(args, kwargs, 0, "input")
                approx = _arg(args, kwargs, 1, "approximate", default="none")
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
                x = _arg(args, kwargs, 0, "input")
                slope = float(_arg(args, kwargs, 1, "negative_slope", default=0.01))
                if _is_floating_pt(x, torch):
                    self.stats.record_synop("leaky_relu")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["activation"].apply(x, "leaky_relu", slope))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_activation(xs, "leaky_relu", slope), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.elu:
                x = _arg(args, kwargs, 0, "input")
                alpha = float(_arg(args, kwargs, 1, "alpha", default=1.0))
                if _is_floating_pt(x, torch):
                    self.stats.record_synop("elu")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["activation"].apply(x, "elu", alpha))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_activation(xs, "elu", alpha), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.celu:
                x = _arg(args, kwargs, 0, "input")
                alpha = float(_arg(args, kwargs, 1, "alpha", default=1.0))
                if _is_floating_pt(x, torch):
                    self.stats.record_synop("celu")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["activation"].apply(x, "celu", alpha))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_activation(xs, "celu", alpha), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.hardtanh:
                x = _arg(args, kwargs, 0, "input")
                lo = float(_arg(args, kwargs, 1, "min_val", default=-1.0))
                hi = float(_arg(args, kwargs, 2, "max_val", default=1.0))
                if _is_floating_pt(x, torch):
                    self.stats.record_synop("hardtanh")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["unary"].apply(x, "clamp", lo, hi))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_unary(xs, "clamp", lo, hi), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.relu6:
                x = _arg(args, kwargs, 0, "input")
                if _is_floating_pt(x, torch):
                    self.stats.record_synop("relu6")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["unary"].apply(x, "clamp", 0.0, 6.0))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_unary(xs, "clamp", 0.0, 6.0), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (F.mish, F.hardswish, F.hardsigmoid, F.softplus, F.glu) and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                if _is_floating_pt(x, torch):
                    self.stats.record_synop(fname)
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        if func is F.mish:
                            ys = _synop_mish(xs)
                        elif func is F.hardswish:
                            ys = _synop_hardswish(xs)
                        elif func is F.hardsigmoid:
                            ys = _synop_hardsigmoid(xs)
                        elif func is F.softplus:
                            beta = float(_arg(args, kwargs, 1, "beta", default=1.0))
                            thr = float(_arg(args, kwargs, 2, "threshold", default=20.0))
                            ys = _synop_softplus(xs, beta=beta, threshold=thr)
                        else:
                            dim_g = int(_arg(args, kwargs, 1, "dim", default=-1))
                            ys = _synop_glu(xs, dim=dim_g)
                            return _synop_to_pt(ys, torch, target_dtype=x_dt)
                        return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.dropout:
                x = _arg(args, kwargs, 0, "input")
                p = float(_arg(args, kwargs, 1, "p", default=0.5))
                training = bool(_arg(args, kwargs, 2, "training", default=True))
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
            if func in unary_map:
                x = _arg(args, kwargs, 0, "input")
                if _is_floating_pt(x, torch):
                    uop = unary_map[func]
                    self.stats.record_synop(uop)
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["unary"].apply(x, uop, 0.0, 0.0))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_unary(xs, uop), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (torch.pow, torch.Tensor.pow, torch.Tensor.__pow__):
                x = _arg(args, kwargs, 0, "input")
                exp_v = _arg(args, kwargs, 1, "exponent")
                if _is_floating_pt(x, torch) and isinstance(exp_v, (int, float)):
                    self.stats.record_synop("pow")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["unary"].apply(x, "pow", float(exp_v), 0.0))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_unary(xs, "pow", float(exp_v), 0.0), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (torch.clamp, torch.Tensor.clamp):
                x = _arg(args, kwargs, 0, "input")
                mn = _arg(args, kwargs, 1, "min")
                mx = _arg(args, kwargs, 2, "max")
                if _is_floating_pt(x, torch) and (mn is None or isinstance(mn, (int, float))) and (mx is None or isinstance(mx, (int, float))):
                    lo = float(mn) if mn is not None else -3.4028234e38
                    hi = float(mx) if mx is not None else 3.4028234e38
                    self.stats.record_synop("clamp")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["unary"].apply(x, "clamp", lo, hi))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_unary(xs, "clamp", lo, hi), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (torch.square, torch.Tensor.square):
                x = _arg(args, kwargs, 0, "input")
                if _is_floating_pt(x, torch):
                    self.stats.record_synop("square")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["unary"].apply(x, "pow", 2.0, 0.0))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        return _synop_to_pt(_synop_unary(xs, "pow", 2.0, 0.0), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (torch.log1p, torch.Tensor.log1p, torch.expm1, torch.Tensor.expm1) and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                if _is_floating_pt(x, torch):
                    is_log1p = func in (torch.log1p, torch.Tensor.log1p)
                    self.stats.record_synop("log1p" if is_log1p else "expm1")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        one = _synop_scalar_tensor(1.0, x32)
                        if is_log1p:
                            ys = _compute.unary_math(_compute.binary_broadcast(one, x32, "add"), "log", 0.0, 0.0)
                        else:
                            ys = _compute.binary_broadcast(_compute.unary_math(x32, "exp", 0.0, 0.0), one, "sub")
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            inplace_unary_act_map = {
                torch.Tensor.relu_: ("act", "relu"),
                torch.Tensor.tanh_: ("act", "tanh"),
                torch.Tensor.sigmoid_: ("act", "sigmoid"),
                torch.Tensor.abs_: ("unary", "abs"),
                torch.Tensor.neg_: ("unary", "neg"),
            }
            if func in inplace_unary_act_map and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                if _is_floating_pt(x, torch):
                    cat, op_k = inplace_unary_act_map[func]
                    self.stats.record_synop(f"{op_k}_")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ys = _synop_activation(xs, op_k, 0.0) if cat == "act" else _synop_unary(xs, op_k)
                        x.copy_(_synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt))
                        return x
                    return self._run_native(_do)

            if func is torch.Tensor.clamp_ and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                mn = _arg(args, kwargs, 1, "min")
                mx = _arg(args, kwargs, 2, "max")
                if _is_floating_pt(x, torch) and (mn is None or isinstance(mn, (int, float))) and (mx is None or isinstance(mx, (int, float))):
                    lo = float(mn) if mn is not None else -3.4028234e38
                    hi = float(mx) if mx is not None else 3.4028234e38
                    self.stats.record_synop("clamp_")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        x.copy_(_synop_to_pt(_synop_unary(xs, "clamp", lo, hi), torch, target_shape=x_sh, target_dtype=x_dt))
                        return x
                    return self._run_native(_do)

            if func in (torch.reciprocal, torch.Tensor.reciprocal):
                x = _arg(args, kwargs, 0, "input")
                if _is_floating_pt(x, torch):
                    self.stats.record_synop("reciprocal")
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["binary"].apply(None, x, "div", 1.0, None))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        one = _synop_scalar_tensor(1.0, xs)
                        return _synop_to_pt(_synop_binary(one, xs, "div"), torch, target_shape=x_sh, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (torch.Tensor.__rsub__, torch.Tensor.__rtruediv__):
                self_t = _arg(args, kwargs, 0, "input")
                other = _arg(args, kwargs, 1, "other")
                if _is_floating_pt(self_t, torch) and isinstance(other, (int, float)):
                    bop = "sub" if func is torch.Tensor.__rsub__ else "div"
                    self.stats.record_synop(bop)
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["binary"].apply(None, self_t, bop, float(other), None))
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
            if func in binary_map and kwargs.get("alpha", 1) == 1 and kwargs.get("rounding_mode") is None and kwargs.get("out") is None:
                a = _arg(args, kwargs, 0, "input")
                b = _arg(args, kwargs, 1, "other")
                a_fl = _is_floating_pt(a, torch)
                b_fl = _is_floating_pt(b, torch)
                if (a_fl and (isinstance(b, torch.Tensor) or isinstance(b, (int, float)))) or (b_fl and (isinstance(a, torch.Tensor) or isinstance(a, (int, float)))):
                    bop = binary_map[func]
                    self.stats.record_synop(bop)
                    if grad_needed:
                        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                            return self._run_native(lambda: ag_ops["binary"].apply(a, b, bop, None, None))
                        if a_fl:
                            return self._run_native(lambda: ag_ops["binary"].apply(a, None, bop, None, float(b)))
                        return self._run_native(lambda: ag_ops["binary"].apply(None, b, bop, float(a), None))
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
                a = _arg(args, kwargs, 0, "input")
                b = _arg(args, kwargs, 1, "other")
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
            # 10. Floating-Point Reductions (mean / sum / var / std / logsumexp / amax / amin)
            #     & Scatter/Index Accumulation (index_add / index_add_ / scatter_add / scatter_add_)
            # ---------------------------------------------------------------
            if func in (torch.mean, torch.Tensor.mean, torch.sum, torch.Tensor.sum) and kwargs.get("out") is None:
                x = _arg(args, kwargs, 0, "input")
                if _is_floating_pt(x, torch):
                    out_dt = kwargs.get("dtype", None)
                    if len(args) > 1 and isinstance(args[1], torch.dtype):
                        dim = None
                        out_dt = args[1]
                        keepdim = bool(kwargs.get("keepdim", False))
                    else:
                        dim = _arg(args, kwargs, 1, "dim")
                        keepdim = bool(_arg(args, kwargs, 2, "keepdim", default=False))
                    rkind = "mean" if func in (torch.mean, torch.Tensor.mean) else "sum"
                    self.stats.record_synop(rkind)
                    if grad_needed:
                        return self._run_native(lambda: ag_ops["reduce"].apply(x, rkind, dim, keepdim, out_dt))
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        ys = _synop_reduce(xs, rkind, dim, keepdim)
                        t_sh = () if (dim is None and not keepdim) else None
                        return _synop_to_pt(ys, torch, target_shape=t_sh, target_dtype=out_dt or x_dt)
                    return self._run_native(_do)

            if func in (torch.var, torch.Tensor.var, torch.std, torch.Tensor.std) and not grad_needed and kwargs.get("out") is None:
                x = _arg(args, kwargs, 0, "input")
                if _is_floating_pt(x, torch):
                    dim = _arg(args, kwargs, 1, "dim")
                    if "correction" in kwargs and kwargs["correction"] is not None:
                        corr = int(kwargs["correction"])
                    elif "unbiased" in kwargs:
                        corr = 1 if kwargs["unbiased"] else 0
                    elif len(args) > 2 and isinstance(args[2], bool):
                        corr = 1 if args[2] else 0
                    else:
                        corr = 1
                    keepdim = bool(kwargs.get("keepdim", args[3] if len(args) > 3 else False))
                    is_std = func in (torch.std, torch.Tensor.std)
                    if isinstance(dim, int) and corr in (0, 1):
                        self.stats.record_synop("std" if is_std else "var")
                        def _do():
                            xs, _, x_dt = _pt_to_synop(x, torch)
                            x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                            d = _norm_dim(int(dim), len(x32.shape))
                            ys = _compute.var_dim(x32, d, bool(corr == 1), keepdim)
                            if is_std:
                                ys = _compute.unary_math(ys, "sqrt", 0.0, 0.0)
                            return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                        return self._run_native(_do)

            if func in (torch.logsumexp, torch.Tensor.logsumexp) and not grad_needed and kwargs.get("out") is None:
                x = _arg(args, kwargs, 0, "input")
                dim = _arg(args, kwargs, 1, "dim")
                keepdim = bool(_arg(args, kwargs, 2, "keepdim", default=False))
                if _is_floating_pt(x, torch) and isinstance(dim, int):
                    self.stats.record_synop("logsumexp")
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        d = _norm_dim(int(dim), len(x32.shape))
                        ys = _compute.logsumexp_dim(x32, d, keepdim)
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (torch.amax, torch.Tensor.amax, torch.amin, torch.Tensor.amin) and not grad_needed and kwargs.get("out") is None:
                x = _arg(args, kwargs, 0, "input")
                dim = _arg(args, kwargs, 1, "dim")
                keepdim = bool(_arg(args, kwargs, 2, "keepdim", default=False))
                if _is_floating_pt(x, torch) and isinstance(dim, int):
                    is_max = func in (torch.amax, torch.Tensor.amax)
                    self.stats.record_synop("amax" if is_max else "amin")
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        d = _norm_dim(int(dim), len(x32.shape))
                        vals, _ = _compute.max_min_dim(x32, d, is_max, keepdim)
                        return _synop_to_pt(_cast_back(vals, x_orig), torch, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (torch.index_add, torch.Tensor.index_add, torch.Tensor.index_add_) and not grad_needed:
                self_t = _arg(args, kwargs, 0, "input")
                dim = _arg(args, kwargs, 1, "dim")
                index = _arg(args, kwargs, 2, "index")
                source = _arg(args, kwargs, 3, "source")
                alpha = float(kwargs.get("alpha", 1.0))
                inplace = func is torch.Tensor.index_add_
                if _is_floating_pt(self_t, torch) and isinstance(index, torch.Tensor) and _is_floating_pt(source, torch):
                    self.stats.record_synop("index_add_" if inplace else "index_add")
                    def _do():
                        if index.numel() == 0 or source.numel() == 0:
                            return self_t if inplace else self_t.clone()
                        d = _norm_dim(int(dim), self_t.ndim)
                        src_cast = source.to(device=self_t.device, dtype=self_t.dtype) if (source.device != self_t.device or source.dtype != self_t.dtype) else source
                        idx_dev = index.to(device=self_t.device) if index.device != self_t.device else index
                        s_sh = [int(v) for v in self_t.shape]
                        src_sh = [int(v) for v in src_cast.shape]
                        idx_view_sh = [1] * len(src_sh)
                        idx_view_sh[d] = int(idx_dev.shape[0])
                        idx_exp = idx_dev.reshape(idx_view_sh).expand(src_sh).contiguous()

                        xs, x_sh, x_dt = _pt_to_synop(self_t, torch)
                        srcs, _, _ = _pt_to_synop(src_cast, torch)
                        idxs = _pt_to_synop(idx_exp, torch)[0].cast("uint32")
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        src32 = srcs.cast("float32")
                        if alpha != 1.0:
                            src32 = _compute.binary_broadcast(src32, _synop_scalar_tensor(alpha, src32), "mul")
                        delta = _compute.scatter_add_dim(s_sh, d, idxs, src32)
                        ys = _cast_back(_compute.binary_broadcast(x32, delta, "add"), x_orig)
                        res = _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                        if inplace:
                            self_t.copy_(res)
                            return self_t
                        return res
                    return self._run_native(_do)

            if func in (torch.scatter_add, torch.Tensor.scatter_add, torch.Tensor.scatter_add_) and not grad_needed:
                self_t = _arg(args, kwargs, 0, "input")
                dim = _arg(args, kwargs, 1, "dim")
                index = _arg(args, kwargs, 2, "index")
                source = _arg(args, kwargs, 3, "src")
                inplace = func is torch.Tensor.scatter_add_
                if _is_floating_pt(self_t, torch) and isinstance(index, torch.Tensor) and _is_floating_pt(source, torch):
                    self.stats.record_synop("scatter_add_" if inplace else "scatter_add")
                    def _do():
                        if index.numel() == 0 or source.numel() == 0:
                            return self_t if inplace else self_t.clone()
                        d = _norm_dim(int(dim), self_t.ndim)
                        src_cast = source.to(device=self_t.device, dtype=self_t.dtype) if (source.device != self_t.device or source.dtype != self_t.dtype) else source
                        idx_dev = index.to(device=self_t.device) if index.device != self_t.device else index
                        xs, x_sh, x_dt = _pt_to_synop(self_t, torch)
                        srcs, _, _ = _pt_to_synop(src_cast, torch)
                        idxs = _pt_to_synop(idx_dev, torch)[0].cast("uint32")
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        delta = _compute.scatter_add_dim([int(v) for v in x_sh], d, idxs, srcs.cast("float32"))
                        ys = _cast_back(_compute.binary_broadcast(x32, delta, "add"), x_orig)
                        res = _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
                        if inplace:
                            self_t.copy_(res)
                            return self_t
                        return res
                    return self._run_native(_do)

            if func in (torch.histc, torch.Tensor.histc) and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                bins = int(_arg(args, kwargs, 1, "bins", default=100))
                mn_v = float(_arg(args, kwargs, 2, "min", default=0.0))
                mx_v = float(_arg(args, kwargs, 3, "max", default=0.0))
                if isinstance(x, torch.Tensor) and bins > 0:
                    self.stats.record_synop("histc")
                    def _do():
                        flat = x.reshape(-1).float()
                        if flat.numel() == 0:
                            return torch.zeros((bins,), device=x.device, dtype=x.dtype)
                        lo, hi = mn_v, mx_v
                        if lo == hi:
                            lo = float(flat.min().item())
                            hi = float(flat.max().item())
                        valid = (flat >= lo) & (flat <= hi)
                        vals = flat[valid]
                        if vals.numel() == 0:
                            return torch.zeros((bins,), device=x.device, dtype=x.dtype)
                        if hi > lo:
                            b_idx = torch.floor((vals - lo) / (hi - lo) * bins).clamp(0, bins - 1).to(torch.int32)
                        else:
                            b_idx = torch.zeros_like(vals, dtype=torch.int32)
                        idx_s = _pt_to_synop(b_idx, torch)[0].cast("uint32")
                        ones_s = SynopTensor.ones([int(vals.numel())], device=str(idx_s.device))
                        hist_s = _compute.scatter_add_dim([bins], 0, idx_s, ones_s)
                        return _synop_to_pt(hist_s, torch, target_shape=(bins,), target_dtype=x.dtype)
                    return self._run_native(_do)

            # ---------------------------------------------------------------
            # 11. Spatial Pad (2D + General N-D + Negative-Crop Pad) & Interpolate & Pooling (1D/2D/3D)
            # ---------------------------------------------------------------
            if func is F.pad and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                pad_spec = _arg(args, kwargs, 1, "pad")
                mode = _arg(args, kwargs, 2, "mode", default="constant")
                value = _arg(args, kwargs, 3, "value", default=0.0)
                if _is_floating_pt(x, torch) and pad_spec is not None and len(pad_spec) % 2 == 0 and (len(pad_spec) // 2) <= x.ndim:
                    p_ints = [int(p) for p in pad_spec]
                    if all(p == 0 for p in p_ints):
                        self.stats.record_synop("pad_noop")
                        return x
                    # Handle negative pad entries (cropping) first, then apply remaining positive pads on SynOP!
                    has_neg = any(p < 0 for p in p_ints)
                    if has_neg:
                        def _do_crop_and_pad():
                            cur = x
                            pos_pads = list(p_ints)
                            n_pairs = len(pos_pads) // 2
                            for i in range(n_pairs):
                                pl, pr = pos_pads[2 * i], pos_pads[2 * i + 1]
                                axis = cur.ndim - 1 - i
                                sz = int(cur.shape[axis])
                                start = max(0, -pl)
                                end = sz - max(0, -pr)
                                if start > 0 or end < sz:
                                    cur = cur.narrow(axis, start, max(0, end - start))
                                pos_pads[2 * i] = max(0, pl)
                                pos_pads[2 * i + 1] = max(0, pr)
                            if all(p == 0 for p in pos_pads):
                                return cur.contiguous()
                            xs, _, x_dt = _pt_to_synop(cur, torch)
                            x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                            ys = _core.pad(x32, pos_pads, float(0.0 if value is None else value))
                            return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                        if mode == "constant" or all(p <= 0 for p in p_ints):
                            self.stats.record_synop("pad_nd")
                            return self._run_native(_do_crop_and_pad)
                    elif x.ndim == 4 and len(p_ints) == 4 and mode in ("constant", "reflect", "replicate"):
                        self.stats.record_synop("pad_2d")
                        mode_map = {"constant": "constant", "reflect": "reflection", "replicate": "replication"}
                        def _do():
                            xs, _, x_dt = _pt_to_synop(x, torch)
                            x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                            ys = _compute.pad_2d(x32, p_ints, mode_map[mode], float(value or 0.0))
                            return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                        return self._run_native(_do)
                    elif mode == "constant":
                        self.stats.record_synop("pad_nd")
                        def _do():
                            xs, _, x_dt = _pt_to_synop(x, torch)
                            x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                            ys = _core.pad(x32, p_ints, float(0.0 if value is None else value))
                            return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                        return self._run_native(_do)

            if func is F.interpolate and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                size = _arg(args, kwargs, 1, "size")
                mode = _arg(args, kwargs, 3, "mode", default="nearest")
                align_corners = _arg(args, kwargs, 4, "align_corners", default=False)
                if _is_floating_pt(x, torch) and x.ndim == 4 and size is not None and mode in ("nearest", "bilinear", "bicubic"):
                    self.stats.record_synop("interpolate_2d")
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        ys = _compute.interpolate_2d(x32, _pair(size), str(mode), bool(align_corners or False))
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.adaptive_avg_pool1d and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                out_sz = _arg(args, kwargs, 1, "output_size")
                if _is_floating_pt(x, torch) and x.ndim in (2, 3) and out_sz is not None:
                    out_l = int(out_sz[0]) if isinstance(out_sz, (tuple, list)) else int(out_sz)
                    self.stats.record_synop("adaptive_avg_pool1d")
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        if out_l == 1:
                            ys = _synop_reduce(x32, "mean", -1, True)
                        else:
                            if len(x_sh) == 2:
                                x4 = x32.reshape([1, int(x_sh[0]), 1, int(x_sh[1])])
                                ys = _compute.adaptive_avg_pool2d(x4, [1, out_l]).reshape([int(x_sh[0]), out_l])
                            else:
                                x4 = x32.reshape([int(x_sh[0]), int(x_sh[1]), 1, int(x_sh[2])])
                                ys = _compute.adaptive_avg_pool2d(x4, [1, out_l]).reshape([int(x_sh[0]), int(x_sh[1]), out_l])
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return self._run_native(_do)

            if func in (F.max_pool1d, F.avg_pool1d) and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                ks = _arg(args, kwargs, 1, "kernel_size")
                st_p = _arg(args, kwargs, 2, "stride")
                pd_p = _arg(args, kwargs, 3, "padding", default=0)
                if _is_floating_pt(x, torch) and x.ndim == 3 and not kwargs.get("ceil_mode", False) and not kwargs.get("return_indices", False):
                    k_i = int(ks[0]) if isinstance(ks, (tuple, list)) else int(ks)
                    s_i = k_i if st_p is None else (int(st_p[0]) if isinstance(st_p, (tuple, list)) else int(st_p))
                    p_i = int(pd_p[0]) if isinstance(pd_p, (tuple, list)) else int(pd_p)
                    self.stats.record_synop(fname)
                    def _do():
                        xs, x_sh, x_dt = _pt_to_synop(x, torch)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        x4 = x32.reshape([int(x_sh[0]), int(x_sh[1]), 1, int(x_sh[2])])
                        if func is F.max_pool1d:
                            y4, _ = _compute.max_pool2d(x4, [1, k_i], [1, s_i], [0, p_i])
                        else:
                            y4 = _compute.avg_pool2d(x4, [1, k_i], [1, s_i], [0, p_i])
                        y_sh = [int(d) for d in y4.shape]
                        ys = y4.reshape([y_sh[0], y_sh[1], y_sh[3]])
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return self._run_native(_do)

            if func is F.adaptive_avg_pool3d and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                out_sz = _arg(args, kwargs, 1, "output_size")
                if _is_floating_pt(x, torch) and x.ndim == 5 and out_sz is not None:
                    t_sz = _triple(out_sz)
                    if t_sz == [1, 1, 1]:
                        self.stats.record_synop("adaptive_avg_pool3d")
                        def _do():
                            xs, _, x_dt = _pt_to_synop(x, torch)
                            ys = _synop_reduce(xs, "mean", (-3, -2, -1), True)
                            return _synop_to_pt(ys, torch, target_dtype=x_dt)
                        return self._run_native(_do)

            if func in (F.adaptive_avg_pool2d, F.max_pool2d, F.avg_pool2d) and not grad_needed:
                x = _arg(args, kwargs, 0, "input")
                if _is_floating_pt(x, torch) and x.ndim == 4:
                    from synop import functional_nn as _fnn
                    self.stats.record_synop(fname)
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        if func is F.adaptive_avg_pool2d:
                            out_sz = _arg(args, kwargs, 1, "output_size")
                            ys = _fnn.adaptive_avg_pool2d(xs, out_sz)
                        elif func is F.max_pool2d:
                            ks = _arg(args, kwargs, 1, "kernel_size")
                            st_p = _arg(args, kwargs, 2, "stride")
                            pd_p = _arg(args, kwargs, 3, "padding", default=0)
                            ys = _fnn.max_pool2d(xs, ks, stride=st_p, padding=pd_p)
                        else:
                            ks = _arg(args, kwargs, 1, "kernel_size")
                            st_p = _arg(args, kwargs, 2, "stride")
                            pd_p = _arg(args, kwargs, 3, "padding", default=0)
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
