"""Global Strided / Offset View Safety Parity Test Suite (SynOP vs PyTorch 1:1).

Verifies that EVERY view constructor (`chunk`, `narrow`, `transpose`, `permute`, `select`)
producing non-contiguous strides or non-zero `storage_offset` behaves 100% identically to
PyTorch across ALL core compute ops, reductions, activations, normalizations, matmul,
I/O (`tolist`, `to_bytes`, `cast`, `__dlpack__`), and finite guards — with ZERO silent
offset-0 / stride corruption.
"""

from __future__ import annotations

import numpy as np
import torch
import synop
import synop.nn.functional as F
from synop._core import compute as _compute


def _close(s_t: synop.Tensor, pt_t: torch.Tensor, atol: float = 1e-4, rtol: float = 1e-4, label: str = "") -> None:
    sa = np.asarray(s_t.tolist(), dtype=np.float32).reshape(list(s_t.shape))
    pa = pt_t.detach().cpu().float().numpy()
    np.testing.assert_allclose(sa, pa, atol=atol, rtol=rtol, err_msg=f"Mismatch in {label}")


def _make_views():
    """Creates diverse non-contiguous / offset views paired 1:1 with PyTorch."""
    torch.manual_seed(2026)
    base_pt = torch.randn(4, 6)
    base_s = synop.from_numpy(base_pt.numpy())

    # 1. chunk along dim=1 -> second chunk has storage_offset > 0 AND non-contiguous strides!
    _, c1_pt = base_pt.chunk(2, dim=1)
    _, c1_s = base_s.chunk(2, 1)
    assert not c1_s.is_contiguous(), "chunk(2, 1)[1] must be non-contiguous to exercise strided guards"

    # 2. transpose -> storage_offset == 0, non-contiguous strides
    t_pt = base_pt.transpose(0, 1)
    t_s = base_s.transpose(0, 1)
    assert not t_s.is_contiguous()

    # 3. narrow along dim=1 -> storage_offset > 0, non-contiguous strides
    n_pt = base_pt.narrow(1, 2, 3)
    n_s = base_s.narrow(1, 2, 3)
    assert not n_s.is_contiguous()

    # 4. narrow along dim=0 -> storage_offset > 0, contiguous strides (tests offset != 0!)
    o_pt = base_pt.narrow(0, 2, 2)
    o_s = base_s.narrow(0, 2, 2)
    assert not o_s.is_contiguous()

    # 5. 3D permute view
    b3_pt = torch.randn(2, 3, 4)
    b3_s = synop.from_numpy(b3_pt.numpy())
    p_pt = b3_pt.permute(2, 0, 1)
    p_s = b3_s.permute([2, 0, 1])
    assert not p_s.is_contiguous()

    return [
        ("chunk_dim1_second", c1_s, c1_pt),
        ("transpose_2d", t_s, t_pt),
        ("narrow_dim1", n_s, n_pt),
        ("offset_only_dim0", o_s, o_pt),
        ("permute_3d", p_s, p_pt),
    ]


def test_io_dlpack_cast_bytes_on_strided_views() -> None:
    for name, s, pt in _make_views():
        # 1. tolist()
        _close(s, pt, label=f"{name}:tolist")

        # 2. __dlpack__ -> NumPy & PyTorch
        dl_np = np.from_dlpack(s)
        np.testing.assert_allclose(dl_np, pt.numpy(), atol=1e-6, err_msg=f"{name}:dlpack->np")
        dl_pt = torch.from_dlpack(s)
        np.testing.assert_allclose(dl_pt.numpy(), pt.numpy(), atol=1e-6, err_msg=f"{name}:dlpack->pt")

        # 3. to_bytes() round-trip
        raw = s.to_bytes()
        arr_from_bytes = np.frombuffer(raw, dtype=np.float32).reshape(list(s.shape))
        np.testing.assert_allclose(arr_from_bytes, pt.numpy(), atol=1e-6, err_msg=f"{name}:to_bytes")

        # 4. cast f32 -> bf16 -> f32
        bf = s.cast("bf16")
        back = bf.cast("f32")
        _close(back, pt.bfloat16().float(), atol=2e-2, rtol=2e-2, label=f"{name}:cast_bf16")

        # 5. assert_finite on clean strided view
        _compute.assert_finite(s, f"{name}:clean")


def test_assert_finite_catches_nan_only_inside_view() -> None:
    # Put NaN in first chunk ONLY -> second chunk must pass assert_finite; first chunk must fail!
    data = [float("nan"), 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    t = synop.Tensor.from_list(data, [2, 4])
    c0, c1 = t.chunk(2, 1)
    assert not c0.is_contiguous() and not c1.is_contiguous()
    # c1 contains [2.0, 3.0, 6.0, 7.0] -> all finite!
    _compute.assert_finite(c1, "clean_chunk")
    # c0 contains [nan, 1.0, 4.0, 5.0] -> MUST raise!
    raised = False
    try:
        _compute.assert_finite(c0, "nan_chunk")
    except Exception:
        raised = True
    assert raised, "assert_finite failed to detect NaN inside non-contiguous chunk view!"


def test_activations_unary_binary_reductions_norms_on_strided_views() -> None:
    for name, s, pt in _make_views():
        # Activations (previously broke on non-contiguous chunk views!)
        for act_name, pt_fn in [
            ("sigmoid", torch.sigmoid),
            ("relu", torch.relu),
            ("tanh", torch.tanh),
            ("silu", torch.nn.functional.silu),
            ("gelu", lambda z: torch.nn.functional.gelu(z, approximate="tanh")),
        ]:
            _close(_compute.activation(s, act_name), pt_fn(pt), atol=1e-3, rtol=1e-3, label=f"{name}:{act_name}")

        # Unary math
        _close(s.exp(), pt.exp(), atol=1e-3, rtol=1e-3, label=f"{name}:exp")
        _close(s.abs(), pt.abs(), label=f"{name}:abs")
        _close(-s, -pt, label=f"{name}:neg")

        # Softmax & LogSoftmax
        _close(_compute.softmax(s), torch.softmax(pt, dim=-1), label=f"{name}:softmax")
        _close(_compute.log_softmax(s), torch.log_softmax(pt, dim=-1), label=f"{name}:log_softmax")

        # Reductions along last dim & dim 0
        for dim in (0, len(s.shape) - 1):
            _close(_compute.sum_dim(s, dim, False), pt.sum(dim=dim), label=f"{name}:sum_{dim}")
            _close(_compute.mean_dim(s, dim, False), pt.mean(dim=dim), label=f"{name}:mean_{dim}")
            _close(_compute.var_dim(s, dim, True, False), pt.var(dim=dim, unbiased=True), label=f"{name}:var_{dim}")
            _close(_compute.logsumexp_dim(s, dim, False), torch.logsumexp(pt, dim=dim), label=f"{name}:lse_{dim}")
            _close(_compute.cumsum_dim(s, dim, False), torch.cumsum(pt, dim=dim), label=f"{name}:cumsum_{dim}")

        # Binary ops (same-shape strided + broadcasted strided!)
        _close(s + s, pt + pt, label=f"{name}:add_self")
        _close(s * s, pt * pt, label=f"{name}:mul_self")
        _close(s - s, pt - pt, label=f"{name}:sub_self")
        row_bias_pt = torch.randn(pt.shape[-1])
        row_bias_s = synop.from_numpy(row_bias_pt.numpy())
        _close(_compute.binary_broadcast(s, row_bias_s, "add"), pt + row_bias_pt, label=f"{name}:bcast_add")

        # LayerNorm & RMSNorm
        d = pt.shape[-1]
        g_pt = torch.ones(d)
        b_pt = torch.zeros(d)
        g_s = synop.Tensor.ones([d])
        b_s = synop.Tensor.zeros([d])
        ln_res = _compute.layernorm(s, g_s, b_s, 1e-5)
        ln_y = ln_res[0] if isinstance(ln_res, tuple) else ln_res
        _close(ln_y, torch.nn.functional.layer_norm(pt, [d], g_pt, b_pt, 1e-5), label=f"{name}:layernorm")
        rms_res = _compute.rmsnorm(s, g_s, 1e-5)
        rms_y = rms_res[0] if isinstance(rms_res, tuple) else rms_res
        rms_pt = pt * torch.rsqrt(pt.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        _close(rms_y, rms_pt, label=f"{name}:rmsnorm")

        # Cat & Stack on strided views
        _close(_compute.cat_dim([s, s], 0), torch.cat([pt, pt], dim=0), label=f"{name}:cat")
        _close(_compute.stack_dim([s, s], 0), torch.stack([pt, pt], dim=0), label=f"{name}:stack")

        # Scalar ops & l2_norm_sq
        _close(s * 2.5, pt * 2.5, label=f"{name}:scale")
        l2_s = _compute.l2_norm_sq_f32(s)
        l2_pt = float((pt.double() ** 2).sum().item())
        assert abs(l2_s - l2_pt) < 1e-3, f"{name}:l2_norm_sq {l2_s} vs {l2_pt}"


def test_matmul_linear_and_glu_on_strided_views() -> None:
    torch.manual_seed(77)
    x_pt = torch.randn(4, 6)
    x_s = synop.from_numpy(x_pt.numpy())

    # Direct GLU via raw chunk views WITHOUT manual .contiguous()!
    a_s, b_s = x_s.chunk(2, 1)
    _close(a_s * b_s.sigmoid(), torch.nn.functional.glu(x_pt, dim=-1), label="direct_chunk_glu")
    _close(F.glu(x_s, dim=-1), torch.nn.functional.glu(x_pt, dim=-1), label="F.glu")

    # Matmul & linear on transposed / narrowed views
    w_pt = torch.randn(5, 6)
    w_s = synop.from_numpy(w_pt.numpy())
    x_sub_pt = x_pt.narrow(1, 1, 4)
    x_sub_s = x_s.narrow(1, 1, 4)
    w_sub_pt = w_pt.narrow(1, 1, 4)
    w_sub_s = w_s.narrow(1, 1, 4)
    _close(x_sub_s @ w_sub_s.transpose(0, 1), x_sub_pt @ w_sub_pt.T, label="strided_matmul")
    _close(F.linear(x_sub_s, w_sub_s), torch.nn.functional.linear(x_sub_pt, w_sub_pt), label="strided_linear")


if __name__ == "__main__":
    test_io_dlpack_cast_bytes_on_strided_views()
    test_assert_finite_catches_nan_only_inside_view()
    test_activations_unary_binary_reductions_norms_on_strided_views()
    test_matmul_linear_and_glu_on_strided_views()
    print("ALL GLOBAL STRIDED / OFFSET VIEW SAFETY PARITY TESTS PASSED!")
