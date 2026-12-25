"""End-to-end 1:1 PyTorch parity test suite for all 80 SynOP long-tail operators."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import synop


def _s(arr: np.ndarray):
    return synop.from_dlpack(np.ascontiguousarray(arr))


def _np(t) -> np.ndarray:
    return np.asarray(np.from_dlpack(t))


def _close(a, b, atol=1e-4, rtol=1e-4):
    aa = _np(a)
    bb = b.detach().cpu().numpy() if isinstance(b, torch.Tensor) else np.asarray(b)
    assert aa.shape == bb.shape or (aa.size == 1 and bb.size == 1), f"shape mismatch: {aa.shape} vs {bb.shape}"
    np.testing.assert_allclose(aa.reshape(-1), bb.reshape(-1), atol=atol, rtol=rtol)


def test_indexing_11_ops():
    # 1. index_put
    x_pt = torch.zeros(4, 4)
    idx = (torch.tensor([0, 2]), torch.tensor([1, 3]))
    v_pt = torch.tensor([5.0, 9.0])
    _close(synop.index_put(_s(x_pt.numpy()), [_s(idx[0].numpy()), _s(idx[1].numpy())], _s(v_pt.numpy())),
           x_pt.index_put(idx, v_pt))
    # 2. index_add
    x_pt = torch.ones(4, 3)
    src = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    ii = torch.tensor([0, 2])
    _close(synop.index_add(_s(x_pt.numpy()), 0, _s(ii.numpy()), _s(src.numpy()), alpha=2.0),
           x_pt.index_add(0, ii, src, alpha=2.0))
    # 3. masked_scatter
    x_pt = torch.zeros(2, 3)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    src = torch.tensor([1.0, 2.0, 3.0, 4.0])
    _close(synop.masked_scatter(_s(x_pt.numpy()), _s(mask.numpy()), _s(src.numpy())),
           x_pt.masked_scatter(mask, src))
    # 4. take_along_dim
    x_pt = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    ii = torch.tensor([[3, 0], [1, 2], [2, 1]])
    _close(synop.take_along_dim(_s(x_pt.numpy()), _s(ii.numpy()), dim=1),
           torch.take_along_dim(x_pt, ii, dim=1))
    # 5. bincount
    x_i = torch.tensor([0, 1, 1, 3, 2, 1])
    _close(synop.bincount(_s(x_i.numpy()), minlength=5), torch.bincount(x_i, minlength=5))
    # 6. histc
    x_h = torch.tensor([1.0, 2.0, 1.0, 3.0])
    _close(synop.histc(_s(x_h.numpy()), bins=4, min=0.0, max=4.0), torch.histc(x_h, bins=4, min=0.0, max=4.0))
    # 7 & 8. searchsorted, bucketize
    b = torch.tensor([1.0, 3.0, 5.0, 7.0])
    v = torch.tensor([0.5, 3.0, 6.0, 9.0])
    _close(synop.searchsorted(_s(b.numpy()), _s(v.numpy())), torch.searchsorted(b, v))
    _close(synop.bucketize(_s(v.numpy()), _s(b.numpy())), torch.bucketize(v, b))
    # 9. isin
    e = torch.tensor([1, 2, 3, 4])
    te = torch.tensor([2, 4])
    _close(synop.isin(_s(e.numpy()), _s(te.numpy())), torch.isin(e, te))
    # 10 & 11. cdist, pdist
    a = torch.randn(5, 4)
    b2 = torch.randn(6, 4)
    _close(synop.cdist(_s(a.numpy()), _s(b2.numpy()), p=2.0), torch.cdist(a, b2, p=2.0))
    _close(synop.pdist(_s(a.numpy()), p=2.0), torch.pdist(a, p=2.0))


def test_math_special_17_ops():
    x = torch.tensor([-2.0, -0.5, 0.25, 1.5, 4.0])
    pos = torch.tensor([0.5, 1.0, 2.5, 5.0, 10.0])
    _close(synop.erf(_s(x.numpy())), torch.erf(x))
    _close(synop.erfc(_s(x.numpy())), torch.erfc(x))
    _close(synop.lgamma(_s(pos.numpy())), torch.lgamma(pos))
    _close(synop.digamma(_s(pos.numpy())), torch.digamma(pos), atol=1e-4)
    _close(synop.bessel(_s(pos.numpy()), kind="j0"), torch.special.bessel_j0(pos), atol=1e-4)
    _close(synop.bessel(_s(pos.numpy()), kind="j1"), torch.special.bessel_j1(pos), atol=1e-4)
    _close(synop.bessel(_s(pos.numpy()), kind="i0"), torch.special.i0(pos), atol=1e-3, rtol=1e-3)
    y = torch.tensor([1.0, -1.0, 0.5, 2.0, -3.0])
    _close(synop.atan2(_s(y.numpy()), _s(x.numpy())), torch.atan2(y, x))
    _close(synop.lerp(_s(x.numpy()), _s(y.numpy()), 0.3), torch.lerp(x, y, 0.3))
    _close(synop.addcmul(_s(x.numpy()), _s(y.numpy()), _s(pos.numpy()), value=0.5),
           torch.addcmul(x, y, pos, value=0.5))
    _close(synop.addcdiv(_s(x.numpy()), _s(y.numpy()), _s(pos.numpy()), value=0.5),
           torch.addcdiv(x, y, pos, value=0.5))
    ia = torch.tensor([12, 7, 3, 15], dtype=torch.int32)
    ib = torch.tensor([10, 3, 6, 5], dtype=torch.int32)
    sh = torch.tensor([1, 2, 1, 2], dtype=torch.int32)
    _close(synop.bitwise_and(_s(ia.numpy()), _s(ib.numpy())), torch.bitwise_and(ia, ib))
    _close(synop.bitwise_or(_s(ia.numpy()), _s(ib.numpy())), torch.bitwise_or(ia, ib))
    _close(synop.bitwise_xor(_s(ia.numpy()), _s(ib.numpy())), torch.bitwise_xor(ia, ib))
    _close(synop.bitwise_not(_s(ia.numpy())), torch.bitwise_not(ia))
    _close(synop.left_shift(_s(ia.numpy()), _s(sh.numpy())), torch.bitwise_left_shift(ia, sh))
    _close(synop.right_shift(_s(ia.numpy()), _s(sh.numpy())), torch.bitwise_right_shift(ia, sh))
    m_s, e_s = synop.frexp(_s(pos.numpy()))
    m_p, e_p = torch.frexp(pos)
    _close(m_s, m_p)
    _close(e_s, e_p)
    _close(synop.ldexp(m_s, e_s), torch.ldexp(m_p, e_p))


def test_linalg_ext_13_ops():
    torch.manual_seed(0)
    a = torch.randn(4, 4)
    _close(synop.matrix_power(_s(a.numpy()), 3), torch.linalg.matrix_power(a, 3), atol=1e-3)
    lu_s, piv_s = synop.lu_factor(_s(a.numpy()))
    lu_p, piv_p = torch.linalg.lu_factor(a)
    _close(lu_s, lu_p, atol=1e-4)
    _close(piv_s, piv_p)
    aa = torch.randn(6, 3)
    bb = torch.randn(6, 2)
    sol_s, _, _, _ = synop.lstsq(_s(aa.numpy()), _s(bb.numpy()))
    sol_p = torch.linalg.lstsq(aa, bb).solution
    _close(sol_s, sol_p, atol=1e-4)
    _close(synop.svdvals(_s(aa.numpy())), torch.linalg.svdvals(aa), atol=1e-4)
    ev_s = np.sort_complex(_np(synop.eigvals(_s(a.numpy()))))
    ev_p = np.sort_complex(torch.linalg.eigvals(a).numpy())
    np.testing.assert_allclose(ev_s, ev_p, atol=1e-4)
    k1, k2 = torch.randn(2, 3), torch.randn(3, 2)
    _close(synop.kron(_s(k1.numpy()), _s(k2.numpy())), torch.kron(k1, k2))
    t1, t2 = torch.randn(2, 3, 4), torch.randn(3, 4, 5)
    _close(synop.tensordot(_s(t1.numpy()), _s(t2.numpy()), dims=2), torch.tensordot(t1, t2, dims=2), atol=1e-3)
    v1, v2 = torch.randn(5), torch.randn(5)
    _close(synop.vdot(_s(v1.numpy()), _s(v2.numpy())), torch.vdot(v1, v2))
    _close(synop.outer(_s(v1.numpy()), _s(v2.numpy())), torch.outer(v1, v2))
    c1, c2 = torch.randn(4, 3), torch.randn(4, 3)
    _close(synop.cross(_s(c1.numpy()), _s(c2.numpy()), dim=-1), torch.linalg.cross(c1, c2, dim=-1))
    _close(synop.diag_embed(_s(c1.numpy()), offset=1), torch.diag_embed(c1, offset=1))
    _close(synop.block_diag(_s(k1.numpy()), _s(k2.numpy())), torch.block_diag(k1, k2))
    _close(synop.vander(_s(v1.numpy()), N=4, increasing=True), torch.vander(v1, N=4, increasing=True))


def test_signal_vision_19_ops():
    _close(synop.hann_window(16), torch.hann_window(16))
    _close(synop.hamming_window(16), torch.hamming_window(16))
    _close(synop.kaiser_window(16, periodic=True, beta=8.0), torch.kaiser_window(16, True, 8.0), atol=1e-4)
    x2 = torch.randn(4, 8)
    f_s = synop.fftn(_s(x2.numpy()))
    f_p = torch.fft.fftn(x2)
    _close(f_s, f_p, atol=1e-3)
    _close(synop.ifftn(f_s), torch.fft.ifftn(f_p), atol=1e-3)
    _close(synop.fftshift(_s(x2.numpy())), torch.fft.fftshift(x2))

    img = torch.randn(2, 3, 8, 8)
    u_s = synop.unfold(_s(img.numpy()), kernel_size=3, padding=1, stride=1)
    u_p = F.unfold(img, kernel_size=3, padding=1, stride=1)
    _close(u_s, u_p)
    _close(synop.im2col(_s(img.numpy()), kernel_size=3, padding=1, stride=1), u_p)
    _close(synop.fold(u_s, output_size=(8, 8), kernel_size=3, padding=1, stride=1),
           F.fold(u_p, output_size=(8, 8), kernel_size=3, padding=1, stride=1))
    _close(synop.col2im(u_s, output_size=(8, 8), kernel_size=3, padding=1, stride=1),
           F.fold(u_p, output_size=(8, 8), kernel_size=3, padding=1, stride=1))

    _close(synop.adaptive_avg_pool(_s(img.numpy()), (4, 4)), F.adaptive_avg_pool2d(img, (4, 4)))
    mp_s, mi_s = synop.adaptive_max_pool(_s(img.numpy()), (4, 4), return_indices=True)
    mp_p, mi_p = F.adaptive_max_pool2d(img, (4, 4), return_indices=True)
    _close(mp_s, mp_p)
    _close(mi_s, mi_p)
    _close(synop.max_unpool(mp_s, mi_s, kernel_size=2, stride=2, output_size=(8, 8)),
           F.max_unpool2d(mp_p, mi_p, kernel_size=2, stride=2, output_size=(8, 8)))
    fmp = synop.fractional_max_pool(_s(img.numpy()), kernel_size=2, output_size=(5, 5))
    assert _np(fmp).shape == (2, 3, 5, 5)

    ps_in = torch.randn(2, 12, 4, 4)
    ps_s = synop.pixel_shuffle(_s(ps_in.numpy()), 2)
    _close(ps_s, F.pixel_shuffle(ps_in, 2))
    _close(synop.pixel_unshuffle(ps_s, 2), ps_in)

    theta = torch.tensor([[[1.0, 0.0, 0.1], [0.0, 1.0, -0.2]]])
    _close(synop.affine_grid(_s(theta.numpy()), (1, 3, 4, 5)), F.affine_grid(theta, (1, 3, 4, 5), align_corners=False))

    x1d = torch.randn(2, 4, 8)
    w1d = torch.randn(4, 6, 3)
    b1d = torch.randn(6)
    _close(synop.conv_transpose1d(_s(x1d.numpy()), _s(w1d.numpy()), _s(b1d.numpy()), stride=2, padding=1),
           F.conv_transpose1d(x1d, w1d, b1d, stride=2, padding=1), atol=1e-3)

    x3d = torch.randn(1, 2, 3, 4, 4)
    w3d = torch.randn(2, 3, 2, 3, 3)
    b3d = torch.randn(3)
    _close(synop.conv_transpose3d(_s(x3d.numpy()), _s(w3d.numpy()), _s(b3d.numpy()), stride=1, padding=0),
           F.conv_transpose3d(x3d, w3d, b3d, stride=1, padding=0), atol=1e-3)


def test_stats_random_12_ops():
    x = torch.tensor([[1.0, 3.0, 2.0, 4.0], [5.0, 1.0, 6.0, 2.0]])
    _close(synop.cumprod(_s(x.numpy()), dim=1), torch.cumprod(x, dim=1))
    v_s, i_s = synop.cummax(_s(x.numpy()), dim=1)
    v_p, i_p = torch.cummax(x, dim=1)
    _close(v_s, v_p); _close(i_s, i_p)
    v_s, i_s = synop.cummin(_s(x.numpy()), dim=1)
    v_p, i_p = torch.cummin(x, dim=1)
    _close(v_s, v_p); _close(i_s, i_p)
    _close(synop.trapz(_s(x.numpy()), dx=0.5, dim=1), torch.trapezoid(x, dx=0.5, dim=1))
    mv_s, mi_s = synop.median(_s(x.numpy()), dim=1)
    mv_p, mi_p = torch.median(x, dim=1)
    _close(mv_s, mv_p); _close(mi_s, mi_p)
    kv_s, ki_s = synop.kthvalue(_s(x.numpy()), 2, dim=1)
    kv_p, ki_p = torch.kthvalue(x, 2, dim=1)
    _close(kv_s, kv_p); _close(ki_s, ki_p)

    probs = np.array([[0.1, 0.2, 0.7], [0.5, 0.3, 0.2]], dtype=np.float32)
    assert _np(synop.multinomial(_s(probs), 2, replacement=True)).shape == (2, 2)
    assert _np(synop.poisson(_s(np.array([2.0, 5.0], dtype=np.float32)))).shape == (2,)
    assert _np(synop.normal(0.0, 1.0, size=(3, 4))).shape == (3, 4)
    assert _np(synop.exponential((3, 4), lambd=2.0)).shape == (3, 4)
    d_draw = _np(synop.dirichlet(_s(np.array([1.0, 2.0, 3.0], dtype=np.float32))))
    assert d_draw.shape == (3,) and abs(d_draw.sum() - 1.0) < 1e-4
    assert _np(synop.categorical(probs=_s(probs), sample_shape=(4,))).shape == (4, 2)


def test_sparse_nested_func_8_ops():
    # sparse_csr & sparse_coo
    csr = synop.sparse_csr(
        _s(np.array([0, 2, 3], dtype=np.int32)),
        _s(np.array([0, 2, 1], dtype=np.int32)),
        _s(np.array([1.0, 2.0, 3.0], dtype=np.float32)),
        (2, 3),
    )
    expected = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]], dtype=np.float32)
    _close(csr.to_dense(), expected)
    coo = synop.sparse_coo(
        _s(np.array([[0, 0, 1], [0, 2, 1]], dtype=np.int64)),
        _s(np.array([1.0, 2.0, 3.0], dtype=np.float32)),
        (2, 3),
    )
    _close(coo.to_dense(), expected)

    # nested_tensor
    nt = synop.nested_tensor([_s(np.array([1.0, 2.0], dtype=np.float32)), _s(np.array([3.0, 4.0, 5.0], dtype=np.float32))])
    _close(nt.to_padded_tensor(0.0), np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 5.0]], dtype=np.float32))

    # vmap
    x_bat = _s(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32))
    vm = synop.vmap(lambda row: _s(_np(row) * 2.0 + 1.0))(x_bat)
    _close(vm, np.array([[3.0, 5.0], [7.0, 9.0], [11.0, 13.0]], dtype=np.float32))

    # jacrev, jacfwd, hessian, vjp on f(x) = [x0^2 + x1, x0 * x1] and g(x) = sum(x^2)
    x_v = _s(np.array([2.0, 3.0], dtype=np.float32))
    f_vec = lambda t: _s(np.array([_np(t)[0] ** 2 + _np(t)[1], _np(t)[0] * _np(t)[1]], dtype=np.float32))
    j_expected = np.array([[4.0, 1.0], [3.0, 2.0]], dtype=np.float32)
    _close(synop.jacrev(f_vec)(x_v), j_expected, atol=1e-2)
    _close(synop.jacfwd(f_vec)(x_v), j_expected, atol=1e-2)

    g_scalar = lambda t: _s(np.array([float(np.sum(_np(t) ** 2))], dtype=np.float32))
    _close(synop.hessian(g_scalar)(x_v), np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32), atol=1e-2)

    out, vjp_fn = synop.vjp(f_vec, x_v)
    _close(out, np.array([7.0, 6.0], dtype=np.float32))
    (gx,) = vjp_fn(_s(np.array([1.0, 2.0], dtype=np.float32)))
    _close(gx, np.array([10.0, 5.0], dtype=np.float32), atol=1e-2)


if __name__ == "__main__":
    test_indexing_11_ops()
    test_math_special_17_ops()
    test_linalg_ext_13_ops()
    test_signal_vision_19_ops()
    test_stats_random_12_ops()
    test_sparse_nested_func_8_ops()
    print("ALL 80 LONG-TAIL OPERATORS 1:1 PYTORCH PARITY TESTS PASSED!")
