"""Layer 2 (`synop.tensor` + `synop.io`) Python binding E2E tests."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest

import synop
from synop import io, tensor


def _assert_close(a: list[float], b: list[float], tol: float = 1e-4) -> None:
    assert len(a) == len(b), f"length mismatch: {len(a)} vs {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        assert math.isclose(x, y, rel_tol=tol, abs_tol=tol), f"idx {i}: {x} != {y}"


def test_einsum_contractions() -> None:
    a = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
    b = synop.Tensor.from_list([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], [3, 2])
    c = tensor.einsum("ij,jk->ik", [a, b])
    assert c.shape == [2, 2]
    _assert_close(c.tolist(), [58.0, 64.0, 139.0, 154.0])

    # Batched matmul via einsum
    ba = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0, 2.0, 0.0, 0.0, 2.0], [2, 2, 2])
    bb = synop.Tensor.from_list([1.0, 0.0, 0.0, 1.0, 3.0, 4.0, 5.0, 6.0], [2, 2, 2])
    bc = tensor.einsum("bij,bjk->bik", [ba, bb])
    assert bc.shape == [2, 2, 2]
    _assert_close(bc.tolist(), [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0])

    # Transpose via einsum
    at = tensor.einsum("ij->ji", [a])
    assert at.shape == [3, 2]
    _assert_close(at.tolist(), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0])


def test_exact_linalg_decompositions_and_matrix_functions() -> None:
    # SPD 3x3 matrix: A = [[4, 1, 0], [1, 3, 1], [0, 1, 2]]
    spd = synop.Tensor.from_list([4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0], [3, 3])

    # Cholesky: L @ L^T == A
    l_mat = tensor.cholesky(spd, upper=False)
    recon = l_mat.matmul(l_mat, transpose_b=True)
    _assert_close(recon.tolist(), spd.tolist(), tol=1e-4)

    # QR: Q @ R == A and Q^T @ Q == I
    q, r = tensor.qr(spd, full_matrices=False)
    _assert_close((q @ r).tolist(), spd.tolist(), tol=1e-4)
    qtq = tensor.einsum("ji,jk->ik", [q, q])
    _assert_close(qtq.tolist(), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], tol=1e-4)

    # SVD: U @ diag(S) @ Vt == A
    u, s, vt = tensor.svd(spd, full_matrices=False)
    assert s.shape == [3]
    usv = tensor.einsum("ik,k,kj->ij", [u, s, vt])
    _assert_close(usv.tolist(), spd.tolist(), tol=1e-4)

    # Eigh: V @ diag(w) @ V^T == A
    w, v = tensor.eigh(spd)
    eig_recon = tensor.einsum("ik,k,jk->ij", [v, w, v])
    _assert_close(eig_recon.tolist(), spd.tolist(), tol=1e-4)

    # Solve & Inv & Det & Slogdet
    rhs = synop.Tensor.from_list([5.0, 5.0, 3.0], [3])
    x = tensor.solve(spd, rhs)
    _assert_close(x.tolist(), [1.0, 1.0, 1.0], tol=1e-4)

    a_inv = tensor.inv(spd)
    _assert_close((spd @ a_inv).tolist(), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], tol=1e-4)

    # det([[4,1,0],[1,3,1],[0,1,2]]) = 4*(6-1) - 1*(2-0) = 18
    det_val = tensor.det(spd)
    sign, logabs = tensor.slogdet(spd)
    assert math.isclose(det_val, 18.0, rel_tol=1e-4)
    assert sign == 1.0
    assert math.isclose(math.exp(logabs), 18.0, rel_tol=1e-4)

    # Norms & cond
    assert tensor.matrix_norm(spd, None) > 0.0
    assert tensor.nuclear_norm(spd) > 0.0
    assert tensor.cond(spd) >= 1.0

    # Matrix exponential of diagonal matrix diag(0, 1) -> diag(1, e)
    d2 = synop.Tensor.from_list([0.0, 0.0, 0.0, 1.0], [2, 2])
    exp_d2 = tensor.matrix_exp(d2)
    _assert_close(exp_d2.tolist(), [1.0, 0.0, 0.0, math.e], tol=1e-4)

    # SPD sqrt: S @ S == A and S @ S^{-1} == I
    s_mat, is_mat = tensor.matrix_sqrt_spd(spd)
    _assert_close((s_mat @ s_mat).tolist(), spd.tolist(), tol=1e-4)
    _assert_close((s_mat @ is_mat).tolist(), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], tol=1e-4)

    # Muon quintic Newton-Schulz orthogonalization (Jordan 2024): compresses singular values toward ~1
    g = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 1.5, 0.2, 2.5], [3, 3])
    g_orth = tensor.newton_schulz_orthogonalize(g, steps=5)
    _, s_orth, _ = tensor.svd(g_orth, full_matrices=False)
    for sv in s_orth.tolist():
        assert 0.6 <= sv <= 1.35, f"unexpected NS singular value {sv}"
    assert tensor.cond(g_orth) < tensor.cond(g)


def test_krylov_and_randomized_spectral() -> None:
    spd = synop.Tensor.from_list([4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0], [3, 3])
    rhs = synop.Tensor.from_list([5.0, 5.0, 3.0], [3])

    x_cg, iters_cg, res_cg = tensor.solve_cg(spd, rhs)
    assert iters_cg <= 10 and res_cg < 1e-5
    _assert_close(x_cg.tolist(), [1.0, 1.0, 1.0], tol=1e-4)

    x_gm, iters_gm, res_gm = tensor.solve_gmres(spd, rhs)
    assert iters_gm <= 10 and res_gm < 1e-5
    _assert_close(x_gm.tolist(), [1.0, 1.0, 1.0], tol=1e-4)

    u, s, vt = tensor.randomized_svd(spd, target_rank=3, oversampling=0, power_iterations=2, seed=7)
    recon = tensor.einsum("ik,k,kj->ij", [u, s, vt])
    _assert_close(recon.tolist(), spd.tolist(), tol=1e-3)

    # Trace of spd is 4 + 3 + 2 = 9
    tr_est = tensor.hutchinson_trace(spd, num_samples=256, seed=7)
    assert abs(tr_est - 9.0) < 1.5


def test_sparse_csr_and_spatial_graph_ops() -> None:
    dense = synop.Tensor.from_list([2.0, 0.0, 1.0, 0.0, 3.0, 0.0], [2, 3])
    csr = tensor.CsrMatrix.from_dense(dense, eps=0.0)
    assert csr.shape == (2, 3)
    assert csr.nnz == 3

    rhs = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])
    spmm_out = csr.spmm(rhs)
    dense_out = dense @ rhs
    _assert_close(spmm_out.tolist(), dense_out.tolist(), tol=1e-5)

    vec = synop.Tensor.from_list([1.0, 2.0, 3.0], [3])
    spmv_out = csr.spmv(vec)
    _assert_close(spmv_out.tolist(), [5.0, 6.0], tol=1e-5)

    csr_t = csr.transpose()
    assert csr_t.shape == (3, 2)
    assert csr_t.nnz == 3

    # Spatial kNN + FPS + ball_query + radius_search
    pts = synop.Tensor.from_list(
        [0.0, 0.0, 1.0, 0.0, 10.0, 0.0, 10.0, 10.0], [4, 2]
    )
    queries = synop.Tensor.from_list([0.1, 0.0, 9.9, 9.9], [2, 2])
    indices, dists_sq = tensor.knn_search(pts, queries, k=2)
    assert indices == [[0, 1], [3, 2]]
    assert dists_sq[0][0] < dists_sq[0][1]

    fps = tensor.farthest_point_sampling(pts, num_samples=3, start_idx=0)
    assert fps[0] == 0
    assert fps[1] == 3  # (10, 10) is farthest from (0, 0)
    assert len(set(fps)) == 3

    balls = tensor.ball_query(pts, queries, radius=1.5, max_samples=2)
    assert balls[0] == [0, 1]

    # Graph scatter_reduce & scatter_softmax
    src = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0, 10.0, 20.0], [3, 2])
    out_sum = tensor.scatter_reduce(src, [0, 0, 1], num_dst=2, reduce="sum")
    _assert_close(out_sum.tolist(), [4.0, 6.0, 10.0, 20.0])

    out_mean = tensor.scatter_reduce(src, [0, 0, 1], num_dst=2, reduce="mean")
    _assert_close(out_mean.tolist(), [2.0, 3.0, 10.0, 20.0])

    logits = synop.Tensor.from_list([0.0, 0.0, 2.0], [3, 1])
    probs = tensor.scatter_softmax(logits, [0, 0, 1], num_dst=2).tolist()
    _assert_close(probs, [0.5, 0.5, 1.0], tol=1e-5)


def test_io_safetensors_and_gguf_roundtrip(tmp_path: Path) -> None:
    w = synop.Tensor.from_list([1.25, -2.5, 3.75, 4.0], [2, 2])
    b = synop.Tensor.from_list([0.5, -0.5], [2])

    # In-memory Safetensors round-trip with metadata
    raw = io.serialize_safetensors({"weight": w, "bias": b}, metadata={"framework": "synop"})
    assert len(raw) > 16
    loaded_mem = io.deserialize_safetensors(raw)
    assert set(loaded_mem.keys()) == {"weight", "bias"}
    assert loaded_mem["weight"].shape == [2, 2]
    _assert_close(loaded_mem["weight"].tolist(), w.tolist(), tol=1e-6)
    _assert_close(loaded_mem["bias"].tolist(), b.tolist(), tol=1e-6)

    # Disk Safetensors mmap round-trip
    st_path = tmp_path / "model.safetensors"
    io.save_safetensors(str(st_path), {"weight": w, "bias": b}, metadata={"step": "42"})
    loaded_disk = io.load_safetensors(str(st_path))
    _assert_close(loaded_disk["weight"].tolist(), w.tolist(), tol=1e-6)
    _assert_close(loaded_disk["bias"].tolist(), b.tolist(), tol=1e-6)

    # GGUF v3 writer -> parser & disk round-trip
    fmt_q4k = io.ggml_type_to_storage_format(io.GGML_TYPE_Q4_K)
    assert fmt_q4k is not None and fmt_q4k.is_sub_byte_or_packed
    assert fmt_q4k == synop.StorageFormat.block_quantized(
        synop.QuantScheme.from_name("gguf_q4_k")
    )
    assert io.ggml_tensor_byte_len(io.GGML_TYPE_Q4_K, 256) == 144

    writer = io.GgufWriter()
    writer.add_meta_str("general.architecture", "synop-llama")
    writer.add_meta_u32("llama.block_count", 12)
    writer.add_meta_f32("llama.rope.freq_base", 500000.0)
    writer.add_meta_bool("synop.verified", True)
    writer.add_dense_tensor("tok_emb.weight", w)

    gguf_bytes = writer.finish_bytes()
    parsed = io.GgufFile.parse(gguf_bytes)
    assert parsed.version == 3
    meta = parsed.metadata()
    assert meta["general.architecture"] == "synop-llama"
    assert meta["llama.block_count"] == 12
    assert math.isclose(meta["llama.rope.freq_base"], 500000.0, rel_tol=1e-5)
    assert meta["synop.verified"] is True
    assert parsed.tensor_names() == ["tok_emb.weight"]

    info = parsed.tensor_info("tok_emb.weight")
    assert info is not None
    assert info.dims == [2, 2]
    assert info.ggml_type == io.GGML_TYPE_F32
    assert info.byte_len == 16

    tb = parsed.tensor_bytes("tok_emb.weight")
    assert tb is not None and len(tb) == 16
    unpacked = list(struct.unpack("<4f", tb))
    _assert_close(unpacked, w.tolist(), tol=1e-6)

    gguf_path = tmp_path / "model.gguf"
    writer.save(str(gguf_path))
    reloaded = io.GgufFile.load(str(gguf_path))
    assert reloaded.tensor_names() == ["tok_emb.weight"]
    assert reloaded.tensor_bytes("tok_emb.weight") == tb
