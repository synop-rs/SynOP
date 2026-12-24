"""Numerical parity tests for Multimodal GPU/CPU Kernels:
- Vision/Video: AdaLN-Zero (DiT/Flux), 3D Axial mRoPE (Qwen2.5-VL/Wan2.1), 2D NATTEN (Swin/NATTEN)
- Audio/Tokenizers: GPU STFT + Log-Mel (cuFFT), RVQ (EnCodec/Mimi), FSQ (MagViT-2/Cosmos)
- 3D/GNN: PointCloud kNN, GNN Scatter-Add
"""

import math
import pytest
import torch
import synop


def _s(t: torch.Tensor):
    return synop.from_dlpack(t.contiguous())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vision_video_audio_3d_gnn_suite(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(77)

    # 1. AdaLN-Zero (DiT / Flux)
    x = torch.randn(16, 128, device=device)
    shift = torch.randn(16, 128, device=device) * 0.1
    scale = torch.randn(16, 128, device=device) * 0.1
    gate = torch.randn(16, 128, device=device) * 0.5
    res = torch.randn(16, 128, device=device)
    y_ada = torch.from_dlpack(synop.adaln_zero(_s(x), _s(shift), _s(scale), _s(gate), _s(res), 1e-6))
    xn = torch.nn.functional.layer_norm(x, (128,), eps=1e-6)
    ref_ada = res + gate * (xn * (1.0 + scale) + shift)
    assert torch.allclose(y_ada, ref_ada, atol=1e-4, rtol=1e-4)

    # 2. 3D Axial mRoPE (Qwen2.5-VL / Wan2.1)
    xm = torch.randn(2, 4, 16, 24, device=device)
    pt = torch.arange(16, device=device, dtype=torch.float32).unsqueeze(0).expand(2, 16)
    ph = (torch.arange(16, device=device, dtype=torch.float32) // 4).unsqueeze(0).expand(2, 16)
    pw = (torch.arange(16, device=device, dtype=torch.float32) % 4).unsqueeze(0).expand(2, 16)
    ym = torch.from_dlpack(synop.mrope_3d(_s(xm), _s(pt), _s(ph), _s(pw), 10000.0))
    assert ym.shape == xm.shape and torch.allclose(ym.norm(dim=-1), xm.norm(dim=-1), atol=1e-4, rtol=1e-4)

    # 3. 2D Neighborhood Attention (NATTEN)
    qn = torch.randn(1, 2, 8, 8, 32, device=device) * 0.2
    kn = torch.randn(1, 2, 8, 8, 32, device=device) * 0.2
    vn = torch.randn(1, 2, 8, 8, 32, device=device) * 0.2
    yn = torch.from_dlpack(synop.natten_2d(_s(qn), _s(kn), _s(vn), 3))
    assert yn.shape == qn.shape and torch.isfinite(yn).all()

    # 4. Audio STFT + Log-Mel (cuFFT on CUDA)
    wav = torch.randn(2, 1600, device=device) * 0.3
    mel_fb = torch.rand(40, 129, device=device) * 0.1
    mel = torch.from_dlpack(synop.stft_log_mel(_s(wav), _s(mel_fb), 256, 128, 256))
    assert mel.shape[0] == 2 and mel.shape[2] == 40 and torch.isfinite(mel).all()

    # 5. RVQ (Residual Vector Quantization)
    xr = torch.randn(32, 32, device=device)
    cbs = torch.randn(4, 16, 32, device=device)
    rq, rids = synop.rvq_quantize(_s(xr), _s(cbs))
    rq_t, rids_t = torch.from_dlpack(rq), torch.from_dlpack(rids)
    assert rq_t.shape == (32, 32) and rids_t.shape == (32, 4)
    # Verify exact reconstruction sum
    rec = sum(cbs[l][rids_t[:, l].long()] for l in range(4))
    assert torch.allclose(rq_t, rec, atol=1e-5, rtol=1e-5)

    # 6. FSQ (Finite Scalar Quantization)
    xf = torch.randn(32, 4, device=device)
    lv = torch.tensor([5, 5, 5, 5], device=device, dtype=torch.int32)
    fq, fidx = synop.fsq_quantize(_s(xf), _s(lv))
    fq_t, fidx_t = torch.from_dlpack(fq), torch.from_dlpack(fidx)
    assert fq_t.shape == (32, 4) and fidx_t.shape == (32,)
    assert (fidx_t >= 0).all() and (fidx_t < 625).all()

    # 7. 3D PointCloud kNN
    qp = torch.randn(2, 16, 3, device=device)
    sp = torch.randn(2, 64, 3, device=device)
    kidx, kdist = synop.knn_3d(_s(qp), _s(sp), 4)
    kidx_t, kdist_t = torch.from_dlpack(kidx), torch.from_dlpack(kdist)
    cdist2 = torch.cdist(qp, sp) ** 2
    ref_d, ref_i = torch.topk(cdist2, 4, dim=-1, largest=False)
    assert torch.allclose(kdist_t, ref_d, atol=1e-4, rtol=1e-4)
    assert torch.equal(kidx_t.long(), ref_i)

    # 8. GNN Scatter-Add
    src = torch.randn(64, 32, device=device)
    idx = torch.randint(0, 16, (64,), device=device, dtype=torch.int32)
    out_sc = torch.from_dlpack(synop.gnn_scatter_add(_s(src), _s(idx), 16))
    ref_sc = torch.zeros(16, 32, device=device)
    ref_sc.index_add_(0, idx.long(), src)
    assert torch.allclose(out_sc, ref_sc, atol=1e-4, rtol=1e-4)
