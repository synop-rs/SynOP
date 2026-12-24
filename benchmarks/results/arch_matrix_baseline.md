# SynOP All-Architecture 5-Metric + Multi-DType Benchmark Matrix

- **Timestamp (UTC)**: `2026-12-24T10:01:43.401637+00:00`
- **GPU**: `NVIDIA GeForce RTX 5060 Ti` | **PyTorch**: `2.11.0+cu128` | **CPU**: `x86_64`
- **5 Core Metrics**: `CPU (ms)`, `CPU (%)`, `RAM Δ (MB)`, `VRAM Δ (MB)`, `GPU (ms)` (+ `PT GPU (ms)` & `Speedup`)

| Domain | Op | Shape | DType | CPU (ms) | CPU (%) | RAM Δ (MB) | VRAM Δ (MB) | GPU (ms) | PT GPU (ms) | Speedup | Status |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `F32` | 9.50 | 100% | 0.36 | 0.00 | 0.1215 | — | — | OK |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `BF16` | — | —% | 0.00 | 0.00 | 0.2092 | — | — | CPU:RuntimeError |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `F16` | — | —% | 0.00 | 0.00 | 0.1943 | — | — | CPU:RuntimeError |
| Seq/Delta | `gated_deltanet` | `B2,H4,S128,D64` | `F32` | 10.23 | 100% | 0.00 | 0.00 | 0.1347 | — | — | OK |
| Seq/Delta | `gated_deltanet` | `B2,H4,S128,D64` | `BF16` | — | —% | 0.00 | 0.00 | 0.2497 | — | — | CPU:RuntimeError |
| Seq/Delta | `kimi_delta_attn` | `B2,H4,S128,D64` | `F32` | 11.36 | 100% | 0.00 | 0.00 | 0.1410 | — | — | OK |
| Seq/Delta | `kimi_delta_attn` | `B2,H4,S128,D64` | `BF16` | — | —% | 0.00 | 0.00 | 0.2290 | — | — | CPU:RuntimeError |
| Seq/Delta | `gdla_attention` | `B2,H4,S128,D64` | `F32` | 0.69 | 101% | 0.00 | 0.00 | — | — | — | GPU:RuntimeError |
| Seq/Delta | `gdla_attention` | `B2,H4,S128,D64` | `BF16` | — | —% | 0.00 | 0.00 | — | — | — | CPU:RuntimeError,GPU:RuntimeError |
| SSM/Flex | `mamba2_ssd` | `B2,H4,S128,P64,N16` | `F32` | 1.58 | 101% | 0.00 | 0.00 | 0.0818 | — | — | OK |
| SSM/Flex | `mamba2_ssd` | `B2,H4,S128,P64,N16` | `BF16` | — | —% | 0.00 | 0.00 | 0.1002 | — | — | CPU:RuntimeError |
| SSM/Flex | `mamba3_forward` | `B2,H4,S128,P32,N16` | `F32` | — | —% | 0.00 | 0.00 | — | — | — | CPU:TypeError,GPU:TypeError |
| SSM/Flex | `mamba3_forward` | `B2,H4,S128,P32,N16` | `BF16` | — | —% | 0.00 | 0.00 | — | — | — | CPU:TypeError,GPU:TypeError |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `F32` | 156.35 | 100% | 2.06 | 2.00 | 0.1809 | 0.1308 | **0.72×** | OK |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `BF16` | — | —% | 0.00 | 0.00 | 0.0323 | 0.0407 | **1.26×** | CPU:RuntimeError |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `F16` | — | —% | 0.00 | 0.00 | 0.0307 | 0.0337 | **1.10×** | CPU:RuntimeError |
| MoE/Sparse | `moe_topk_router` | `T512,E64,K8` | `F32` | 1.24 | 101% | 0.00 | 0.00 | 0.0087 | 0.0267 | **3.08×** | OK |
| MoE/Sparse | `moe_topk_router` | `T512,E64,K8` | `BF16` | — | —% | 0.00 | 0.00 | 0.0076 | 0.0395 | **5.19×** | CPU:RuntimeError |
| MoE/Sparse | `latent_moe_ffn` | `T256,D256,L64,E8` | `F32` | — | —% | 0.00 | 0.00 | — | — | — | CPU:RuntimeError,GPU:RuntimeError |
| MoE/Sparse | `latent_moe_ffn` | `T256,D256,L64,E8` | `BF16` | — | —% | 0.00 | 0.00 | — | — | — | CPU:RuntimeError,GPU:RuntimeError |
| MoE/Sparse | `mhc_sinkhorn` | `M4,N512,D256` | `F32` | — | —% | 0.00 | 0.00 | — | — | — | CPU:PanicException,GPU:RuntimeError |
| MoE/Sparse | `mhc_sinkhorn` | `M4,N512,D256` | `BF16` | — | —% | 0.00 | 0.00 | — | — | — | CPU:RuntimeError,GPU:RuntimeError |
| MoE/Sparse | `mhc_sinkhorn` | `M4,N512,D256` | `F16` | — | —% | 0.00 | 0.00 | — | — | — | CPU:RuntimeError,GPU:RuntimeError |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `F32` | 8.70 | 100% | 2.91 | 4.00 | 0.0300 | 0.0610 | **2.03×** | OK |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `BF16` | — | —% | 0.00 | 2.00 | 0.0242 | 0.0618 | **2.56×** | CPU:RuntimeError |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `F16` | — | —% | 0.00 | 0.00 | 0.0181 | 0.0593 | **3.27×** | CPU:RuntimeError |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `F32` | 3.73 | 100% | 0.00 | 0.00 | 0.0076 | — | — | OK |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `BF16` | — | —% | 0.00 | 0.00 | 0.0082 | — | — | CPU:RuntimeError |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `F16` | — | —% | 0.00 | 0.00 | 0.0075 | — | — | CPU:RuntimeError |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `F32` | 10.65 | 100% | 0.00 | 0.00 | 0.0201 | — | — | OK |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `BF16` | — | —% | 0.00 | 0.00 | 0.0200 | — | — | CPU:RuntimeError |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `F16` | — | —% | 0.00 | 0.00 | 0.0200 | — | — | CPU:RuntimeError |
| Vision/SAM/DINO | `roi_align_2d` | `M64,C128,32x32->7x7` | `F32` | 20.81 | 100% | 0.00 | 2.00 | 0.0360 | — | — | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `F32` | 3.87 | 2038% | 0.00 | 0.00 | 0.1766 | 0.1806 | **1.02×** | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `BF16` | 48.16 | 389% | 0.00 | 0.00 | 0.0325 | 0.0338 | **1.04×** | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `F16` | 48.65 | 387% | 0.00 | 0.00 | 0.0327 | 0.0338 | **1.04×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `F32` | 3.55 | 2059% | 0.19 | 4.00 | 0.7920 | 0.1443 | **0.18×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `BF16` | 63.69 | 374% | 0.00 | 0.00 | 0.0365 | 0.0515 | **1.41×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `F16` | 65.20 | 363% | 0.00 | 0.00 | 0.0364 | 0.0519 | **1.43×** | OK |
| Vision/SAM/DINO | `dino_koleo_loss` | `N256,D384` | `F32` | 22.56 | 100% | 0.00 | 0.00 | 0.0440 | 0.1956 | **4.44×** | OK |
| Vision/SAM/DINO | `dino_sinkhorn` | `N256,K1024,I3` | `F32` | 30.33 | 100% | 0.00 | 0.00 | 0.1148 | 0.1883 | **1.64×** | OK |
| Video/World | `causal_conv3d` | `1x16x6x16x16,k3` | `F32` | 14.70 | 1010% | 0.00 | 0.00 | 0.0352 | 0.0665 | **1.89×** | OK |
| Video/World | `causal_conv3d` | `1x16x6x16x16,k3` | `BF16` | — | —% | 0.00 | 0.00 | 0.0441 | 0.0648 | **1.47×** | CPU:RuntimeError |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `F32` | 4.03 | 100% | 0.00 | 0.00 | 0.0142 | 0.0201 | **1.41×** | OK |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `BF16` | — | —% | 0.00 | 0.00 | 0.0140 | 0.0198 | **1.42×** | CPU:RuntimeError |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `F16` | — | —% | 0.00 | 0.00 | 0.0139 | 0.0216 | **1.56×** | CPU:RuntimeError |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `F32` | 4.85 | 100% | 0.00 | 0.00 | 0.0142 | — | — | OK |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `BF16` | — | —% | 0.00 | 0.00 | 0.0126 | — | — | CPU:RuntimeError |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `F16` | — | —% | 0.00 | 0.00 | 0.0139 | — | — | CPU:RuntimeError |
| Audio/Speech | `stft_log_mel` | `B2,L8000,M80` | `F32` | 112.91 | 100% | 0.00 | 0.00 | 0.0371 | — | — | OK |
| Audio/Speech | `rvq_quantize` | `N256,L4,C128,D64` | `F32` | 6.19 | 100% | 0.00 | 0.00 | 0.0944 | — | — | OK |
| Audio/Speech | `fsq_quantize` | `N4096,D6` | `F32` | 0.95 | 101% | 0.00 | 0.00 | 0.0066 | — | — | OK |
| Audio/Speech | `conformer_conv` | `B4,T128,D256,K15` | `F32` | 14.16 | 691% | 0.00 | 0.00 | 0.0602 | 0.1324 | **2.20×** | OK |
| Audio/Speech | `conformer_conv` | `B4,T128,D256,K15` | `BF16` | — | —% | 0.00 | 0.00 | 0.0313 | 0.1400 | **4.48×** | CPU:RuntimeError |
| Audio/Speech | `ctc_loss_gpu` | `T100,B16,V64,L32` | `F32` | 2.60 | 101% | 0.00 | 0.00 | 0.0393 | 0.1453 | **3.70×** | OK |
| 3D/GNN/SciML | `knn_3d` | `B2,N256,M512,K16` | `F32` | 9.76 | 100% | 0.00 | 0.00 | 0.3342 | 0.1606 | **0.48×** | OK |
| 3D/GNN/SciML | `fps_3d` | `B2,N1024->M128` | `F32` | 0.71 | 101% | 0.00 | 0.00 | 0.0701 | — | — | OK |
| 3D/GNN/SciML | `ball_query_3d` | `B2,N256,M1024,K32` | `F32` | 1.05 | 101% | 0.00 | 0.00 | 0.1001 | — | — | OK |
| 3D/GNN/SciML | `gnn_scatter_add` | `E16K,D64,N2048` | `F32` | 1.64 | 101% | 0.00 | 0.00 | 0.0899 | — | — | OK |
| 3D/GNN/SciML | `gnn_seg_softmax` | `E65K,S4096` | `F32` | 0.95 | 101% | 0.00 | 0.00 | 0.0395 | — | — | OK |
| 3D/GNN/SciML | `fno2d_spectral` | `B2,C16,64x64(CPU16)` | `F32` | 3.13 | 100% | 0.00 | 0.00 | 0.1739 | 0.1954 | **1.12×** | OK |
