# SynOP All-Architecture 5-Metric + Multi-DType Benchmark Matrix

- **Timestamp (UTC)**: `2026-12-24T10:06:18.354714+00:00`
- **GPU**: `NVIDIA GeForce RTX 5060 Ti` | **PyTorch**: `2.11.0+cu128` | **CPU**: `x86_64`
- **5 Core Metrics**: `CPU (ms)`, `CPU (%)`, `RAM Δ (MB)`, `VRAM Δ (MB)`, `GPU (ms)` (+ `PT GPU (ms)` & `Speedup`)

| Domain | Op | Shape | DType | CPU (ms) | CPU (%) | RAM Δ (MB) | VRAM Δ (MB) | GPU (ms) | PT GPU (ms) | Speedup | Status |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `F32` | 9.78 | 100% | 0.30 | 0.00 | 0.1213 | — | — | OK |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `BF16` | 12.78 | 100% | 0.00 | 0.00 | 0.2095 | — | — | OK |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `F16` | 13.33 | 100% | 0.00 | 0.00 | 0.1944 | — | — | OK |
| Seq/Delta | `gated_deltanet` | `B2,H4,S128,D64` | `F32` | 9.86 | 100% | 0.00 | 0.00 | 0.1347 | — | — | OK |
| Seq/Delta | `gated_deltanet` | `B2,H4,S128,D64` | `BF16` | 12.69 | 100% | 0.00 | 0.00 | 0.1940 | — | — | OK |
| Seq/Delta | `kimi_delta_attn` | `B2,H4,S128,D64` | `F32` | 12.30 | 100% | 0.00 | 0.00 | 0.1409 | — | — | OK |
| Seq/Delta | `kimi_delta_attn` | `B2,H4,S128,D64` | `BF16` | 16.21 | 100% | 0.00 | 0.00 | 0.2288 | — | — | OK |
| Seq/Delta | `gdla_attention` | `B2,H4,S128,Dc64` | `F32` | 5.86 | 100% | 0.00 | 0.00 | 0.0348 | — | — | OK |
| Seq/Delta | `gdla_attention` | `B2,H4,S128,Dc64` | `BF16` | 10.36 | 100% | 0.06 | 0.00 | 0.0470 | — | — | OK |
| SSM/Flex | `mamba2_ssd` | `B2,H4,S128,P64,N16` | `F32` | 1.99 | 100% | 0.00 | 0.00 | 0.0820 | — | — | OK |
| SSM/Flex | `mamba2_ssd` | `B2,H4,S128,P64,N16` | `BF16` | 3.77 | 100% | 0.00 | 0.00 | 0.1001 | — | — | OK |
| SSM/Flex | `mamba3_forward` | `B2,H4,S64,P16,N16,R2` | `F32` | 1.40 | 101% | 0.00 | 0.00 | 0.0862 | — | — | OK |
| SSM/Flex | `mamba3_forward` | `B2,H4,S64,P16,N16,R2` | `BF16` | 1.99 | 100% | 0.00 | 0.00 | 0.0917 | — | — | OK |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `F32` | 157.85 | 100% | 2.06 | 2.00 | 0.1764 | 0.1311 | **0.74×** | OK |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `BF16` | 180.48 | 100% | 0.00 | 2.00 | 0.0433 | 0.0410 | **0.95×** | OK |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `F16` | 183.48 | 100% | 0.00 | 0.00 | 0.0306 | 0.0337 | **1.10×** | OK |
| MoE/Sparse | `moe_topk_router` | `T512,E64,K8` | `F32` | 1.26 | 101% | 0.00 | 0.00 | 0.0085 | 0.0287 | **3.37×** | OK |
| MoE/Sparse | `moe_topk_router` | `T512,E64,K8` | `BF16` | 1.59 | 101% | 0.00 | 0.00 | 0.0079 | 0.0401 | **5.09×** | OK |
| MoE/Sparse | `latent_moe_ffn` | `T256,D256,L64,E8` | `F32` | 8.17 | 990% | 0.00 | 0.00 | 0.0908 | — | — | OK |
| MoE/Sparse | `latent_moe_ffn` | `T256,D256,L64,E8` | `BF16` | — | —% | 0.00 | 0.00 | 0.0891 | — | — | CPU:RuntimeError |
| MoE/Sparse | `mhc_sinkhorn` | `N512,M4,D256` | `F32` | 1.69 | 101% | 0.00 | 0.00 | 0.0223 | — | — | OK |
| MoE/Sparse | `mhc_sinkhorn` | `N512,M4,D256` | `BF16` | 12.92 | 100% | 0.00 | 0.00 | 0.0222 | — | — | OK |
| MoE/Sparse | `mhc_sinkhorn` | `N512,M4,D256` | `F16` | 13.57 | 100% | 0.00 | 0.00 | 0.0221 | — | — | OK |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `F32` | 8.58 | 100% | 3.09 | 4.00 | 0.0296 | 0.0606 | **2.05×** | OK |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `BF16` | 57.77 | 100% | 1.55 | 2.00 | 0.0244 | 0.0589 | **2.42×** | OK |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `F16` | 68.78 | 100% | 0.00 | 0.00 | 0.0179 | 0.0596 | **3.32×** | OK |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `F32` | 3.71 | 100% | 0.00 | 0.00 | 0.0067 | — | — | OK |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `BF16` | 9.40 | 100% | 0.00 | 0.00 | 0.0075 | — | — | OK |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `F16` | 9.74 | 100% | 0.00 | 0.00 | 0.0062 | — | — | OK |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `F32` | 10.36 | 100% | 0.00 | 0.00 | 0.0200 | — | — | OK |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `BF16` | 16.48 | 100% | 0.12 | 0.00 | 0.0200 | — | — | OK |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `F16` | 16.40 | 100% | 0.00 | 0.00 | 0.0201 | — | — | OK |
| Vision/SAM/DINO | `roi_align_2d` | `M64,C128,32x32->7x7` | `F32` | 20.77 | 100% | 0.00 | 2.00 | 0.0342 | — | — | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `F32` | 3.63 | 2308% | 0.00 | 0.00 | 0.1724 | 0.1804 | **1.05×** | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `BF16` | 47.24 | 392% | 0.00 | 0.00 | 0.0324 | 0.0336 | **1.04×** | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `F16` | 47.86 | 396% | 0.00 | 0.00 | 0.0324 | 0.0336 | **1.04×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `F32` | 3.18 | 1573% | 0.77 | 4.00 | 0.1945 | 0.1441 | **0.74×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `BF16` | 63.80 | 371% | 0.45 | 0.00 | 0.0372 | 0.0553 | **1.49×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `F16` | 65.09 | 360% | 0.00 | 0.00 | 0.0377 | 0.0515 | **1.37×** | OK |
| Vision/SAM/DINO | `dino_koleo_loss` | `N256,D384` | `F32` | 22.42 | 100% | 0.00 | 0.00 | 0.0439 | 0.2006 | **4.57×** | OK |
| Vision/SAM/DINO | `dino_sinkhorn` | `N256,K1024,I3` | `F32` | 30.85 | 100% | 0.00 | 0.00 | 0.1147 | 0.1964 | **1.71×** | OK |
| Video/World | `causal_conv3d` | `1x16x6x16x16,k3` | `F32` | 9.69 | 1180% | 0.00 | 0.00 | 0.0358 | 0.0647 | **1.80×** | OK |
| Video/World | `causal_conv3d` | `1x16x6x16x16,k3` | `BF16` | — | —% | 0.00 | 0.00 | 0.0441 | 0.0673 | **1.53×** | CPU:RuntimeError |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `F32` | 4.00 | 100% | 0.00 | 0.00 | 0.0140 | 0.0199 | **1.42×** | OK |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `BF16` | 9.72 | 100% | 0.00 | 0.00 | 0.0139 | 0.0200 | **1.44×** | OK |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `F16` | 10.02 | 100% | 0.00 | 0.00 | 0.0138 | 0.0192 | **1.40×** | OK |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `F32` | 4.80 | 100% | 0.00 | 0.00 | 0.0127 | — | — | OK |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `BF16` | 7.60 | 100% | 0.00 | 0.00 | 0.0132 | — | — | OK |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `F16` | 7.61 | 100% | 0.00 | 0.00 | 0.0138 | — | — | OK |
| Audio/Speech | `stft_log_mel` | `B2,L8000,M80` | `F32` | 114.73 | 100% | 0.00 | 0.00 | 0.0360 | — | — | OK |
| Audio/Speech | `rvq_quantize` | `N256,L4,C128,D64` | `F32` | 5.88 | 100% | 0.13 | 0.00 | 0.0946 | — | — | OK |
| Audio/Speech | `fsq_quantize` | `N4096,D6` | `F32` | 0.97 | 101% | 0.00 | 0.00 | 0.0061 | — | — | OK |
| Audio/Speech | `conformer_conv` | `B4,T128,D256,K15` | `F32` | 14.37 | 531% | 0.00 | 2.00 | 0.0703 | 0.1299 | **1.85×** | OK |
| Audio/Speech | `conformer_conv` | `B4,T128,D256,K15` | `BF16` | 18.26 | 623% | 0.00 | 0.00 | 0.0316 | 0.1366 | **4.32×** | OK |
| Audio/Speech | `ctc_loss_gpu` | `T100,B16,V64,L32` | `F32` | 2.60 | 100% | 0.00 | 0.00 | 0.0393 | 0.1405 | **3.58×** | OK |
| 3D/GNN/SciML | `knn_3d` | `B2,N256,M512,K16` | `F32` | 9.67 | 100% | 0.00 | 0.00 | 0.2745 | 0.1547 | **0.56×** | OK |
| 3D/GNN/SciML | `fps_3d` | `B2,N1024->M128` | `F32` | 0.61 | 102% | 0.00 | 0.00 | 0.0701 | — | — | OK |
| 3D/GNN/SciML | `ball_query_3d` | `B2,N256,M1024,K32` | `F32` | 1.05 | 101% | 0.00 | 0.00 | 0.1001 | — | — | OK |
| 3D/GNN/SciML | `gnn_scatter_add` | `E16K,D64,N2048` | `F32` | 1.63 | 101% | 0.00 | 0.00 | 0.0877 | — | — | OK |
| 3D/GNN/SciML | `gnn_seg_softmax` | `E65K,S4096` | `F32` | 0.94 | 101% | 0.00 | 0.00 | 0.0376 | — | — | OK |
| 3D/GNN/SciML | `fno2d_spectral` | `B2,C16,64x64(CPU16)` | `F32` | 2.89 | 101% | 0.00 | 0.00 | 0.1670 | 0.1932 | **1.16×** | OK |
