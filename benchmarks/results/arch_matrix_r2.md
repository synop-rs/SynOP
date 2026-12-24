# SynOP All-Architecture 5-Metric + Multi-DType Benchmark Matrix

- **Timestamp (UTC)**: `2026-12-24T10:10:58.569747+00:00`
- **GPU**: `NVIDIA GeForce RTX 5060 Ti` | **PyTorch**: `2.11.0+cu128` | **CPU**: `x86_64`
- **5 Core Metrics**: `CPU (ms)`, `CPU (%)`, `RAM Δ (MB)`, `VRAM Δ (MB)`, `GPU (ms)` (+ `PT GPU (ms)` & `Speedup`)

| Domain | Op | Shape | DType | CPU (ms) | CPU (%) | RAM Δ (MB) | VRAM Δ (MB) | GPU (ms) | PT GPU (ms) | Speedup | Status |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `F32` | 9.82 | 100% | 0.37 | 0.00 | 0.1213 | — | — | OK |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `BF16` | 13.15 | 100% | 0.00 | 0.00 | 0.2095 | — | — | OK |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `F16` | 13.22 | 100% | 0.00 | 0.00 | 0.1945 | — | — | OK |
| Seq/Delta | `gated_deltanet` | `B2,H4,S128,D64` | `F32` | 9.95 | 100% | 0.00 | 0.00 | 0.1347 | — | — | OK |
| Seq/Delta | `gated_deltanet` | `B2,H4,S128,D64` | `BF16` | 12.75 | 100% | 0.00 | 0.00 | 0.1942 | — | — | OK |
| Seq/Delta | `kimi_delta_attn` | `B2,H4,S128,D64` | `F32` | 11.89 | 100% | 0.00 | 0.00 | 0.1410 | — | — | OK |
| Seq/Delta | `kimi_delta_attn` | `B2,H4,S128,D64` | `BF16` | 14.58 | 100% | 0.00 | 0.00 | 0.2288 | — | — | OK |
| Seq/Delta | `gdla_attention` | `B2,H4,S128,Dc64` | `F32` | 5.87 | 100% | 0.00 | 0.00 | 0.0349 | — | — | OK |
| Seq/Delta | `gdla_attention` | `B2,H4,S128,Dc64` | `BF16` | 8.77 | 100% | 0.00 | 0.00 | 0.0323 | — | — | OK |
| SSM/Flex | `mamba2_ssd` | `B2,H4,S128,P64,N16` | `F32` | 1.58 | 101% | 0.00 | 0.00 | 0.0820 | — | — | OK |
| SSM/Flex | `mamba2_ssd` | `B2,H4,S128,P64,N16` | `BF16` | 3.34 | 101% | 0.00 | 0.00 | 0.0999 | — | — | OK |
| SSM/Flex | `mamba3_forward` | `B2,H4,S64,P16,N16,R2` | `F32` | 1.62 | 101% | 0.00 | 0.00 | 0.0863 | — | — | OK |
| SSM/Flex | `mamba3_forward` | `B2,H4,S64,P16,N16,R2` | `BF16` | 2.21 | 101% | 0.00 | 0.00 | 0.0918 | — | — | OK |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `F32` | 31.17 | 563% | 1.80 | 2.00 | 0.1768 | 0.1348 | **0.76×** | OK |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `BF16` | 53.81 | 375% | 0.00 | 2.00 | 0.0432 | 0.0407 | **0.94×** | OK |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `F16` | 57.21 | 361% | 0.00 | 0.00 | 0.0306 | 0.0334 | **1.09×** | OK |
| MoE/Sparse | `moe_topk_router` | `T512,E64,K8` | `F32` | 1.26 | 102% | 0.00 | 0.00 | 0.0084 | 0.0266 | **3.15×** | OK |
| MoE/Sparse | `moe_topk_router` | `T512,E64,K8` | `BF16` | 1.59 | 101% | 0.00 | 0.00 | 0.0077 | 0.0381 | **4.94×** | OK |
| MoE/Sparse | `latent_moe_ffn` | `T256,D256,L64,E8` | `F32` | 9.43 | 747% | 0.26 | 0.00 | 0.0874 | — | — | OK |
| MoE/Sparse | `latent_moe_ffn` | `T256,D256,L64,E8` | `BF16` | 12.70 | 935% | 0.00 | 0.00 | 0.0892 | — | — | OK |
| MoE/Sparse | `mhc_sinkhorn` | `N512,M4,D256` | `F32` | 1.62 | 102% | 0.00 | 0.00 | 0.0222 | — | — | OK |
| MoE/Sparse | `mhc_sinkhorn` | `N512,M4,D256` | `BF16` | 12.89 | 100% | 0.00 | 0.00 | 0.0221 | — | — | OK |
| MoE/Sparse | `mhc_sinkhorn` | `N512,M4,D256` | `F16` | 13.51 | 100% | 0.00 | 0.00 | 0.0221 | — | — | OK |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `F32` | 8.45 | 100% | 3.09 | 4.00 | 0.0291 | 0.0611 | **2.10×** | OK |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `BF16` | 57.66 | 100% | 1.26 | 2.00 | 0.0242 | 0.0593 | **2.45×** | OK |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `F16` | 69.01 | 100% | 0.00 | 0.00 | 0.0180 | 0.0588 | **3.27×** | OK |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `F32` | 3.71 | 100% | 0.00 | 0.00 | 0.0078 | — | — | OK |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `BF16` | 9.40 | 100% | 0.00 | 0.00 | 0.0076 | — | — | OK |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `F16` | 9.75 | 100% | 0.00 | 0.00 | 0.0076 | — | — | OK |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `F32` | 10.58 | 100% | 0.00 | 0.00 | 0.0202 | — | — | OK |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `BF16` | 15.91 | 100% | 0.00 | 0.00 | 0.0201 | — | — | OK |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `F16` | 16.36 | 100% | 0.00 | 0.00 | 0.0200 | — | — | OK |
| Vision/SAM/DINO | `roi_align_2d` | `M64,C128,32x32->7x7` | `F32` | 20.78 | 100% | 0.00 | 2.00 | 0.0346 | — | — | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `F32` | 3.73 | 2214% | 0.00 | 0.00 | 0.1718 | 0.1800 | **1.05×** | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `BF16` | 47.14 | 399% | 0.00 | 0.00 | 0.0325 | 0.0335 | **1.03×** | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `F16` | 47.20 | 396% | 0.00 | 0.00 | 0.0323 | 0.0336 | **1.04×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `F32` | 3.64 | 1925% | 0.52 | 4.00 | 0.1942 | 0.1441 | **0.74×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `BF16` | 62.72 | 371% | 0.52 | 0.00 | 0.0374 | 0.0523 | **1.40×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `F16` | 64.08 | 363% | 0.00 | 0.00 | 0.0376 | 0.0513 | **1.37×** | OK |
| Vision/SAM/DINO | `dino_koleo_loss` | `N256,D384` | `F32` | 4.13 | 800% | 0.00 | 0.00 | 0.0418 | 0.2015 | **4.82×** | OK |
| Vision/SAM/DINO | `dino_sinkhorn` | `N256,K1024,I3` | `F32` | 31.24 | 100% | 0.00 | 0.00 | 0.1147 | 0.1917 | **1.67×** | OK |
| Video/World | `causal_conv3d` | `1x16x6x16x16,k3` | `F32` | 14.30 | 984% | 0.00 | 0.00 | 0.0352 | 0.0629 | **1.79×** | OK |
| Video/World | `causal_conv3d` | `1x16x6x16x16,k3` | `BF16` | 12.78 | 1026% | 0.26 | 0.00 | 0.0443 | 0.0667 | **1.50×** | OK |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `F32` | 4.06 | 100% | 0.00 | 0.00 | 0.0140 | 0.0198 | **1.42×** | OK |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `BF16` | 9.66 | 100% | 0.00 | 0.00 | 0.0139 | 0.0195 | **1.40×** | OK |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `F16` | 10.05 | 100% | 0.00 | 0.00 | 0.0142 | 0.0193 | **1.35×** | OK |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `F32` | 4.84 | 100% | 0.00 | 0.00 | 0.0140 | — | — | OK |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `BF16` | 7.73 | 100% | 0.00 | 0.00 | 0.0127 | — | — | OK |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `F16` | 7.63 | 100% | 0.00 | 0.00 | 0.0139 | — | — | OK |
| Audio/Speech | `stft_log_mel` | `B2,L8000,M80` | `F32` | 25.60 | 889% | 0.00 | 0.00 | 0.0378 | — | — | OK |
| Audio/Speech | `rvq_quantize` | `N256,L4,C128,D64` | `F32` | 6.17 | 100% | 0.00 | 0.00 | 0.0943 | — | — | OK |
| Audio/Speech | `fsq_quantize` | `N4096,D6` | `F32` | 0.97 | 101% | 0.00 | 0.00 | 0.0061 | — | — | OK |
| Audio/Speech | `conformer_conv` | `B4,T128,D256,K15` | `F32` | 14.59 | 682% | 0.00 | 2.00 | 0.0699 | 0.1326 | **1.90×** | OK |
| Audio/Speech | `conformer_conv` | `B4,T128,D256,K15` | `BF16` | 18.48 | 616% | 0.00 | 0.00 | 0.0314 | 0.1362 | **4.33×** | OK |
| Audio/Speech | `ctc_loss_gpu` | `T100,B16,V64,L32` | `F32` | 2.66 | 100% | 0.00 | 0.00 | 0.0399 | 0.1389 | **3.48×** | OK |
| 3D/GNN/SciML | `knn_3d` | `B2,N256,M512,K16` | `F32` | 9.80 | 100% | 0.00 | 0.00 | 0.0127 | 0.1599 | **12.58×** | OK |
| 3D/GNN/SciML | `fps_3d` | `B2,N1024->M128` | `F32` | 0.70 | 101% | 0.00 | 0.00 | 0.0704 | — | — | OK |
| 3D/GNN/SciML | `ball_query_3d` | `B2,N256,M1024,K32` | `F32` | 1.06 | 101% | 0.00 | 0.00 | 0.1000 | — | — | OK |
| 3D/GNN/SciML | `gnn_scatter_add` | `E16K,D64,N2048` | `F32` | 1.66 | 101% | 0.00 | 0.00 | 0.0888 | — | — | OK |
| 3D/GNN/SciML | `gnn_seg_softmax` | `E65K,S4096` | `F32` | 0.95 | 101% | 0.00 | 0.00 | 0.0381 | — | — | OK |
| 3D/GNN/SciML | `fno2d_spectral` | `B2,C16,64x64(CPU16)` | `F32` | 3.15 | 100% | 0.00 | 0.00 | 0.1351 | 0.1927 | **1.43×** | OK |
