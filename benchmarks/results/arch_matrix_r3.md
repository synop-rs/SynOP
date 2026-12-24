# SynOP All-Architecture 5-Metric + Multi-DType Benchmark Matrix

- **Timestamp (UTC)**: `2026-12-24T10:16:05.281242+00:00`
- **GPU**: `NVIDIA GeForce RTX 5060 Ti` | **PyTorch**: `2.11.0+cu128` | **CPU**: `x86_64`
- **5 Core Metrics**: `CPU (ms)`, `CPU (%)`, `RAM Δ (MB)`, `VRAM Δ (MB)`, `GPU (ms)` (+ `PT GPU (ms)` & `Speedup`)

| Domain | Op | Shape | DType | CPU (ms) | CPU (%) | RAM Δ (MB) | VRAM Δ (MB) | GPU (ms) | PT GPU (ms) | Speedup | Status |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `F32` | 11.03 | 100% | 0.14 | 0.00 | 0.1215 | — | — | OK |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `BF16` | 16.57 | 100% | 0.00 | 0.00 | 0.2095 | — | — | OK |
| Seq/Delta | `gla` | `B2,H4,S128,D64` | `F16` | 14.35 | 100% | 0.00 | 0.00 | 0.1948 | — | — | OK |
| Seq/Delta | `gated_deltanet` | `B2,H4,S128,D64` | `F32` | 10.94 | 100% | 0.00 | 0.00 | 0.1347 | — | — | OK |
| Seq/Delta | `gated_deltanet` | `B2,H4,S128,D64` | `BF16` | 13.81 | 100% | 0.00 | 0.00 | 0.1942 | — | — | OK |
| Seq/Delta | `kimi_delta_attn` | `B2,H4,S128,D64` | `F32` | 12.43 | 100% | 0.00 | 0.00 | 0.1410 | — | — | OK |
| Seq/Delta | `kimi_delta_attn` | `B2,H4,S128,D64` | `BF16` | 15.85 | 100% | 0.00 | 0.00 | 0.2290 | — | — | OK |
| Seq/Delta | `gdla_attention` | `B2,H4,S128,Dc64` | `F32` | 5.81 | 100% | 0.00 | 0.00 | 0.0354 | — | — | OK |
| Seq/Delta | `gdla_attention` | `B2,H4,S128,Dc64` | `BF16` | 8.80 | 100% | 0.00 | 0.00 | 0.0328 | — | — | OK |
| SSM/Flex | `mamba2_ssd` | `B2,H4,S128,P64,N16` | `F32` | 1.58 | 101% | 0.09 | 0.00 | 0.0819 | — | — | OK |
| SSM/Flex | `mamba2_ssd` | `B2,H4,S128,P64,N16` | `BF16` | 3.32 | 100% | 0.00 | 0.00 | 0.0999 | — | — | OK |
| SSM/Flex | `mamba3_forward` | `B2,H4,S64,P16,N16,R2` | `F32` | 1.39 | 101% | 0.00 | 0.00 | 0.0863 | — | — | OK |
| SSM/Flex | `mamba3_forward` | `B2,H4,S64,P16,N16,R2` | `BF16` | 2.00 | 101% | 0.00 | 0.00 | 0.0917 | — | — | OK |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `F32` | 34.24 | 519% | 1.80 | 2.00 | 0.1946 | 0.1327 | **0.68×** | OK |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `BF16` | 51.96 | 373% | 0.00 | 2.00 | 0.0430 | 0.0415 | **0.96×** | OK |
| SSM/Flex | `flex_attention` | `B2,H8,S512,D64` | `F16` | 61.06 | 344% | 0.00 | 0.00 | 0.0306 | 0.0335 | **1.09×** | OK |
| MoE/Sparse | `moe_topk_router` | `T512,E64,K8` | `F32` | 1.26 | 101% | 0.00 | 0.00 | 0.0096 | 0.0266 | **2.78×** | OK |
| MoE/Sparse | `moe_topk_router` | `T512,E64,K8` | `BF16` | 1.61 | 101% | 0.00 | 0.00 | 0.0077 | 0.0396 | **5.16×** | OK |
| MoE/Sparse | `latent_moe_ffn` | `T256,D256,L64,E8` | `F32` | 8.16 | 988% | 0.00 | 0.00 | 0.0915 | — | — | OK |
| MoE/Sparse | `latent_moe_ffn` | `T256,D256,L64,E8` | `BF16` | 12.37 | 1029% | 0.00 | 0.00 | 0.0896 | — | — | OK |
| MoE/Sparse | `mhc_sinkhorn` | `N512,M4,D256` | `F32` | 1.66 | 101% | 0.00 | 0.00 | 0.0223 | — | — | OK |
| MoE/Sparse | `mhc_sinkhorn` | `N512,M4,D256` | `BF16` | 12.91 | 100% | 0.00 | 0.00 | 0.0222 | — | — | OK |
| MoE/Sparse | `mhc_sinkhorn` | `N512,M4,D256` | `F16` | 13.62 | 100% | 0.00 | 0.00 | 0.0221 | — | — | OK |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `F32` | 8.66 | 100% | 3.09 | 4.00 | 0.0285 | 0.0619 | **2.17×** | OK |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `BF16` | 57.76 | 100% | 1.55 | 2.00 | 0.0245 | 0.0594 | **2.43×** | OK |
| Vision/SAM/DINO | `adaln_zero` | `N1024,D768` | `F16` | 68.71 | 100% | 0.00 | 0.00 | 0.0181 | 0.0595 | **3.28×** | OK |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `F32` | 3.80 | 100% | 0.00 | 0.00 | 0.0077 | — | — | OK |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `BF16` | 9.40 | 100% | 0.00 | 0.00 | 0.0078 | — | — | OK |
| Vision/SAM/DINO | `mrope_3d` | `B2,H8,S256,D64` | `F16` | 9.73 | 100% | 0.00 | 0.00 | 0.0062 | — | — | OK |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `F32` | 10.34 | 100% | 0.00 | 0.00 | 0.0202 | — | — | OK |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `BF16` | 17.30 | 100% | 0.00 | 0.00 | 0.0199 | — | — | OK |
| Vision/SAM/DINO | `natten_2d` | `B1,H8,16x16,D64,K5` | `F16` | 16.35 | 100% | 0.00 | 0.00 | 0.0201 | — | — | OK |
| Vision/SAM/DINO | `roi_align_2d` | `M64,C128,32x32->7x7` | `F32` | 21.00 | 100% | 0.00 | 2.00 | 0.0340 | — | — | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `F32` | 2.43 | 2296% | 0.00 | 0.00 | 0.1720 | 0.1801 | **1.05×** | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `BF16` | 46.44 | 375% | 0.00 | 0.00 | 0.0323 | 0.0335 | **1.03×** | OK |
| Vision/SAM/DINO | `sam_memory_attn` | `B2,H8,Sq256,Sm1024,D64` | `F16` | 46.37 | 358% | 0.00 | 0.00 | 0.0324 | 0.0336 | **1.04×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `F32` | 2.78 | 1485% | 1.00 | 4.00 | 0.1124 | 0.1442 | **1.28×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `BF16` | 63.37 | 365% | 1.07 | 0.00 | 0.0372 | 0.0530 | **1.42×** | OK |
| Vision/SAM/DINO | `sam_two_way_attn` | `B2,H8,Sp32,Si1024,D64` | `F16` | 64.91 | 347% | 0.00 | 0.00 | 0.0373 | 0.0515 | **1.38×** | OK |
| Vision/SAM/DINO | `dino_koleo_loss` | `N256,D384` | `F32` | 4.46 | 747% | 0.00 | 0.00 | 0.0417 | 0.1968 | **4.71×** | OK |
| Vision/SAM/DINO | `dino_sinkhorn` | `N256,K1024,I3` | `F32` | 30.84 | 100% | 0.00 | 0.00 | 0.1145 | 0.1937 | **1.69×** | OK |
| Video/World | `causal_conv3d` | `1x16x6x16x16,k3` | `F32` | 8.57 | 1218% | 0.00 | 0.00 | 0.0353 | 0.0615 | **1.74×** | OK |
| Video/World | `causal_conv3d` | `1x16x6x16x16,k3` | `BF16` | 9.57 | 1132% | 0.26 | 0.00 | 0.0441 | 0.0671 | **1.52×** | OK |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `F32` | 3.99 | 100% | 0.00 | 0.00 | 0.0140 | 0.0200 | **1.42×** | OK |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `BF16` | 9.65 | 100% | 0.00 | 0.00 | 0.0138 | 0.0194 | **1.41×** | OK |
| Video/World | `patchify_3d` | `2x16x8x32x32,p2` | `F16` | 10.02 | 100% | 0.00 | 0.00 | 0.0138 | 0.0194 | **1.40×** | OK |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `F32` | 4.82 | 100% | 0.00 | 0.00 | 0.0125 | — | — | OK |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `BF16` | 7.58 | 100% | 0.00 | 0.00 | 0.0130 | — | — | OK |
| Video/World | `video_sta_3d` | `1x4x4x8x8,D64,w3` | `F16` | 7.56 | 100% | 0.00 | 0.00 | 0.0138 | — | — | OK |
| Audio/Speech | `stft_log_mel` | `B2,L8000,M80` | `F32` | 25.43 | 893% | 0.00 | 0.00 | 0.0382 | — | — | OK |
| Audio/Speech | `rvq_quantize` | `N256,L4,C128,D64` | `F32` | 5.77 | 101% | 0.00 | 0.00 | 0.0943 | — | — | OK |
| Audio/Speech | `fsq_quantize` | `N4096,D6` | `F32` | 0.96 | 101% | 0.00 | 0.00 | 0.0066 | — | — | OK |
| Audio/Speech | `conformer_conv` | `B4,T128,D256,K15` | `F32` | 14.09 | 724% | 0.00 | 2.00 | 0.0694 | 0.1316 | **1.90×** | OK |
| Audio/Speech | `conformer_conv` | `B4,T128,D256,K15` | `BF16` | 17.85 | 644% | 0.00 | 0.00 | 0.0313 | 0.1358 | **4.34×** | OK |
| Audio/Speech | `ctc_loss_gpu` | `T100,B16,V64,L32` | `F32` | 2.61 | 100% | 0.00 | 0.00 | 0.0396 | 0.1387 | **3.51×** | OK |
| 3D/GNN/SciML | `knn_3d` | `B2,N256,M512,K16` | `F32` | 9.67 | 100% | 0.00 | 0.00 | 0.0127 | 0.1543 | **12.13×** | OK |
| 3D/GNN/SciML | `fps_3d` | `B2,N1024->M128` | `F32` | 0.70 | 101% | 0.00 | 0.00 | 0.0699 | — | — | OK |
| 3D/GNN/SciML | `ball_query_3d` | `B2,N256,M1024,K32` | `F32` | 1.07 | 101% | 0.00 | 0.00 | 0.1001 | — | — | OK |
| 3D/GNN/SciML | `gnn_scatter_add` | `E16K,D64,N2048` | `F32` | 1.69 | 101% | 0.00 | 0.00 | 0.0884 | — | — | OK |
| 3D/GNN/SciML | `gnn_seg_softmax` | `E65K,S4096` | `F32` | 0.95 | 101% | 0.00 | 0.00 | 0.0370 | — | — | OK |
| 3D/GNN/SciML | `fno2d_spectral` | `B2,C16,64x64(CPU16)` | `F32` | 2.87 | 100% | 0.00 | 0.00 | 0.1353 | 0.1931 | **1.43×** | OK |
