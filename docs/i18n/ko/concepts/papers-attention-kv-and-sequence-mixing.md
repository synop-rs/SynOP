# 연구 논문-구현 객체 레퍼런스 백과 — 제1권: 어텐션, 시퀀스 믹싱, 장기 문맥 KV 압축 및 희소·양자화 연산

:::tldr
- **범위** | **검증된 66편의 연구 논문 및 공식 기술 릴리스**를 Layer 1(`synop-compute`), Layer 3(`synop-nn`), Layer 5(`synop-serve`), 서빙 런타임(`SynOP-Serve`) 전반의 **250개 구현 Rust 심볼**(`struct`, `enum`, `trait`, `const`, `type`, `fn`)에 1:1로 대응시키는 공식 아키텍처 백과사전입니다.
- **아키텍처 축** | 현대 시퀀스 연산의 8대 기둥을 모두 다룹니다: (1) IO-인식 FlashAttention 및 프로그래머블 어텐션 커널, (2) GQA/MLA 투영, RoPE/YaRN/M-RoPE/ALiBi 및 RMSNorm/SwiGLU 기반 연산, (3) 네이티브 블록 희소·양자화·멀티모달 프론티어 어텐션, (4) PagedAttention, RadixAttention, StreamingLLM, SnapKV, FastKV, DuoAttention, Quest 및 TurboQuant/QJL KV 시스템, (5) 선형 어텐션, SSM, 델타-규칙 RNN 및 TTT/Titans 고속 가중치 메모리, (6) Hyper-Connections, Birkhoff 다양체 mHC, AttnRes, Engram 및 H-Net 동적 청킹, (7) 조합형 6-SPI Mixture-of-Experts, (8) 비전·공간 및 `SE(3)`-불변 3D 기하 어텐션.
- **무의존성 실행 계약** | 모든 객체는 논문의 수식을 외부 크레이트 의존성이 없는 순수 Rust + NVRTC CUDA 커널 + C-ABI `dlopen` 포팅 SPI로 직접 매핑하며, 엄격한 수치 불변식과 CPU/GPU 백엔드 간 동등성을 유지합니다.
:::

---

## 아키텍처 계보도: 연구 논문에서 SynOP 계층으로

```mermaid
flowchart LR
    subgraph PAPERS["연구 논문 계보 (검증된 66편)"]
        P_FA["IO-인식 Softmax: FA1 / FA2 / FA3 / FA4 / FlashDecoding / FlashInfer / FlexAttn"]:::copper
        P_PROJ["투영 및 위치 인코딩: GQA / MLA / SWA / RoPE / YaRN / M-RoPE / ALiBi / RMSNorm / SwiGLU"]:::copper
        P_SPARSE["희소 및 양자화 어텐션: MSA2 / NSA / DSA / SageAttn1-2 / Radial / SVG2"]:::copper
        P_KV["서빙 KV 및 압축: PagedAttn / RadixAttn / StreamingLLM / SnapKV / FastKV / DuoAttn / Quest / QJL / TurboQuant"]:::copper
        P_REC["O(1) 순환 및 고속 가중치: LinearAttn / RetNet / GLA / Mamba1-2 / DeltaNet / GDN / DeltaProduct / KDA / Lightning / RWKV7 / TTT / Titans"]:::copper
        P_RES["잔차 고속도로 및 메모리: HyperConn / mHC / Raon-mHC / AttnRes / Engram / H-Net"]:::copper
        P_MOE["희소 MoE: Switch / ST-MoE / MegaBlocks / Mixtral / DeepSeekMoE / AuxLossFree / LatentMoE"]:::copper
        P_DOM["공간 및 3D 기하: AxialAttn / MSDeformAttn / Swin / AlphaFold2 IPA & Triangle"]:::copper
    end

    subgraph L1["Layer 1: synop-compute (CPU + 융합 CUDA NVRTC 커널)"]
        C_FA["flash_attn_port: FlashAttnTileConfig / flash_attn_dispatch / ExternalFlashAttnPort / flash_attn_varlen / cascade_merge_lse / flex_attention_fwd"]:::teal
        C_KV["turboquant & kv_compress_ops: turboquant_paged_attention_splitk / select_obs_window_indices / compute_head_retrieval_scores / quest_block_sparse_scores"]:::teal
        C_FRONT["frontier_ops & multimodal_frontier_ops: msa2_* / radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn / mhc_branch_mix_fwd / engram_multihead_lookup_fwd / moe_topk_permute_fwd"]:::teal
        C_HYB["hybrid_ops & specialized_ops: linear_attention_recurrence / gated_deltanet_recurrence / gated_deltaproduct_recurrence / causal_conv1d_silu / partial_mrope / ssm_scan / ttt_linear_inner_step / mamba1_s6_fwd / mamba2_ssd_fwd"]:::teal
    end

    subgraph L3["Layer 3: synop-nn (조합형 모듈 및 개방형 SPI)"]
        N_ATTN["universal_attn & sparse_attn: UniversalAttention / AttentionProjectionKind / SparseAttentionBlock / KvSequenceCompressor"]:::copper
        N_MIX["linear_attn & specialized & scientific: SequenceMixer / LinearAttention (8종) / HybridSequenceBlock / SsmBlock / TttLinearBlock"]:::copper
        N_RES["connections & engram & hnet: ResidualConnection / BirkhoffProjector / ManifoldHyperConnection / AttentionResidualConnection / EngramMemoryBlock / HNetBlock"]:::copper
        N_MOE["moe & spatial_attn & bio_attn: UniversalMoeBlock / UniversalMoeRouter / AxialAttention / MultiScaleDeformableAttention / SwinWindowAttention / InvariantPointAttention / TriangleAttention"]:::copper
    end

    subgraph L5["Layer 5: synop-serve & SynOP-Serve (프로덕션 서빙 런타임)"]
        S_KV["core/kv & core/prefix_radix: PagedKvPool / KvCacheManager / KvBlockQuantDesc / PageLeaseGuard / PrefixRadixCache / RadixEdgeKey"]:::teal
        S_COMP["exec/composable_kv & offload_kv: ComposableKvCache / DuoSplitRuntime / MlaLatentKvCache / RecurrentStatePool / PagedStatePool / OffloadedSparseKvPrefetcher"]:::teal
        S_MOD["SynOP-Serve/models: YarnScalingConfig / LightningLinearLayer / PureRecurrentVariant"]:::teal
    end

    P_FA --> C_FA
    P_PROJ --> C_FA & N_ATTN & S_MOD
    P_SPARSE --> C_FRONT & N_ATTN & S_COMP
    P_KV --> C_KV & S_KV & S_COMP
    P_REC --> C_HYB & N_MIX & S_COMP & S_MOD
    P_RES --> C_FRONT & N_RES
    P_MOE --> C_FRONT & N_MOE
    P_DOM --> N_MOE
    C_FA --> N_ATTN & S_COMP
    C_KV --> S_COMP
    C_FRONT --> N_ATTN & N_RES & N_MOE
    C_HYB --> N_MIX & S_MOD
    N_ATTN --> S_COMP
    N_MIX --> S_COMP
```

---

## 논문-구현 객체 빠른 참조 마스터 색인

| 섹션 | 논문 / 기술 보고서 (검증된 식별자) | 주요 크레이트 및 소스 파일 |
| :--- | :--- | :--- |
| **1. 하드웨어-IO Softmax 및 프로그래머블 어텐션** | FlashAttention (`2205.14135`), FlashAttention-2 (`2307.08691`), FlashAttention-3 (`2407.08608`), FlashAttention-4 (`2603.05451`), Flash-Decoding (2023 블로그), FlashInfer (`2501.01005`), FlexAttention (`2412.05496`) | `synop-compute/src/flash_attn_port/{mod.rs,port.rs,dispatch.rs}`, `serving_attn.rs`, `ops.rs` |
| **2. 투영, 위치 인코딩 및 트랜스포머 기반** | GQA (`2305.13245`), DeepSeek-V2 MLA (`2405.04434`), DeepSeek-V3 (`2412.19437`), Mistral 7B SWA (`2310.06825`), Gemma 2 (`2408.00118`), RoFormer/RoPE (`2104.09864`), YaRN (`2309.00071`), Qwen2-VL M-RoPE (`2409.12191`), ALiBi (`2108.12409`), RMSNorm (`1910.07467`), SwiGLU (`2002.05202`) | `synop-nn/src/universal_attn/{mod.rs,config.rs,forward.rs}`, `layers.rs`, `synop-compute/src/{ops.rs,hybrid_ops.rs,kv_compress_ops.rs}`, `synop-serve/src/exec/composable_kv/mla_cache.rs`, `SynOP-Serve/src/models/deepseek_mla.rs` |
| **3. 프론티어 희소·양자화·비디오 어텐션** | MSA (`2606.13392`), MSA2 (`2612.07395`), NSA (`2502.11089`), DeepSeek-V3.2 DSA (`2512.02556`), SageAttention (`2410.02367`), SageAttention2 (`2411.10958`), Radial Attention (`2506.19852`), SVG2 (`2505.18875`) | `synop-compute/src/{frontier_ops.rs,multimodal_frontier_ops.rs,ops.rs}`, `synop-nn/src/sparse_attn.rs`, `synop-serve/src/offload_kv.rs` |
| **4. 서빙 KV 메모리, 프리픽스 트리, 프루닝 및 TurboQuant** | PagedAttention (`2309.06180`), SGLang/RadixAttention (`2312.07104`), StreamingLLM (`2309.17453`), SnapKV (`2404.14469`), FastKV (`2502.01068`), DuoAttention (`2410.10819`), Quest (`2406.10774`), QJL (`2406.03482`), TurboQuant (`2504.19874`) | `synop-serve/src/core/{kv/*,prefix_radix.rs}`, `synop-serve/src/exec/composable_kv/*`, `synop-compute/src/{turboquant.rs,kv_compress_ops.rs,serving_attn.rs}` |
| **5. 선형 어텐션, SSM, 델타-규칙 RNN 및 TTT/Titans** | Linear Attention (`2006.16236`), RetNet (`2307.08621`), GLA (`2312.06635`), Mamba (`2312.00752`), Mamba-2 SSD (`2405.21060`), DeltaNet (`2406.06484`), Gated DeltaNet (`2412.06464`), DeltaProduct (`2502.10297`), Kimi Linear/KDA (`2510.26692`), MiniMax-01 Lightning (`2501.08313`), RWKV (`2305.13048`), RWKV-7 (`2503.14456`), TTT (`2407.04620`), Titans (`2501.00663`) | `synop-nn/src/{linear_attn/*,specialized.rs,scientific.rs}`, `synop-compute/src/{specialized_ops.rs,hybrid_ops.rs,ops.rs,special_domain_ops/scan_ttt.rs}`, `synop-serve/src/{core/state_and_online.rs,exec/composable_kv/recurrent_pool.rs}`, `SynOP-Serve/src/models/{hybrid_sequence.rs,pure_recurrent.rs}` |
| **6. 잔차 고속도로, 조건부 메모리 및 동적 청킹** | Hyper-Connections (`2409.19606`), mHC (`2512.24880`), KRAFTON Raon-mHC (공식 릴리스), Attention Residuals (`2603.15031`), Engram (`2601.07372`), H-Net (`2507.07955`) | `synop-nn/src/{connections.rs,engram.rs,hnet.rs}`, `synop-compute/src/frontier_ops.rs` |
| **7. 조합형 희소 Mixture-of-Experts (MoE)** | Switch Transformers (`2101.03961`), ST-MoE (`2202.08906`), MegaBlocks (`2211.15841`), Mixtral (`2401.04088`), DeepSeekMoE (`2401.06066`), Aux-Loss-Free Balancing (`2408.15664`), LatentMoE (`2601.18089`) | `synop-nn/src/moe/{mod.rs,router.rs,block.rs}`, `synop-compute/src/{frontier_ops.rs,ops.rs}` |
| **8. 공간 비전 및 3D 기하 어텐션** | Axial Attention (`1912.12180`), Deformable DETR (`2010.04159`), Swin Transformer (`2103.14030`), AlphaFold2 (`Nature 596:583-589`) | `synop-nn/src/{spatial_attn.rs,bio_attn.rs}` |

---

## 섹션 1: 하드웨어-IO 정확 Softmax 어텐션 및 프로그래머블 커널

### 1.1 FlashAttention 세대별 진화 (FA1, FA2, FA3, FA4) 및 외부 포팅 SPI

#### 논문 인용
- **FlashAttention**: Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"*. NeurIPS 2022. [`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135)
- **FlashAttention-2**: Tri Dao. *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"*. ICLR 2024. [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)
- **FlashAttention-3**: Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"*. NeurIPS 2024. [`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)
- **FlashAttention-4**: Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao. *"FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling"*. 2026. [`arXiv:2603.05451`](https://arxiv.org/abs/2603.05451)

#### 핵심 통찰 및 수학적 정식화
표준 스케일드 닷-프로덕트 어텐션은 $S = \tau Q K^\top \in \mathbb{R}^{N \times N}$과 $P = \text{softmax}(S)$를 GPU 외부 메모리인 HBM에 구체화(materialize)하여 $\Theta(N^2)$의 메모리 트래픽을 유발합니다. FlashAttention 계열은 $Q$를 행 크기 $B_r$ 블록으로, $(K, V)$를 열 크기 $B_c$ 블록으로 분할해 칩 내부 SRAM에 상주시키며 블록 $j = 1, \dots, T_c$에 걸쳐 오차 없는 **온라인 소프트맥스(online softmax)**를 누적합니다:

$$m_i^{(j)} = \max\left(m_i^{(j-1)},\ \tilde{m}_{ij}\right), \qquad \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}}\ell_i^{(j-1)} + \sum_{k \in B_j} e^{S_{ik} - m_i^{(j)}}$$

$$O_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) O_i^{(j-1)} + \tilde{P}_{ij} V_j, \qquad O_i = \operatorname{diag}(\ell_i^{(T_c)})^{-1} O_i^{(T_c)}, \qquad \text{LSE}_i = m_i^{(T_c)} + \ln \ell_i^{(T_c)}$$

- **FA1 → FA2**: 출력의 $\ell_i$ 나눗셈을 루프 에필로그로 지연시키고, 루프 중첩 순서를 바꿔 CTA 단위로 쿼리 블록 $Q$를 병렬화하며, 워프 분할을 $K$ 대신 $Q$ 축으로 수행해 워프 간 공유 메모리(SMEM) 리덕션을 제거합니다.
- **FA3 (Hopper SM90a)**: 생산자-소비자 워프 특화(warp specialization)를 도입해 TMA 비동기 대용량 복사와 4세대 비동기 `wgmma.mma_async` 명령을 중첩 실행하고, 소프트맥스/GEMM 교차 파이프라이닝 및 FP8 비간섭 블록 양자화를 적용합니다.
- **FA4 (Blackwell SM100a/SM103a)**: 텐서 연산 처리량이 2배 증가하는 동안 SRAM/SFU 처리량이 정체되는 비대칭 하드웨어 확장에 대응하기 위해, 누산기를 전용 온칩 **Tensor Memory(`TMEM`)**에 상주시키고 단일 스레드 5세대 `tcgen05.mma` 명령과 제로-셔플 온라인 소프트맥스로 구동합니다.

#### SynOP 구현 객체 (`synop-compute/src/flash_attn_port/`)
- **`FLASH_ATTN_TILED_CUDA_SRC`** (`crates/synop-compute/src/flash_attn_port/cuda_src.rs`, `mod.rs`에서 재수출): SM 아키텍처별 타일링 커널(`synop_fa1_tiled_smem_fwd`, `synop_fa2_warp_mma_smem_fwd`, `synop_fa2_sm120_blockscaled_fwd`, `synop_fa3_hopper_async_fwd`, `synop_fa3_hopper_tc_bf16_fwd`, `synop_fa3_hopper_tc_bf16_native_fwd`, `synop_fa4_blackwell_sm100_fwd`, `synop_fa4_blackwell_tc_bf16_fwd`, `synop_fa4_blackwell_tc_bf16_native_fwd`)을 내장한 무의존성 CUDA NVRTC 소스입니다.
- **`FlashAttnTileConfig`** (`crates/synop-compute/src/flash_attn_port/port.rs`): 복사 가능한 하드웨어 타일·파이프라인 기술자(`version`, `br`, `bc`, `num_warps`, `pipeline_stages`, `use_cp_async`, `use_tma`, `use_wgmma`, `use_tcgen05_tmem`, `use_sm120_block_scaled_mma`, `recommended_kv_fp8`, `recommended_kv_nvfp4`, `splitk_min_ctx`, `cuda_kernel_entry`)입니다. `const fn for_profile`과 `const fn for_version`이 `GpuArchProfile`을 ISA에 안전한 정확한 타일 기하 구조로 매핑합니다:
  - `Fa4BlackwellTcgen05Tmem`: `br=128, bc=128, num_warps=8, pipeline_stages=4`, `use_tcgen05_tmem=true`, `use_wgmma=false` (SM100/103 ISA 격리 강제), FP8 및 NVFP4 KV 활성화.
  - `Fa3HopperWgmmaTma`: `br=128, bc=64, num_warps=8, pipeline_stages=3`, `use_wgmma=true` (Hopper SM90 전용), `use_tma=true`, FP8 KV 활성화.
  - `Fa2Sm120BlockScaled`: `br=64, bc=64, num_warps=4, pipeline_stages=2`, `use_sm120_block_scaled_mma=true`, `use_wgmma=false`, `use_tcgen05_tmem=false` (소비자용 Blackwell SM120에는 Hopper `wgmma`와 데이터센터 `tcgen05`/TMEM이 없음).
  - `Fa2WarpMma`: `br=64`, Ampere SM80(`CudaAmpereDcSm80`)에서는 `bc=64`, Ada/Turing에서는 `bc=32`, `num_warps=4, pipeline_stages=2`.
  - `Fa1Tiled`: `br=32, bc=32, num_warps=4, pipeline_stages=1`.
  - `SdpaFallback`: `br=16, bc=16, num_warps=1, pipeline_stages=1`.
- **`FlashAttnCallDesc<'a>`** (`crates/synop-compute/src/flash_attn_port/port.rs`): 연속 `[B, H, S, D]` 텐서에 대한 통합 순전파 호출 기술자(`q`, `k`, `v`, `is_causal`, `scale`, `sliding_window: Option<usize>`, `logit_softcap: Option<f32>`, `requested_version: Option<FlashAttentionVersion>`)입니다.
- **`FlashAttnExecReceipt`** (`crates/synop-compute/src/flash_attn_port/port.rs`): 매 호출마다 반환되는 실행 텔레메트리 영수증(`backend_name`, `version`, `arch_family`, `sm_arch`, `used_external_port`)입니다.
- **`ExternalFlashAttnPort`** (`crates/synop-compute/src/flash_attn_port/port.rs`): `const _: Option<&dyn ExternalFlashAttnPort> = None`으로 컴파일 타임에 검증되는 dyn-호환(`Send + Sync`) SPI입니다. `port_name`, `supported_version`, `supports_profile`, `forward_sdpa -> (DenseTensor, DenseTensor)`를 통해 서드파티 FA2/FA3/FA4, FlashInfer, cuDNN SDPA, ROCm CK, Metal 어텐션 플러그인을 연결합니다.
- **`ExternalFlashAttnCFn`** (`crates/synop-compute/src/flash_attn_port/port.rs`): 심볼 `synop_ext_flash_attn_fwd_v1`의 표준 C-ABI 함수 포인터 시그니처로 `(stream_ptr, q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale, softcap, fa_version) -> i32`를 받습니다.
- **`DynamicLibFlashAttnPort`** (`crates/synop-compute/src/flash_attn_port/port.rs`): `synop-hal::pal`의 `Arc<DynamicLib>`을 감싸는 무크레이트 `dlopen` 어댑터(`load_c_abi(path, name, version, min_sm, max_sm)`)입니다. 활성 `CudaStream`에서 C-ABI 심볼을 호출하기 전에 `[min_sm..=max_sm]` 범위와 ISA 호환성을 검증합니다.
- **`FlashAttnBackendRegistry`** (`crates/synop-compute/src/flash_attn_port/port.rs`): 프로세스 전역 `OnceLock<RwLock<Vec<Arc<dyn ExternalFlashAttnPort>>>>` 레지스트리로 `global()`, `register()`(최우선 디스패치 순위로 전방 삽입), `unregister()`, `find_matching()`을 제공합니다.
- **`resolve_flash_attention_version`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): 엄격한 ISA 안전장치를 적용하여 SM100/SM120에서의 `Fa3HopperWgmmaTma` 요청이나 SM120에서의 `Fa4BlackwellTcgen05Tmem` 요청을 `ComputeError::InvalidArgument`로 차단하며, 미지정 시 `profile.preferred_fa`를 기본 선택합니다.
- **`flash_attn_dispatch`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): 최상위 Layer 1 디스패처입니다. 먼저 `FlashAttnBackendRegistry`를 확인하고, `1 <= head_dim <= 128`인 네이티브 BF16 입력은 자동으로 Hopper WGMMA(`flash_attn_fa3_hopper_wgmma_bf16`) 또는 Blackwell `tcgen05`(`flash_attn_fa4_blackwell_tcgen05_bf16`)로 라우팅합니다. 그 외에는 정확한 핑퐁 SMEM 크기(FA3/FA4 8-워프 CTA 기준 `4 * bc_tile * head_dim * 4`)로 SM 튜닝 NVRTC 커널을 실행하거나, GQA·`s_k - s_q` 인과 시프트·슬라이딩 윈도우·소프트캡을 모두 지원하는 정확 CPU 온라인 소프트맥스 참조(`cpu_flash_attn_exact`)를 실행합니다.
- **`flash_attn_fa3_hopper_wgmma_bf16`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Hopper SM90a(`compute_90a`) 4세대 텐서 코어 직접 진입점으로, 2개 워프-그룹(`256` 스레드, `Br=128, Bc=64`)에서 `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16`을 실행하며 BF16 입출력 시 `synop_fa3_hopper_tc_bf16_native_fwd`, FP32 입출력 시 `synop_fa3_hopper_tc_bf16_fwd`를 선택합니다.
- **`flash_attn_fa4_blackwell_tcgen05_bf16`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Blackwell SM100a/SM103a(`compute_100a`) 5세대 텐서 코어 직접 진입점으로, 4개 워프(`128` 스레드 = 128 TMEM 행, `Br=128, Bc=64`)에서 `tcgen05.mma.cta_group::1.kind::f16`과 `tcgen05.alloc`/`ld`/`st`/`dealloc`을 실행하며 $\le 80\text{ KiB}$ SMEM 및 제로-셔플 온라인 소프트맥스를 유지합니다.
- **`sdpa`, `sdpa_cached`, `sdpa_bwd`** (`crates/synop-compute/src/ops.rs`): 자동미분 `Tape`이 사용하는 범용 Layer 1 스케일드 닷-프로덕트 어텐션 순전파(`(out, lse)` 반환), KV-캐시 순전파, 그리고 정확 재계산 역전파입니다.

---

### 1.2 Flash-Decoding Split-K, FlashInfer Cascade LSE 및 가변 길이 Ragged 어텐션

#### 논문 인용
- **Flash-Decoding**: Tri Dao, Daniel Haziza, Francisco Massa, Grigory Sizov. *"Flash-Decoding for long-context inference"*. PyTorch & Stanford CRFM Technical Blog, October 2023. [`pytorch.org/blog/flash-decoding/`](https://pytorch.org/blog/flash-decoding/) · [`crfm.stanford.edu/2023/10/12/flashdecoding.html`](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
- **FlashInfer**: Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze. *"FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving"*. 2025. [`arXiv:2501.01005`](https://arxiv.org/abs/2501.01005)

#### 핵심 통찰 및 수학적 정식화
자기회귀 디코딩($S_q = 1$, 작은 배치 $B$) 중에는 $(B, H)$ 축으로만 병렬화할 경우 최신 GPU의 SM 활용률이 급격히 떨어집니다. **Flash-Decoding**은 KV 시퀀스를 $P$개 파티션(`num_splits`)으로 분할해 여러 SM에서 부분 출력 $(O^{(p)}, \text{LSE}^{(p)})$을 병렬 계산한 뒤 정확한 **Log-Sum-Exp 리덕션**으로 병합합니다. **FlashInfer**는 이 대수를 **Cascade / 공유 프리픽스 어텐션**과 **가변 길이 패킹(`cu_seqlens`)**으로 일반화하여, 공유 프리픽스 단계 $(O_1, L_1)$와 요청별 접미사 단계 $(O_2, L_2)$를 단일 패스 전체 어텐션과 수학적으로 동일하게 결합합니다:

$$L_{\text{merged}} = \max(L_1, L_2) + \ln\!\left(e^{L_1 - \max(L_1, L_2)} + e^{L_2 - \max(L_1, L_2)}\right)$$

$$O_{\text{merged}} = e^{L_1 - L_{\text{merged}}} O_1 + e^{L_2 - L_{\text{merged}}} O_2$$

#### SynOP 구현 객체 (`synop-compute/src/serving_attn.rs`)
- **`VarlenFlashAttnParams`**: `causal(head_dim)` 및 `bidirectional(head_dim)` 생성자를 제공하는 복사 가능 설정 구조체(`scale`, `is_causal`, `sliding_window: Option<usize>`, `logit_softcap: Option<f32>`)입니다.
- **`flash_attn_varlen`**: `cu_seqlens_q[B+1]`과 `cu_seqlens_k[B+1]`(`I32`, `i32_tensor_from_slice`로 생성)로 색인된 무패딩 패킹 쿼리 `[total_q, H_q, D]` 및 키/값 `[total_k, H_kv, D]` 위에서 동작하는 가변 길이 FlashAttention입니다. 네이티브 CPU 및 CUDA NVRTC에서 GQA(`H_q % H_kv == 0`, `1 <= head_dim <= 256`), 슬라이딩 윈도우, 소프트캡을 지원하고 `(out, lse)`를 반환하며, 연속 배치(continuous batching), 혼합 청크 프리필+디코드, `HNetRaggedBackbone`을 구동합니다.
- **`cascade_merge_lse`**: 네이티브 CPU 및 CUDA NVRTC에서 `(o1, lse1, o2, lse2)`를 받아 정확한 2단계 LSE 병합을 수행합니다(비-F32 출력은 FP32로 자동 승격 누적 후 원형 복원). Cascade 공유 프리픽스 서빙(`ComposableKvCache::attend_cascade_prefix_batch`), StreamingLLM 이중 분기 싱크 디코딩(`attention_sink_decode_ex`, `turboquant_sink_attention_ex`), Ring Attention 문맥 병렬화(CP)에서 공통으로 사용됩니다.

---

### 1.3 FlexAttention (프로그래머블 스코어 수정 및 블록 마스크)

#### 논문 인용
- **FlexAttention**: Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, Horace He. *"FlexAttention: A Programming Model for Generating Optimized Attention Kernels"*. 2024. [`arXiv:2412.05496`](https://arxiv.org/abs/2412.05496)

#### 핵심 통찰 및 수학적 정식화
모든 마스크·바이어스 조합(인과, 슬라이딩 윈도우, ALiBi, 소프트캡, 패킹 문서 마스크)마다 전용 융합 커널을 개별 작성하는 대신, FlexAttention은 타일링된 FlashAttention 내부 루프 안에서 실행되는 프로그래머블 **스코어 수정(score modification)** 함수 $f_{\text{mod}}$와 완전히 마스킹된 타일을 건너뛰는 성긴 **`block_mask`**를 정의합니다:

$$\tilde{S}_{b,h,q,k} = f_{\text{mod}}\!\left(\tau\, q_{b,h,q}^\top k_{b,h,k},\ b,\ h,\ q,\ k\right)$$

#### SynOP 구현 객체 (`synop-compute/src/ops.rs`)
- **`flex_attention_fwd`**: 4D `[B, H, S, D]` 텐서(`F32`/`BF16`/`F16`) 위에서 동작하는 Layer 1 CPU + CUDA NVRTC 커널로, `score_mod: FlexScoreMod`(`none`, `causal`, `sliding_window`, `alibi`, `softcap`, `causal_softcap`, `sliding_window_softcap`, `document_mask`), `window_size`, `scale`, `softcap` 및 선택적 `alibi_slopes`, `doc_ids`, `block_mask` 텐서를 수용합니다.

---

## 섹션 2: 어텐션 투영, 위치 인코딩 및 트랜스포머 기반 연산

### 2.1 Grouped-Query Attention (GQA), 슬라이딩 윈도우 어텐션 (SWA) 및 로짓 소프트-캐핑

#### 논문 인용
- **GQA**: Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai. *"GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"*. EMNLP 2023. [`arXiv:2305.13245`](https://arxiv.org/abs/2305.13245)
- **Sliding Window Attention (Mistral 7B)**: Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, et al. (Mistral AI). *"Mistral 7B"*. 2023. [`arXiv:2310.06825`](https://arxiv.org/abs/2310.06825)
- **Local-Global Interleaving & Logit Soft-Capping (Gemma 2)**: Gemma Team (Google DeepMind). *"Gemma 2: Improving Open Language Models at a Practical Size"*. 2024. [`arXiv:2408.00118`](https://arxiv.org/abs/2408.00118)

#### 핵심 통찰 및 수학적 정식화
- **GQA**: $H_q$개의 쿼리 헤드를 $H_{kv}$개 그룹($g = H_q / H_{kv}$)으로 나누어 그룹당 하나의 $(K, V)$ 헤드를 공유함으로써($H_{kv} = H_q$이면 `MHA`, $H_{kv} = 1$이면 `MQA`), MHA 품질을 유지하면서 KV 캐시 메모리와 디코드 대역폭을 $g$배 절감합니다.
- **SWA**: 어텐션 가시성을 $q - W < k \le q$로 제한하여 층당 KV 메모리 점유를 $O(W)$로 고정하면서도, $L$개 층을 적층해 $O(L \cdot W)$ 유효 수용장을 확보합니다.
- **로짓 소프트-캐핑(Logit Soft-Capping)**: 소프트맥스 직전에 원시 어텐션 점수를 $S' = c \cdot \tanh(S / c)$ ($c > 0$)로 부드럽게 제한하여 깊고 넓은 네트워크에서의 어텐션 로짓 폭발을 방지합니다.

#### SynOP 구현 객체 (`synop-nn/src/universal_attn/`)
- **`AttentionMaskMode`** (`config.rs`): 다음 6가지 변형을 포괄하는 열거형입니다:
  - `Causal` ($k \le q$)
  - `Bidirectional` (마스크 없는 인코더/DiT/ViT)
  - `SlidingWindow { window_size }` ($q - W < k \le q$)
  - `CrossAttention` (`PORT_HIDDEN`의 Q와 `PORT_ENCODER_KV`/`PORT_COND`의 KV)
  - `BlockDiffusion { block_size }` (블록 간 인과 $\lfloor k/B \rfloor \le \lfloor q/B \rfloor$, 블록 내 양방향)
  - `HybridPrefixBidirectional { prefix_len, block_len }` (TiDAR용 인과 클린 프리픽스 + 블록-양방향 드래프트/검증 접미사를 단일 패스로 실행)
- **`AttentionProjectionKind`** (`config.rs`): `StandardGqa { wq, wk, wv, n_heads, n_kv_heads, head_dim }` (`n_heads % n_kv_heads == 0` 검증) 또는 `MultiHeadLatent { wq_a, wq_b, wkv_a, wk_b, wv_b, n_heads, q_lora_rank, kv_lora_rank, qk_head_dim, v_head_dim }`를 선택하는 열거형입니다.
- **`UniversalAttentionConfig`** (`config.rs`): `causal_gqa`, `bidirectional`, `cross_attention` 프리셋을 제공하는 전체 설정 구조체(`d_model`, `kv_in_dim`, `n_heads`, `n_kv_heads`, `head_dim`, `mask_mode`, `pos_encoding`, `qk_norm`, `qk_norm_eps`, `logit_softcap`, `use_bias`)입니다.
- **`UniversalAttention`** (`config.rs`, `forward.rs`): `Module`, `PortModule`, `SequenceMixer` (`mixer_kind() == SequenceMixerKind::SoftmaxAttention`)를 구현하고 `ParamOverlay`(LoRA/어댑터/양자화)를 전면 전파하는 통합 Layer 3 어텐션 모듈입니다. `general_sdpa` 내부에서 3단계 제로-D2H 디스패치를 수행합니다: (1) 표준 Causal/Bidirectional/CrossAttention은 융합 L1 `sdpa`, (2) SWA·소프트캡·BlockDiffusion·HybridPrefixBidirectional은 융합 L1 `block_diffusion_attn_fwd`, (3) ALiBi·2D 상대 바이어스·비대칭 MLA `v_head_dim`·임의 가산 마스크는 디바이스 상주 배치 GEMM + `softmax`로 실행합니다.

---

### 2.2 Multi-Head Latent Attention (MLA — DeepSeek-V2 및 DeepSeek-V3)

#### 논문 인용
- **DeepSeek-V2**: DeepSeek-AI. *"DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"*. 2024. [`arXiv:2405.04434`](https://arxiv.org/abs/2405.04434)
- **DeepSeek-V3**: DeepSeek-AI. *"DeepSeek-V3 Technical Report"*. 2024. [`arXiv:2412.19437`](https://arxiv.org/abs/2412.19437)

#### 핵심 통찰 및 수학적 정식화
MLA는 전체 멀티-헤드 KV 캐싱을 공유 저랭크 잠재 벡터 $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll H \cdot d_h$)와 소형 **분리형 RoPE 키(decoupled RoPE key)** $k_t^R \in \mathbb{R}^{d_r}$로 대체합니다:

$$c_t^{KV} = W^{DKV} h_t, \qquad k_t^C = W^{UK} c_t^{KV}, \qquad v_t^C = W^{UV} c_t^{KV}, \qquad k_t^R = \operatorname{RoPE}(W^{KR} h_t)$$

디코딩 시 **행렬 흡수(matrix absorption)**를 통해 $W^{UK}$를 쿼리 투영 쪽으로 직접 흡수($q_{\text{abs}} = q^C (W^{UK})^\top$)함으로써, 전체 키나 값을 메모리로 복원하지 않고 캐싱된 잠재 벡터만으로 어텐션 점수를 계산합니다:

$$(q_t^C)^\top (W^{UK} c_j^{KV}) + (q_t^R)^\top k_j^R = \left((W^{UK})^\top q_t^C\right)^\top c_j^{KV} + (q_t^R)^\top k_j^R$$

#### SynOP 구현 객체 (`synop-nn`, `synop-compute`, `synop-serve`)
- **`UniversalAttention::new_mla` & `AttentionProjectionKind::MultiHeadLatent`** (`crates/synop-nn/src/universal_attn/config.rs`, `forward.rs`): `wq_a` (`d_model -> q_lora_rank`), `wq_b` (`q_lora_rank -> n_heads * qk_head_dim`), `wkv_a` (`d_model -> kv_lora_rank`), `wk_b` (`kv_lora_rank -> n_heads * qk_head_dim`), `wv_b` (`kv_lora_rank -> n_heads * v_head_dim`), `wo` (`n_heads * v_head_dim -> d_model`)를 소유하며 전체 LoRA `ParamOverlay` 경로(`q_a_proj`, `q_b_proj`, `kv_a_proj`, `k_b_proj`, `v_b_proj`, `o_proj`)를 지원합니다.
- **`mla_dense_fwd`** (`crates/synop-compute/src/ops.rs`): `q_nope [B, H, S_q, d_c]`, `q_pe [B, H, S_q, d_r]`, `c_kv [B, S_kv, d_c]`, `k_pe [B, S_kv, d_r]`를 받는 Layer 1 흡수형 밀집 MLA 커널입니다(`d_c <= 512, d_r <= 128`, `F32`/`BF16`/`F16`에 대해 CUDA 고속 경로 제공).
- **`absorbed_mla_paged_attention`** (`crates/synop-compute/src/serving_attn.rs`): CPU 및 CUDA NVRTC에서 `block_tables`와 `context_lens`를 통해 물리적 잠재 페이지 `c_kv_cache [num_blocks, block_size, r]` (`1 <= r <= 512`)에 직접 어텐션을 수행해 `(out_latent [B, H, r], lse [B, H])`를 반환하는 Layer 1 페이지드 흡수 MLA 디코드 커널입니다.
- **`MlaLatentKvCache`**, **`MlaLatentKvStats`**, **`OffloadedMlaSequence`** (`crates/synop-serve/src/exec/composable_kv/mla_cache.rs`): 세 가지 자동 저장 모드를 지원하는 프로덕션 Layer 5 페이지드 잠재 캐시입니다: (1) `FusedF32`(`r + d_pe <= 512`일 때 `[B_phys, blk, r + d_pe]`에 단일 융합 저장해 `absorbed_mla_paged_attention` 실행), (2) `SplitF32`(`r + d_pe > 512`일 때 `c_kv`와 `k_pe` 분리), (3) `TurboQuantLatent`(`k_pe`는 정밀 FP32로 유지하면서 `c_kv`를 2의 거듭제곱 `storage_r <= 512`로 패딩해 `TurboQuantPagedKvBuffers`로 압축). Quest 동적 블록 희소 디코딩(`set_block_sparse`), 무복사 CoW `fork_sequence`, 추측 디코딩 `rewind_sequence`, 전체 D2H/H2D 선점 스왑(`offload_sequence_to_host` / `restore_sequence_from_host`)을 모두 지원합니다.

---

### 2.3 RoPE, YaRN, 3D 멀티모달 M-RoPE 및 ALiBi

#### 논문 인용
- **RoPE**: Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu. *"RoFormer: Enhanced Transformer with Rotary Position Embedding"*. 2021. [`arXiv:2104.09864`](https://arxiv.org/abs/2104.09864)
- **YaRN**: Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. *"YaRN: Efficient Context Window Extension of Large Language Models"*. ICLR 2024. [`arXiv:2309.00071`](https://arxiv.org/abs/2309.00071)
- **3D Multimodal M-RoPE**: Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, et al. (Qwen Team). *"Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution"*. 2024. [`arXiv:2409.12191`](https://arxiv.org/abs/2409.12191)
- **ALiBi**: Ofir Press, Noah A. Smith, Mike Lewis. *"Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"*. ICLR 2022. [`arXiv:2108.12409`](https://arxiv.org/abs/2108.12409)

#### 핵심 통찰 및 수학적 정식화
- **RoPE**: 역주파수 $\theta_i = \theta_{\text{base}}^{-2i/d}$를 이용해 차원 쌍 $(x_i, x_{i+d/2})$(NeoX split-half) 또는 $(x_{2i}, x_{2i+1})$(interleaved)에 위치 의존 2D 회전 $R_{\Theta, m}^d$를 적용함으로써, $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$가 오직 상대 거리 $n - m$에만 의존하도록 보장합니다.
- **YaRN (NTK-by-parts + 온도 스케일링)**: 파장 램프 $[\beta_{\text{fast}}, \beta_{\text{slow}}]$ 구간에서 보간 주파수($\theta_i / s$)와 외삽 주파수($\theta_i$)를 혼합하고, 어텐션 로짓을 $m(s) = 0.1\,\text{mscale}\ln(s) + 1.0$ 기반의 온도 인자 $t^{-1} = m(s)^2$로 재스케일합니다.
- **3D M-RoPE**: 회전 채널을 세 개의 짝수 구간 $(d_T, d_H, d_W)$으로 나누어 3축 좌표 `pos_thw[3, B, S]`로 구동합니다(텍스트 토큰에서는 $T = H = W$이므로 1D RoPE로 자연스럽게 환원됩니다).
- **ALiBi**: 위치 임베딩을 제거하고 헤드별 기하 기울기 $m_h = 2^{-8h / H}$($H$가 2의 거듭제곱이 아닐 때는 절반 스텝 교차 기울기 적용)에 기반한 무파라미터 선형 페널티 $-m_h |q - k|$를 점수에 직접 더합니다.

#### SynOP 구현 객체 (`synop-compute`, `synop-nn`, `SynOP-Serve`)
- **`rope` & `rope_bwd`** (`crates/synop-compute/src/ops.rs`): `[B, H, S, D]` 텐서 위에서 `theta`와 `pos_offset`을 적용하는 디바이스 상주 NeoX split-half 1D RoPE 순전파 및 해석적 역전파입니다.
- **`rope_with_pos_ids`** (`crates/synop-compute/src/kv_compress_ops.rs`): 임의의 `I32` `pos_ids`(`[S]` 또는 `[B, S]`)를 수용하고 split-half(`interleaved = false`)와 Meta/DeepSeek interleaved(`interleaved = true`) 레이아웃을 CPU·CUDA 네이티브로 전환하는 범용 1D/부분 RoPE(`0 < rope_dim <= D`, 짝수) 커널입니다.
- **`partial_mrope`** (`crates/synop-compute/src/hybrid_ops.rs`): `q [B, H_q, S, D]`, `k [B, H_kv, S, D]`, `pos_thw [3, B, S]`(`I32`)에 대해 부분 회전 비율(예: `mrope_section = [11, 11, 10]`, `rotary_dim = 64`, `pass_dim = 192`)을 지원하는 융합 CPU + CUDA NVRTC 인터리브 3D 멀티모달 RoPE 커널입니다.
- **`PositionEncodingKind`** (`crates/synop-nn/src/universal_attn/config.rs`, `forward.rs`): 5종 변형 열거형(`None`, `Rope { theta, pos_offset }`, `MultiAxisRope { theta, axis_dims: [usize; 3] }`, `Alibi`, `RelativeBias2D { window_h, window_w }`)입니다. 디바이스 상주 `UniversalAttention::apply_multiaxis_rope`, 2의 거듭제곱 및 비거듭제곱 헤드 수를 모두 정확히 처리하는 `UniversalAttention::alibi_slopes(n_heads)`, `UniversalAttention::build_relative_position_index_2d`를 포함합니다.
- **`YarnScalingConfig`, `yarn_get_mscale`, `apply_yarn_rope_bhsd`** (`SynOP-Serve/src/models/deepseek_mla.rs`): HuggingFace와 정확히 호환되는 YaRN 구현(`factor`, `original_max_position_embeddings`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim`)으로, 램프 마스크와 `mscale / mscale_all_dim` 회전 진폭 스케일링, 그리고 `DeepSeekMlaConfig::attn_scale()` ($d_{qk}^{-1/2} \cdot \text{yarn\_get\_mscale}(s, \text{mscale\_all\_dim})^2$)을 계산합니다.

---

### 2.4 RMSNorm 및 SwiGLU 기반 연산

#### 논문 인용
- **RMSNorm**: Biao Zhang, Rico Sennrich. *"Root Mean Square Layer Normalization"*. NeurIPS 2019. [`arXiv:1910.07467`](https://arxiv.org/abs/1910.07467)
- **SwiGLU**: Noam Shazeer. *"GLU Variants Improve Transformer"*. 2020. [`arXiv:2002.05202`](https://arxiv.org/abs/2002.05202)

#### 핵심 통찰 및 수학적 정식화
- **RMSNorm**은 LayerNorm에서 평균 재중심화를 생략해 더 낮은 연산 비용으로 스케일 불변성을 유지합니다: $\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}} \odot w$. 현대 변형은 제로-중심 잔차 가중치 $(1 + w)$(Gemma/Qwen3-Next), 출력 SiLU 게이팅 $\operatorname{RMSNorm}(x) \odot \operatorname{SiLU}(g)$(Mamba-2/GDN), 또는 AdaLN 아핀 변조 $\operatorname{RMSNorm}(x) \odot (1 + \gamma) + \beta$(DiT/MMDiT)를 추가합니다.
- **SwiGLU**는 표준 MLP 비선형성을 게이트형 쌍선형 투영으로 대체합니다: $\operatorname{SwiGLU}(x) = \left(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$.

#### SynOP 구현 객체 (`synop-compute`, `synop-nn`)
- **`rmsnorm` & `rmsnorm_bwd`** (`crates/synop-compute/src/ops.rs`): 스키마 검증(`RMS_NORM 0x0108`)을 거치는 CPU + CUDA RMSNorm으로 `(normalized, rstd [F32])`와 정확한 역전파를 출력합니다.
- **`RmsNorm`** (`crates/synop-nn/src/layers.rs`): 단위 초기화된 `weight: DenseTensor [d_model]`과 `eps: f32`를 보유하며 `forward_train`(테이프 기록), `forward_infer`, `forward_infer_with_overlay`를 구현하는 Layer 3 모듈입니다.
- **`rmsnorm_zero_centered`, `rmsnorm_gated`, `adaln_rmsnorm`, `embedding_gather_f32`** (`crates/synop-compute/src/hybrid_ops.rs`): 제로-중심 RMSNorm($x \cdot \text{rsqrt}(\overline{x^2}+\varepsilon)\cdot(1+w)$), SiLU-게이트 RMSNorm, 브로드캐스트 가능 AdaLN 변조 RMSNorm, 그리고 수 GB 임베딩 테이블을 업캐스트하지 않는 직접 BF16/F32 어휘 gather를 수행하는 융합 CPU + CUDA NVRTC 커널입니다.
- **`swiglu` & `swiglu_bwd`** (`crates/synop-compute/src/ops.rs`): CPU와 CUDA 전역에서 동작하는 융합 원소별 $\operatorname{SiLU}(\text{gate}) \odot \text{up}$ 순전파·역전파 커널입니다.

---

## 섹션 3: 네이티브 희소, 양자화 및 멀티모달 프론티어 어텐션

### 3.1 MiniMax Sparse Attention 2 (MSA2), DeepSeek NSA 및 DeepSeek-V3.2 DSA

#### 논문 인용
- **MiniMax Sparse Attention (MSA)**: MiniMax. *"MiniMax Sparse Attention"*. 2026. [`arXiv:2606.13392`](https://arxiv.org/abs/2606.13392)
- **MiniMax Sparse Attention 2 (MSA2)**: MiniMax. *"MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale"*. 2026. [`arXiv:2612.07395`](https://arxiv.org/abs/2612.07395)
- **Native Sparse Attention (NSA)**: Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, et al. (DeepSeek-AI). *"Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention"*. 2025. [`arXiv:2502.11089`](https://arxiv.org/abs/2502.11089)
- **DeepSeek-V3.2 / DSA**: DeepSeek-AI. *"DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models"*. 2025. [`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556)

#### 핵심 통찰 및 수학적 정식화
하드웨어 정렬 네이티브 희소 어텐션은 $O(S^2)$ 밀집 어텐션을 이중 분기 공동 설계로 대체합니다. 경량 **인덱스 분기(Index Branch)**가 인과적으로 가시적인 상위-$K$ 키-값 블록을 선택하면, **메인 분기(Main Branch)**는 선택된 블록(쿼리의 로컬 블록은 항상 강제 포함)에 대해서만 정확한 어텐션을 수행합니다.
- **MSA2 핵심 혁신**:
  1. **회전-제외 값을 갖춘 공유-KV MQA**: 토큰당 단일 공유 KV 벡터 $c_j = [R_j c_j^R;\ c_j^N] \in \mathbb{R}^{d_h}$를 저장합니다(`16 토큰 × 256 차원 × 1B FP8 = 4,096 B` = 정확한 4 KB OS/PCIe 페이지). 키는 전체 $c_j[0..d_h]$를 사용하고 값은 비회전 접미사 $v_j = c_j[d_R..d_h]$($d_v = d_h - d_R$)만 취하며, 역전파에서는 $dK$와 $dV$를 온칩의 단일 `dKVAccm` 버퍼로 융합합니다.
  2. **학습 프로브 4× 소프트맥스 풀 인덱스 키**: $\mathbb{E}[q^I]$로 보정된 프로브 벡터 $\hat{q} \in \mathbb{R}^{d_I}$를 이용해 크기 $C$의 윈도우 $W_g$ 내 RoPE 적용 후 인덱스 키 $k_j^I$를 압축합니다: $\tilde{k}_g = \sum_{j \in W_g} \operatorname{softmax}_j(\hat{q}^\top k_j^I / \sqrt{d_I})\, k_j^I$.
  3. **무-`exp()` 원시 로짓 Max-Max 블록 스코어링**: SFU `exp()` 명령을 **전혀 사용하지 않고** $s_{i,b} = \max_{h \in [H_I]} \max_{w \in b} (q_{i,h}^I)^\top \tilde{k}_w / \sqrt{d_I}$로 블록 점수를 계산한 뒤, 순서를 보존하는 32비트 키 `(ordered_f16_score << 16) | block_id`(최대 65,536 블록 = 100만+ 토큰 지원)로 패킹합니다.
  4. **공유-LSE 윈도우 KL 증류**: 단일 교차-헤드 공유 로그 정규화 항 $\bar{L} = \ln\left(\frac{1}{H_I}\sum_r e^{L_r}\right)$을 통해 압축 인덱서 로짓 $\bar{s}_{h,g}$를 분리된 메인 분기 교사 윈도우 확률 $P_{h,g}$에 정렬하며, 인과 누출 방지를 위해 로컬 블록을 제외한 채 $\mathcal{L}_{\text{distill}} + \mathcal{L}_{\text{head}}$로 분해합니다.
  5. **2-계층 선행 프리페치(Lookahead Prefetch)**: 층 $n-2$의 은닉 상태 $x'_{n-2}$를 층 $n$의 `lookahead_norm`과 인덱서에 통과시켜 호스트 RAM에 있는 4 KB FP8 KV 페이지를 2계층 앞서 프리페치합니다.
- **NSA**: 세 개의 게이트 분기(성긴 압축 토큰, 상위-$N$ 정밀 블록, 로컬 슬라이딩 윈도우)를 종단간 공동 학습으로 결합합니다.

#### SynOP 구현 객체 (`synop-compute`, `synop-nn`, `synop-serve`)
- **`msa2_softmax_pool_keys_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): `1 <= win_c <= 16` 범위의 `k_idx [B, S, d_I]`에 대해 레지스터 타일링 학습-프로브 소프트맥스 풀링을 수행하는 CPU + CUDA NVRTC 커널(`synop_msa2_softmax_pool_keys_fwd`)입니다.
- **`pack_msa2_score_block_u32` & `unpack_msa2_block_id`** (`crates/synop-compute/src/frontier_ops.rs`): IEEE-754 F16 부호-크기 비트 반전 인코더/디코더로 단조 정렬 가능한 `u32` 키 `(score_code << 16) | block_id`를 생성·복원합니다.
- **`msa2_exp_free_block_score_topk`** (`crates/synop-compute/src/frontier_ops.rs`): 무-`exp()` Max-Max 인과 블록 스코어링과 패킹-`u32` Top-K 블록 선택(로컬 블록 강제 포함 보장)을 수행하는 CPU + CUDA NVRTC 커널(`synop_msa2_exp_free_block_score_fwd`)입니다.
- **`msa2_shared_kv_sparse_attn_fwd` & `msa2_shared_kv_sparse_attn_bwd`** (`crates/synop-compute/src/frontier_ops.rs`): 회전-제외 값 `kv_shared[d_r..d_h]`를 슬라이싱하고 역전파에서 $dK$와 $dV$를 단일 온칩 `dkv_accm` 원자적 누산기로 병합하는 Q-외부 / KV-내부 공유-KV MQA 희소 순전파·역전파 커널(`synop_msa2_shared_kv_sparse_attn_fwd` / `_bwd`)입니다.
- **`msa2_shared_lse_window_kl_loss`** (`crates/synop-compute/src/frontier_ops.rs`): 쿼리의 로컬 블록을 마스킹한 정확한 공유-LSE 윈도우 KL 증류 손실 `(l_kl, l_head)`를 계산합니다.
- **`KvSequenceCompressor`** (`crates/synop-nn/src/sparse_attn.rs`): 다음 5가지 구체 구현을 갖춘 dyn-호환 SPI(`compressor_name`, `compression_ratio`, `compress_keys`)입니다:
  - **`IdentityCompressor`**: 1:1 토큰 인덱서(DeepSeek DSA).
  - **`AvgPoolCompressor`**: `avg_pool_keys_fwd`를 통한 윈도우 평균 풀링(Qwen QSA).
  - **`SoftmaxPoolCompressor`**: `calibrate_from_queries`($\hat{q} = \mathbb{E}[q^I]$)를 갖춘 학습 가능 `probe_q [d_idx]`를 보유하며 `msa2_softmax_pool_keys_fwd`로 디스패치(MSA2).
  - **`FpsL2KMeansCompressor`**: 최대 L2 노름 키에서 시작하는 불균형 최원점 샘플링(FPS) + 블록별 Lloyd L2 K-Means로 이상치 키를 보존(MSA2 부록 G / CSA).
  - **`HeavyKvCompressor`**: 최대 노름 헤비-히터 키를 `residual_blend` 비율로 윈도우 평균과 혼합(DeepSeek HCA).
- **`SparseAttentionVariant`, `SparseAttentionConfig`, `SparseAttentionBlock`** (`crates/synop-nn/src/sparse_attn.rs`): `Msa2`, `Dsa`, `Csa`, `Hca`, `Qsa`, `GatedMla`(SiLU 출력 게이트 `o_gate_proj`)를 지원하는 통합 `Module + PortModule + SequenceMixer`입니다. 선행 프리페치 및 증류 패킷 포트 `PORT_LOOKAHEAD_HIDDEN`, `PORT_PRECOMPUTED_TOPK`, `PORT_SELECTED_TOPK`, `PORT_AUX_KL_LOSS`와 `compute_indexer_topk`, `forward_detailed`를 노출합니다.
- **`OffloadedKvPage`, `OffloadPrefetchStats`, `LookaheadPrefetchTicket`, `OffloadedSparseKvPrefetcher`** 및 상수 `MSA2_OFFLOAD_BLOCK_TOKENS` (`16`), `MSA2_OFFLOAD_HEAD_DIM` (`256`), `MSA2_OFFLOAD_PAGE_BYTES` (`4096`) (`crates/synop-serve/src/offload_kv.rs`): 호스트 RAM 4 KB FP8 E4M3 페이지 저장소(`max_abs / 240.0` 스케일 기반 `quantize_from_f32` / `dequantize_to_f32`), 상한 제한 HBM LRU 캐시, 2-계층 선행 `schedule_lookahead_prefetch`, 그리고 `consume_prefetched_blocks`를 통한 무-D2H D2D 어셈블리를 제공합니다.
- **`nsa_attention_fwd`, `dilated_sparse_attn_fwd`, `hca_attention_fwd`, `csa_attention_fwd`, `gdla_attention_fwd`** (`crates/synop-compute/src/ops.rs`): 3분기 DeepSeek NSA, LongNet형 확장(dilated) 희소 어텐션, HCA/CSA, 그리고 Grouped Differential Latent Attention(GDLA)을 위한 직접 Layer 1 CPU + CUDA 커널입니다.

---

### 3.2 양자화 및 멀티모달 비디오 희소 어텐션 (SageAttention, Radial Attention, SVG2)

#### 논문 인용
- **SageAttention**: Jintao Zhang, Jia Wei, Pengle Zhang, Jun Zhu, Jianfei Chen. *"SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration"*. ICLR 2025. [`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367)
- **SageAttention2**: Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen. *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*. ICML 2025. [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958)
- **Radial Attention**: Xingyang Li, Muyang Li, Tianle Cai, Haocheng Xi, Shuo Yang, Yujun Lin, et al. *"Radial Attention: O(n log n) Sparse Attention with Energy Decay for Long Video Generation"*. 2025. [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852)
- **Sparse VideoGen2 (SVG2)**: Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang, Han Cai, et al. *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*. 2025. [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875)

#### 핵심 통찰 및 수학적 정식화
- **SageAttention (키 이상치 스무딩 + 블록 INT8)**: 소프트맥스의 이동 불변성($\operatorname{softmax}(q^\top (K - \mathbf{1}\bar{k}^\top)) = \operatorname{softmax}(q^\top K)$)을 활용해 블록별 대칭 INT8 양자화($\hat{Q}, \hat{K} \in [-127, 127]$) 직전에 채널별 키 평균 $\bar{k}_d = \frac{1}{N}\sum_t K_{t,d}$를 빼 거대 채널 이상치를 억제하고, 소프트맥스와 값 누산은 고정밀도로 유지합니다.
- **Radial Attention ($O(N \log N)$ 시공간 에너지 감쇠)**: 비디오 DiT의 어텐션 에너지가 시간 거리 $\Delta t = |t_q - t_k|$에 따라 기하급수적으로 감쇠하는 성질을 이용해, 공간 반창 너비를 $b(\Delta t) = \max\!\left(1,\ \lfloor W_0 / 2^{\lfloor \log_2(\Delta t + 1) \rfloor} \rfloor\right)$로 배정하여 복잡도를 $O(N^2)$에서 $O(N \log N)$으로 줄입니다.
- **SVG2 (의미 인식 K-Means 순열)**: 고정 공간 좌표 마스킹으로 인한 비연속 메모리 산란을 피하기 위해, Lloyd K-Means로 키를 군집화하고 $(K, V)$를 연속 의미 블록으로 재배열한 뒤 군집 중심점에 대해 `top_k_clusters`를 라우팅해 밀집 블록 어텐션을 수행하고 출력을 역산란합니다.

#### SynOP 구현 객체 (`synop-compute/src/multimodal_frontier_ops.rs`)
- **`sage_smooth_quant_attn`**: `[B, H_q, N, D]` / `[B, H_kv, N, D]`(`H_q % H_kv == 0`) 위에서 채널별 키 평균 차감, `block_size`별 대칭 INT8 양자화(`[-127, 127]`), 역양자화 정수 내적 스코어링, 온라인 안정화 소프트맥스, FP32 값 집계를 수행하는 CPU + CUDA NVRTC 커널(선택적 `causal` 마스크 지원)입니다.
- **`radial_spatiotemporal_attn`**: 3D `(T, S)` 시퀀스를 `i = t * spatial_tokens + s`로 색인하며 정확한 계층적 공간 감쇠 `band(dt) = (base_band_width >> floor_log2(dt + 1)).max(1)`와 선택적 `causal_temporal` 미래 프레임 마스킹을 적용하는 CPU + CUDA NVRTC 커널입니다. `(out [B, H, N, D], active_density)`를 반환하며 단일 프레임 광대역 조건에서 정확 밀집 SDPA와 일치합니다.
- **`svg2_semantic_block_sparse_attn`**: `(batch, h_kv)`별로 결정론적 스트라이드 초기화 Lloyd K-Means(`num_clusters`, `kmeans_iters`), 연속 군집 순열, 중심점 스코어링 및 `top_k_clusters` 선택(엄격히 양수인 소프트맥스 정규화를 보장하기 위해 쿼리 자신의 군집 강제 포함), 블록 희소 어텐션, 역산란을 수행하는 CPU + CUDA NVRTC 커널입니다. `(out, active_density)`를 반환하며 `top_k_clusters == num_clusters`일 때 정확 밀집 SDPA를 복원합니다.

---

## 섹션 4: 장기 문맥 서빙 KV 메모리, 프리픽스 트리, 프루닝 및 온라인 양자화

### 4.1 PagedAttention (vLLM) 및 RadixAttention (SGLang)

#### 논문 인용
- **PagedAttention (vLLM)**: Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. *"Efficient Memory Management for Large Language Model Serving with PagedAttention"*. SOSP 2023. [`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180)
- **RadixAttention (SGLang)**: Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. *"SGLang: Efficient Execution of Structured Language Model Programs"*. NeurIPS 2024. [`arXiv:2312.07104`](https://arxiv.org/abs/2312.07104)

#### 핵심 통찰 및 수학적 정식화
- **PagedAttention**: 각 시퀀스의 KV 캐시를 고정 크기 $B_{\text{tok}}$ 토큰의 논리 블록으로 분할하고 시퀀스별 블록 테이블 $\pi_s[j] \in \{0, \dots, M-1\}$을 통해 비연속 물리 페이지에 매핑합니다. 내부·외부 단편화를 제거하고 빔 서치 및 공유 프리픽스를 위한 페이지당 $O(1)$ Copy-on-Write(CoW)를 가능하게 합니다.
- **RadixAttention**: 캐싱된 KV 페이지를 토큰-페이지 시퀀스로 색인된 LRU **기수 트리(radix tree)**에 구성하여, 멀티턴 대화·에이전트·퓨샷 프롬프트 전반에서 프리필 재계산 없이 자동 프리픽스 재사용을 제공합니다.

#### SynOP 구현 객체 (`synop-compute/src/serving_attn.rs`, `synop-serve/src/core/kv/`, `synop-serve/src/core/prefix_radix.rs`)
- **`KvCacheStorageMode`** (`serving_attn.rs`): 저장 포맷 열거형(`F32`, `Int8PerToken`, `Fp8E4M3PerToken`)입니다.
- **`PagedAttentionParams`** (`serving_attn.rs`): `default_for_head_dim`을 제공하는 디코드 설정(`scale`, `num_splits`, `kv_mode`, `sliding_window`, `num_sink_tokens`, `logit_softcap`)입니다.
- **`paged_kv_scatter` & `paged_attention_splitk`** (`serving_attn.rs`): 새 토큰 `[N, H_kv, D]`를 물리 `[num_blocks, block_size, H_kv, D]` 슬랩에 분산 저장(융합 INT8/FP8 양자화 포함)하고, 온라인 소프트맥스 LSE 리덕션·GQA·슬라이딩 윈도우·싱크 가시성(`t < num_sink_tokens || t >= ctx_len - window`)·소프트캡·실시간 역양자화를 갖춘 비연속 Split-K FlashDecoding을 실행하는 Layer 1 CPU + CUDA NVRTC 커널입니다.
- **`PagedBlockId`, `PageLeaseKind`, `KvQuantKind`** (`core/kv/types.rs`): 고정 레이아웃 POD 식별자로 4B `PagedBlockId(u32)`, 1B `PageLeaseKind`(`DmaRead`/`DmaWrite`/`HostSwapDma`), 1B `KvQuantKind`(`UnquantizedDense`, `Fp8E4M3Fn`, `Fp8E5M2`, `Fp8E4M3Fnuz`, `Int4SymmetricGroup`, `Int4AsymmetricGroup`, `MlaCompressedLatent`, `TurboQuant3Bit`, `TurboQuant4Bit`)을 정의합니다.
- **`KvPageEntry` (16B), `KvRewindReceipt` (32B), `KvBlockQuantDesc` (48B), `SeqLayerReady` (64B)** (`core/kv/types.rs`): 컴파일 타임 크기·정렬이 검증된 순수 C99 POD입니다. `KvBlockQuantDesc`는 밀집 F32 및 TurboQuant 3/4비트 레이아웃의 정확한 `block_bytes`를 계산하고, 교차 정밀도 기수 캐시 오염을 차단하는 FNV-1a 32비트 `quant_fingerprint()`를 산출하며, `resolve_dtype_for_profile`로 하드웨어 dtype 호환성을 판정합니다. `SeqLayerReady`는 지연 없는 스케줄러 기상(`deliver_to`)을 위한 24B `HalEventToken` DMA 펜스를 내장합니다.
- **`PagedKvPool`, `PagedBlockLease`, `PageLeaseGuard`** (`core/kv/pool.rs`): 블록당 단일 비트 패킹 `AtomicU64` 상태 워드(`[ref:24 | dma_pin:24 | gen:12 | flags:4]`)를 사용하는 물리 페이지 풀입니다. `PagedBlockLease`는 RAII 참조 카운트 소유권, `clone_ref()`($O(1)$ CoW), `acquire_dma_pin()`을 제공하며, `PageLeaseGuard`는 DMA 완료(`dma_pin_cnt == 0`) 전까지 선점·축출·추측 UAF 되감기로부터 물리 페이지를 봉인합니다.
- **`KvBlockTable` (`PagedKvBlockTable`) & `KvCacheManager`** (`core/kv/manager.rs`): `attach_prefix_leases`, `cow_fork`, `truncate_to_tokens`(고정되지 않은 말단 페이지는 즉시 해제하고 DMA-고정 페이지는 `FLAG_DEFERRED_RECLAIM` 표시)를 제공하는 시퀀스별 논리-물리 매핑과, 다중 시퀀스 할당·예약 예열·OOM 복구(`OOM_PRIORITY = 48`, 락 외부에서의 엄격한 drop)·포크 에포크 안전성(`ForkEpochStamp`)·호스트 스왑 아웃/인을 총괄하는 관리자입니다.
- **`RadixEdgeKey`** (`core/prefix_radix.rs`): 사전 계산된 64비트 FNV-1a 해시를 갖는 충돌 방지 4-튜플 격리 키 `(page_tokens, adapter_slot_id, mm_hash: ModalityHash, quant_fingerprint)`로, 교차 LoRA·교차 멀티모달·교차 정밀도 KV 캐시 오염을 구조적으로 차단합니다.
- **`PrefixCacheMetrics` (64B POD), `RadixEvictionGuard`, `PrefixMatchResult`, `PrefixRadixCache`** (`core/prefix_radix.rs`): 아레나 기반 LRU 기수 프리픽스 캐시(`OOM_PRIORITY = 8`, OOM 사다리에서 최우선 회수)로 `match_prefix_and_fork`(페이지당 $O(1)$ CoW + RAII 분기 축출 봉인), `insert_committed_prefix`, `release_sequence_prefix_refs`, 그리고 고정 페이지를 건너뛰며 락 바깥에서 리스를 해제하는 DMA-안전 `evict_lru_pages`를 제공합니다.

---

### 4.2 StreamingLLM, SnapKV, FastKV (TSP), DuoAttention 및 Quest 동적 블록 희소성

#### 논문 인용
- **StreamingLLM**: Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. *"Efficient Streaming Language Models with Attention Sinks"*. ICLR 2024. [`arXiv:2309.17453`](https://arxiv.org/abs/2309.17453)
- **SnapKV**: Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, Deming Chen. *"SnapKV: LLM Knows What You are Looking for Before Generation"*. NeurIPS 2024. [`arXiv:2404.14469`](https://arxiv.org/abs/2404.14469)
- **FastKV (TSP)**: Dongwon Jo, Jiwon Song, Yulhwa Kim, Jae-Joon Kim. *"FastKV: KV Cache Compression for Fast Long-Context Processing with Token-Selective Propagation"*. ACL Findings 2025. [`arXiv:2502.01068`](https://arxiv.org/abs/2502.01068)
- **DuoAttention**: Guangxuan Xiao, Jiaming Tang, Jingwei Zuo, Junxian Guo, Shang Yang, Haotian Tang, Yao Fu, Song Han. *"DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads"*. ICLR 2025. [`arXiv:2410.10819`](https://arxiv.org/abs/2410.10819)
- **Quest**: Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, Song Han. *"Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference"*. ICML 2024. [`arXiv:2406.10774`](https://arxiv.org/abs/2406.10774)

#### 핵심 통찰 및 수학적 정식화
- **StreamingLLM**: 잉여 소프트맥스 확률 질량을 흡수하는 초기 $S_{\text{sink}}$개 싱크 토큰과 최근 $W$개 롤링 윈도우 토큰을 유지해 무한 스트림 생성에서도 KV 메모리를 $O(1)$로 고정합니다.
- **SnapKV**: 프롬프트 말미의 관측 윈도우 $W_{\text{obs}}$가 과거 토큰 중요도 $I_{h, j} = \frac{1}{W_{\text{obs}} g}\sum_{q \in W_{\text{obs}}}\sum_{h_q \in G(h)} \operatorname{softmax}(q_{h_q}^\top K_h / \sqrt{d})_j$에 투표하고, 1D 풀링(커널 $k$의 `Max` 또는 `Avg`)으로 $I_{h,\cdot}$를 평활화해 연속 의미 군집을 보존한 뒤 싱크 + 관측 윈도우를 고정하고 헤드별 상위-$K$ 중간 토큰만 유지합니다.
- **FastKV (TSP)**: 지정된 중간 깊이 층 $\ell_{\text{TSP}}$에서 중요도를 평가해 $\rho_{\text{TSP}}$ 비율의 은닉 상태만 상위 층으로 전파하여 프리필 FLOPs를 절감하며, 프리필 토큰 전파 비율과 층별 SnapKV 디코딩 보존 예산을 깔끔하게 **분리(decouple)**합니다.
- **DuoAttention**: 모델 전역의 KV 헤드를 **검색 헤드(Retrieval heads)**(전체 또는 SnapKV 예산 KV 유지)와 **스트리밍 헤드(Streaming heads)**(유계 싱크 + 윈도우 KV 사용)로 분류하고, 투영 가중치를 재배치해 두 그룹이 gather 오버헤드 없이 연속 헤드 슬라이스를 차지하도록 만듭니다.
- **Quest**: 모든 물리 KV 블록을 무손실로 유지하면서 블록별 좌표 경계 상자 $(k_{\min}[b,h,d], k_{\max}[b,h,d])$를 관리하고, 실시간 디코드 쿼리에 대한 정확한 내적 상계(upper bound)로 후보 블록을 선별합니다:

$$U_{b, h_{kv}} = \max_{h_q \in G(h_{kv})} \tau \sum_{d=0}^{D-1} \max\!\left(q_{h_q,d} \cdot k_{\min}[b,h_{kv},d],\ q_{h_q,d} \cdot k_{\max}[b,h_{kv},d]\right)$$

#### SynOP 구현 객체 (`synop-compute/src/kv_compress_ops.rs`, `serving_attn.rs`, `synop-serve/src/exec/composable_kv/`)
- **`KvPoolKind` & `ObsWindowSelectParams`** (`kv_compress_ops.rs`): 1D 풀링 열거형(`Max`/`Avg`)과 선택 파라미터 묶음(`obs_window`, `num_sink_tokens`, `kv_budget`, `pool_kernel`, `pool_kind`, `scale`, `logit_softcap`, `shared_across_heads`)입니다.
- **`obs_window_attn_scores`, `pool1d_importance_scores`, `select_obs_window_indices`, `gather_kv_by_head_indices`** (`kv_compress_ops.rs`): GQA 평균 인과 관측-윈도우 어텐션 점수 `[H_kv, S]` 계산, 대칭 1D 풀링, 엄격 오름차순 결정론적 유지 인덱스 선택(공유 `[K]` 또는 헤드별 `[H_kv, K]`), 그리고 `[K, H_kv, D]`로의 밀집 KV 압축을 완결하는 Layer 1 CPU + CUDA NVRTC 파이프라인입니다.
- **`compute_head_retrieval_scores`, `reorder_weight_rows_by_heads`, `reorder_weight_cols_by_heads`** (`kv_compress_ops.rs`): 중간 문맥 어텐션 질량 `[H_kv]`($S_{\text{sink}} \le t_k < t_q - W_{\text{recent}}$)을 산출하는 Layer 1 DuoAttention 보정 프리미티브와, 무-gather 연속 검색/스트리밍 분할을 위한 dtype 보존(`F32`/`BF16`/`F16`) 헤드 순열 유틸리티입니다.
- **`paged_kv_block_minmax_reset`, `paged_kv_block_minmax_update`, `quest_block_sparse_scores`** (`kv_compress_ops.rs`): 락-프리 CUDA(`atomicCAS` 부동소수점 min/max) 및 CPU 물리 블록 경계 상자 유지 연산과 `[B, H_kv, max_blocks]`를 반환하는 정확 GQA 상계 블록 스코어러(범위 밖은 `-1e30`, 미색인 센티널은 `+1e30`)입니다.
- **`attention_sink_decode` & `attention_sink_decode_ex`** (`serving_attn.rs`): 고정 싱크 KV와 슬라이딩 윈도우 KV에 대해 `flash_attn_varlen`을 각각 실행하고 정확한 `cascade_merge_lse`로 병합하는 분리형 StreamingLLM 디코더(선택적 `logit_softcap` 지원)입니다.
- **`KvCompressionCodec`, `AttentionExecutionMode`, `RecurrentKvCacheMode`, `LayerKvConfig`, `ServingComboSpec`** (`composable_kv/spec.rs`): 5가지 실행 레이아웃(`FlashAttention`, `PagedAttention`, `AttentionSink`, `PagedAttentionSink`, `CascadePrefixPaged`)과 8가지 코덱(`F32`, `Int8PerToken`, `Fp8E4M3PerToken`, `TurboQuant2BitQjl`, `TurboQuant3BitFast`, `TurboQuant3BitQjl`, `TurboQuant4BitFast`, `TurboQuant4BitQjl`)을 직교 조합하는 매트릭스이며, 루프 깊이 모델용 `RecurrentKvCacheMode`(`PerLoop` vs `LastLoop`)와 이기종 `LayerKvConfig`(`qk_head_dim != v_head_dim`, 층별 `sliding_window`, `logit_softcap`, `attn_scale`)를 포함합니다.
- **`BlockSparseConfig`, `KvScorePoolMode`, `SnapKvConfig`, `FastKvTspConfig`, `KvPruningPolicy`** (`composable_kv/policy.rs`): 정확한 예산 불변식(`obs_window + num_sink_tokens <= kv_budget`, `target_tsp_len`, `effective_layer_prefill_kv_len`)을 검증하는 정책 설정 구조체입니다.
- **`DuoLayerHeadSpec`, `DuoHeadProfile`, `DuoSplitRuntime`** (`composable_kv/policy.rs`, `duo_cache.rs`): 층간 전역 검색 헤드 순위 산정(`from_scores`), GQA 쿼리 헤드 순서 확장(`q_head_order` / `inverse_q_head_order`), 무의존성 JSON 직렬화(`to_json` / `from_json`), 그리고 혼합 층에서만 `slice_dim`/`cat_dim`을 사용하는 연속 분할 서브-캐시 런타임(`ret_cache` + `str_cache`)입니다.
- **`ComposableKvCache`, `ComposableKvStats`, `OffloadedKvSequence`** (`composable_kv/cache.rs`): 모든 `ServingComboSpec` 조합, SnapKV/FastKV 프리필 프루닝, Quest 동적 블록 희소 디코딩(`set_block_sparse`), DuoAttention 보정 탭(`start_duo_calibration` / `finish_duo_calibration`) 및 분할 실행(`new_with_duo_profile`), Cascade 프리픽스 배칭(`attend_cascade_prefix_batch`), 추측 검증(`verify_layer_causal`) 및 롤백(`rewind_sequence`), D2D CoW `fork_sequence`, 호스트 선점 스왑(`offload_sequence_to_host` / `restore_sequence_from_host`)을 통합하는 Layer 5 서빙 KV 퍼사드입니다.

---

### 4.3 TurboQuant 및 1-Bit QJL 비편향 내적 잔차 보정

#### 논문 인용
- **QJL**: Amir Zandieh, Majid Daliri, Insu Han. *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*. AAAI 2025. [`arXiv:2406.03482`](https://arxiv.org/abs/2406.03482)
- **TurboQuant**: Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni. *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"*. ICLR 2026. [`arXiv:2504.19874`](https://arxiv.org/abs/2504.19874)

#### 핵심 통찰 및 수학적 정식화
데이터-비의존(data-oblivious) 온라인 벡터 양자화는 별도 보정 패스나 블록별 min/max 메타데이터 오버헤드를 제거합니다:
1. **직교 무작위 전처리**: 정규화 벡터 $u = x / \|x\|_2$에 직교 무작위 Hadamard 회전 $R = \frac{1}{\sqrt{D}} H_D D_{\text{sign}}$(레지스터 내 $O(D \log D)$ 고속 Walsh-Hadamard 변환, 정확한 $R^\top R = I$)을 적용하여 각 좌표가 근사적으로 i.i.d. $\mathcal{N}(0, 1/D)$ 분포를 따르게 만듭니다.
2. **1단계 — 최적 Lloyd-Max 스칼라 양자화 (PolarQuant)**: $u$의 회전된 좌표를 $1/\sqrt{D}$로 스케일된 정확한 가우시안 Max-Lloyd 중심점으로 2·3·4비트 양자화하며, 비트 패킹 코드와 단일 FP32 노름 $r = \|x\|_2$만 저장합니다.
3. **2단계 — 1-Bit QJL 비편향 내적 잔차 보정**: MSE-최적 양자화기는 키 벡터에서 내적 편향을 유발하므로, 단위 구면 잔차 $e = u - \hat{u}$를 독립 무작위 변환 $S$에 투영해 $\gamma = \|e\|_2$와 1비트 부호 $z = \operatorname{sign}(S e) \in \{\pm 1\}^D$를 저장합니다. 내적 추정량 $\hat{y} = r \left(\langle R q, \hat{u} \rangle + \gamma \sqrt{\frac{\pi}{2}}\frac{1}{D}\langle S q, z \rangle\right)$은 **엄격히 비편향(unbiased)**($\mathbb{E}[\hat{y}] = \langle q, x \rangle$)입니다.
4. **무-역회전(Zero-Inverse-Rotation) 디코드**: $R$의 직교성에 의해 $\langle q, k \rangle = \langle R_k q, R_k k \rangle$ 및 $\sum_j p_j v_j = R_v^\top \left(\sum_j p_j (R_v v_j)\right)$가 성립하므로, 쿼리를 한 번 회전한 뒤 모든 K/V 페이지를 회전 공간에서 직접 스코어링·누산하고 최종 리덕션 결과에만 역변환 $R_v^\top$를 1회 적용합니다.

#### SynOP 구현 객체 (`synop-compute/src/turboquant.rs`)
- **`TurboQuantBits`**: `from_u8`, `bits()`, `packed_bytes(head_dim)`을 제공하는 `#[repr(u8)]` 열거형(`Bits2 = 2`, `Bits3 = 3`, `Bits4 = 4`)입니다.
- **`TurboQuantConfig`**: 층별 양자화 설정(`bits_k`, `bits_v`, `enable_qjl_k`, 결정론적 SplitMix64 시드 `seed_k`, `seed_v`, `seed_qjl`)으로, 이름 지정 프리셋(`balanced_3bit_qjl`, `fast_3bit`, `ultra_2bit_qjl`, `high_4bit`, `for_layer`)과 정확한 `effective_bits_per_elem`, `compression_ratio_vs_bf16`을 제공합니다.
- **`LLOYD_MAX_2BIT`, `LLOYD_MAX_2BIT_THRESH`, `LLOYD_MAX_3BIT`, `LLOYD_MAX_3BIT_THRESH`, `LLOYD_MAX_4BIT`, `LLOYD_MAX_4BIT_THRESH`**: 사전 계산된 정확한 Max-Lloyd 가우시안 `N(0, 1)` 중심점 및 결정 경계(4, 8, 16 레벨) 상수입니다.
- **`validate_turboquant_head_dim`**: 레지스터 내 WHT 버터플라이 단계에 필요한 `[16, 512]` 범위의 2의 거듭제곱 `head_dim`을 강제합니다.
- **`TurboQuantPagedKvBuffers`**: `k_packed`, `v_packed`(`U8`), `k_norms`, `v_norms`(`F32`) 및 선택적 `k_qjl_signs`(`U8`, `[B_phys, blk, H_kv, D/8]`)·`k_qjl_gammas`(`F32`)를 소유하며 `allocate`와 `total_bytes`를 제공하는 물리 페이지드 풀입니다.
- **`turboquant_paged_kv_scatter`, `turboquant_paged_attention_splitk`, `turboquant_dequantize_slots`**: 물리 페이지로의 실시간 WHT 회전 + Lloyd-Max + QJL 스캐터, 패킹 페이지 위 무-역회전 Split-K FlashDecoding, 그리고 정확한 슬롯 역양자화를 수행하는 CPU + CUDA NVRTC 커널입니다.
- **`TurboQuantCompressedTensor`, `turboquant_quantize_kv`, `turboquant_dequantize_kv`**: 무복사 1-블록 재형성(`as_single_block_k_v`)을 통해 동일한 WHT + Lloyd-Max + QJL 커널을 공유하는 레이아웃-비의존 연속 압축 KV 표현(`packed`, `norms`, 선택적 `qjl_signs`/`qjl_gammas`)입니다.
- **`turboquant_flash_attention`, `turboquant_flash_attention_ex`, `turboquant_sink_attention`, `turboquant_sink_attention_ex`**: `sliding_window`와 `logit_softcap`을 지원하는 무-역회전 연속 TurboQuant FlashAttention과, 싱크 토큰은 정밀 FP32로 보존하고 슬라이딩 윈도우만 TurboQuant로 압축한 뒤 `cascade_merge_lse`로 병합하는 하이브리드 StreamingLLM Attention Sink × TurboQuant 커널입니다.

---

## 섹션 5: 선형 어텐션, 상태 공간 모델, 델타-규칙 RNN 및 테스트-타임 메모리

### 5.1 선형 어텐션, RetNet, GLA 및 MiniMax-01 Lightning Attention (가산형 및 게이트 감쇠)

#### 논문 인용
- **Linear Attention**: Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret. *"Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"*. ICML 2020. [`arXiv:2006.16236`](https://arxiv.org/abs/2006.16236)
- **RetNet**: Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, Furu Wei. *"Retentive Network: A Successor to Transformer for Large Language Models"*. 2023. [`arXiv:2307.08621`](https://arxiv.org/abs/2307.08621)
- **Gated Linear Attention (GLA)**: Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim. *"Gated Linear Attention Transformers with Hardware-Efficient Training"*. ICML 2024. [`arXiv:2312.06635`](https://arxiv.org/abs/2312.06635)
- **MiniMax-01 Lightning Attention**: MiniMax. *"MiniMax-01: Scaling Foundation Models with Lightning Attention"*. 2025. [`arXiv:2501.08313`](https://arxiv.org/abs/2501.08313)

#### 핵심 통찰 및 수학적 정식화
소프트맥스를 제거하면 행렬 곱의 결합법칙이 열리면서, 전체 이력을 고정 크기 행렬 상태 $S_t \in \mathbb{R}^{D_k \times D_v}$에 압축하여 $O(T)$ 시간 복잡도와 $O(1)$ 추론 메모리를 달성합니다:

$$S_t = \operatorname{Diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad y_t = S_t^\top q_t$$

- **StandardLinear**: 커널 특징 사상 $\phi(x) = \operatorname{ELU}(x) + 1$, $\alpha_t = \mathbf{1}$, $\beta_t = 1$.
- **RetNet**: 고정 다중 스케일 헤드별 기하 감쇠 $\gamma_h = 1 - 2^{-5 - h}$, $\beta_t = 1$.
- **GLA**: 데이터 의존 채널별 망각 게이트 $\alpha_t = \sigma(W_\alpha x_t) \in (0, 1)^{D_k}$와 게이트 RMSNorm 출력.
- **Lightning Attention**: 하이브리드 선형+GQA 스택에서 깊이 및 헤드 스케일 고정 지수 기울기 감쇠 $\gamma_{l,h} = \exp\!\left(-2^{-8(h+1)/H}\cdot\max(1 - l/L, 0.1)\right)$와 SiLU 활성 Q/K/V 및 게이트 RMSNorm 판독을 결합합니다.

#### SynOP 구현 객체 (`synop-nn/src/linear_attn/`, `synop-compute/src/specialized_ops.rs`, `SynOP-Serve/src/models/hybrid_sequence.rs`)
- **`LinearAttnRecurrenceMode`** (`crates/synop-compute/src/specialized_ops.rs`): `Additive`($S_t = \operatorname{Diag}(\alpha_t)S_{t-1} + \beta_t k_t v_t^\top$)와 `GatedDelta`($S_{\text{dec}} = \operatorname{Diag}(\alpha_t)S_{t-1},\ u_t = S_{\text{dec}}^\top k_{\text{erase},t},\ S_t = S_{\text{dec}} + \beta_t k_t(v_t - u_t)^\top$)를 구분하는 열거형입니다.
- **`linear_attention_recurrence`** (`crates/synop-compute/src/specialized_ops.rs`): `q/k [B, H, T, D_k]`(`1 <= D_k <= 256`), 선택적 분리 `k_erase`, `v [B, H, T, D_v]`, 스칼라 `[B, H, T, 1]` 또는 벡터 `[B, H, T, D_k]` 감쇠 `alpha`, `beta [B, H, T]`, 선택적 `init_state [B, H, D_k, D_v]`를 받아 `(y, final_state)`를 반환하는 통합 Layer 1 CPU + CUDA NVRTC 커널(`synop_s_linear_attn_fwd`)입니다.
- **`LinearAttentionVariant`** (`crates/synop-nn/src/linear_attn/mixer.rs`): `StandardLinear`, `RetNet`, `Gla`, `Mamba2Ssd`, `DeltaNet`, `Gdn`, `Gdn2`, `Kda`를 하나로 통합하는 8종 열거형입니다.
- **`SequenceMixerKind` & `SequenceMixer`** (`crates/synop-nn/src/linear_attn/mixer.rs`): `UniversalAttention`, `LinearAttention`, `SsmBlock`, `SparseAttentionBlock`이 동일하게 구현하는 dyn-호환 동등 클래스 SPI(`mixer_kind`, `d_model`, `is_recurrent_o1`, `recurrent_state_shape`, `forward_sequence_with_state`)입니다.
- **`LinearAttentionConfig` & `LinearAttention`** (`crates/synop-nn/src/linear_attn/layer.rs`): `Module + PortModule + SequenceMixer`(`PORT_STATE_IN` / `PORT_STATE_OUT` 및 전면 `ParamOverlay` 포함)를 구현하는 Layer 3 모듈로, 변형별 투영(`wq`, `wk`, 선택적 `wk_erase`, `wv`, 선택적 저랭크 `w_alpha_in`/`w_alpha_out`, 선택적 `w_beta`, 선택적 `w_g_in`/`w_g_out`, `out_norm`, `wo`), 디바이스 상주 L2 QK 정규화(`eps=1e-6`), `exp(-softplus(x))` 클램핑을 소유합니다.
- **`HybridSequenceBlock`** (`crates/synop-nn/src/linear_attn/mixer.rs`): `norm1`, `mixer: Arc<dyn SequenceMixer>`, `norm2`, SwiGLU FFN(`w_gate`, `w_up`, `w_down`)을 보유하는 다형 트랜스포머/하이브리드 블록으로, 단일 `PortModule` 인터페이스로 임의의 하이브리드 비율(예: 3:1 GDN:GQA, 3:1 KDA:MLA, Jamba/Zamba)을 조합합니다.
- **`LightningLinearLayer`** (`SynOP-Serve/src/models/hybrid_sequence.rs`): `q_proj`, `k_proj`, `v_proj`, `g_proj`, `o_proj`, `norm_w`, 깊이 스케일 `head_decay [num_heads]`를 보유하고 $O(1)$ 상태 이월로 순환 갱신을 실행하는 프로덕션 MiniMax-01/M1 층입니다.

---

### 5.2 Mamba (S6) 및 Mamba-2 상태 공간 이중성 (SSD)

#### 논문 인용
- **Mamba (S6)**: Albert Gu, Tri Dao. *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*. COLM 2024. [`arXiv:2312.00752`](https://arxiv.org/abs/2312.00752)
- **Mamba-2 (SSD)**: Tri Dao, Albert Gu. *"Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality"*. ICML 2024. [`arXiv:2405.21060`](https://arxiv.org/abs/2405.21060)

#### 핵심 통찰 및 수학적 정식화
- **Mamba (선택적 SSM / S6)**: LTI SSM 파라미터를 입력 의존 투영 $(\Delta_t, B_t, C_t)$로 대체하고 영차 홀드(ZOH) $\bar{A}_t = \exp(\Delta_t A)$, $\bar{B}_t = \Delta_t B_t$로 이산화해 선택적 순환 $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t^\top h_t + D x_t$를 구성하며, 앞에 짧은 인과 깊이별 `Conv1d + SiLU`를 두고 뒤에 SiLU 곱셈 게이팅을 연결합니다.
- **Mamba-2 (상태 공간 이중성, SSD)**: 스칼라-항등 구조화 SSM($A_t = a_t I$)이 $N$-반분리(semiseparable) 행렬 위의 마스킹 선형 어텐션과 수학적으로 쌍대(dual)임을 증명하여, 텐서 코어 청크별 행렬 곱셈과 통합 가산 선형 어텐션 순환(`alpha = exp(-softplus(g))`, `beta = softplus(dt)`)으로 직접 실행할 수 있게 합니다.

#### SynOP 구현 객체 (`synop-compute`, `synop-nn`, `synop-serve`, `SynOP-Serve`)
- **`ssm_scan` & `ssm_scan_bwd`** (`crates/synop-compute/src/specialized_ops.rs`): `synop-math::Tape`에 통합되어 `(y, h_states)`와 해석적 역전파 `(dx, da, db, dc)`를 반환하는 범용 CPU + CUDA 선택적 스캔(`n_state <= 32`)입니다.
- **`mamba1_s6_fwd`, `mamba2_ssd_fwd`, `mamba3_fwd`, `s4_fwd`, `lmu_fwd`, `hippo_matrix`** (`crates/synop-compute/src/ops.rs`): Mamba-1 S6(`N <= 64`, 선택적 `d_skip` 및 `z_gate`), Mamba-2 SSD(`N <= 256`, `(out, final_state)` 반환), Mamba-3(5D MIMO 지수-사다리꼴 + 복소 RoPE 상태), S4 복소 대각 전역 FFT 합성곱(CUDA `cuFFT`), Legendre Memory Unit(`lmu_fwd`), HiPPO(`"legs"`/`"legt"`) 상태 행렬 생성을 포괄하는 전용 Layer 1 CPU + CUDA 커널입니다.
- **`causal_conv1d_silu`** (`crates/synop-compute/src/hybrid_ops.rs`): CPU 및 CUDA NVRTC에서 `[B, C, K-1]` 링 버퍼 `conv_state`를 제자리 갱신하는 통합 프리필 / 청크 프리필 / $O(1)$ 디코드 깊이별 인과 Conv1d + SiLU 커널(`x [B, C, S]`, `weight [C, K]` 또는 `[C, 1, K]`, `K >= 2`)입니다.
- **`SsmBlock`** (`crates/synop-nn/src/specialized.rs` & `linear_attn/mixer.rs`): `Module + UnaryModule + PortModule + SequenceMixer`(`SequenceMixerKind::StateSpaceModel`, `is_recurrent_o1() == true`)를 구현하는 Layer 3 선택적 SSM 모듈(`w_a`, `w_b`, `w_c`, `w_out`)입니다.
- **`parallel_associative_scan` & `parallel_associative_scan_bwd`** (`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`): CPU 및 CUDA NVRTC(`synop_parallel_assoc_scan_f32`)에서 결합 연산자 $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\ a_2 b_1 + b_2)$를 이용해 일반 선형 순환 $h_t = a_t h_{t-1} + b_t$을 계산하는 Blelloch 작업-효율 트리-병렬 프리픽스 스캔과 정확한 역모드 역전파입니다.

---

### 5.3 DeltaNet, Gated DeltaNet (GDN), DeltaProduct, Kimi Delta Attention (KDA) 및 RWKV-7 "Goose"

#### 논문 인용
- **DeltaNet**: Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim. *"Parallelizing Linear Transformers with the Delta Rule over Sequence Length"*. NeurIPS 2024. [`arXiv:2406.06484`](https://arxiv.org/abs/2406.06484)
- **Gated DeltaNet (GDN)**: Songlin Yang, Jan Kautz, Ali Hatamizadeh. *"Gated Delta Networks: Improving Mamba2 with Delta Rule"*. ICLR 2025. [`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464)
- **DeltaProduct**: Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi. *"DeltaProduct: Increasing the Expressivity of DeltaNet Through Products of Householders"*. 2025. [`arXiv:2502.10297`](https://arxiv.org/abs/2502.10297)
- **Kimi Linear / Kimi Delta Attention (KDA)**: Kimi Team (Moonshot AI). *"Kimi Linear: An Expressive, Efficient Attention Architecture"*. 2025. [`arXiv:2510.26692`](https://arxiv.org/abs/2510.26692)
- **RWKV**: Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Stella Biderman, et al. *"RWKV: Reinventing RNNs for the Transformer Era"*. EMNLP 2023. [`arXiv:2305.13048`](https://arxiv.org/abs/2305.13048)
- **RWKV-7 "Goose"**: Bo Peng, Ruichong Zhang, Daniel Goldstein, Eric Alcaide, Haowen Hou, Janna Lu, et al. *"RWKV-7 "Goose" with Expressive Dynamic State Evolution"*. 2025. [`arXiv:2503.14456`](https://arxiv.org/abs/2503.14456)

#### 핵심 통찰 및 수학적 정식화
가산형 선형 어텐션은 새 키-값 쌍이 기존 $S_t$ 위에 단순 누적되므로 연상 기억 간섭에 시달립니다. **델타-규칙 선형 RNN**은 일반화 Householder 전이를 통해 표적 소거 및 오차 주도 기억 갱신을 수행합니다:

$$S_{\text{dec}} = \operatorname{Diag}(\alpha_t)\, S_{t-1}, \qquad S_t = S_{\text{dec}}\!\left(I - \beta_t k_{\text{erase},t} k_t^\top\right) + \beta_t v_t k_t^\top = S_{\text{dec}} + \beta_t \left(v_t - S_{\text{dec}}^\top k_{\text{erase},t}\right) k_t^\top$$

- **DeltaNet**: $\alpha_t = 1$, $k_{\text{erase}} = k$(L2 정규화), $\beta_t \in (0, 2)$로 완전 반사($\beta = 2$)와 정확 소거($\beta = 1$)를 모두 허용합니다.
- **Gated DeltaNet (GDN)**: Mamba-2의 스칼라 헤드 망각 게이트 $g_t = -\exp(A_{\log})\,\operatorname{softplus}(a_t + \text{dt\_bias})$, $\alpha_t = \exp(g_t)$를 델타 규칙 및 Grouped-Value Attention($H_v / H_k$)과 결합합니다.
- **DeltaProduct**: 토큰당 $n_h \ge 1$회의 순차 랭크-1 Householder 마이크로 스텝($H_t = \prod_{j=1}^{n_h} (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$)과 선택적 음수 고유값(`allow_neg_eigval => beta = 2 * sigmoid(b)`)을 적용해 $\mathsf{TC}^0$ 상태 추적 한계를 넘어섭니다.
- **Kimi Delta Attention (KDA)**: 정밀 저랭크 채널별 감쇠 $\alpha_t = \exp(-\operatorname{softplus}(W_b\,\operatorname{SiLU}(W_a x_t))) \in (0,1)^{D_k}$, $\beta_t \in (0, 1)$, L2 정규화 Q/K, 저랭크 SiLU 출력 게이팅을 도입하며 MLA와 3:1로 조합됩니다.
- **RWKV-7 "Goose" 및 GDN-2**: 채널별 감쇠와 분리형 소거/대체 키($k_{\text{erase},t} \neq k_t$)로 델타 전이를 일반화하여 스텝당 $O(1)$ 메모리로 모든 정규 언어를 인식할 수 있음을 증명합니다.

#### SynOP 구현 객체 (`synop-compute`, `synop-nn`, `synop-serve`, `SynOP-Serve`)
- **`gated_deltanet_recurrence`** (`crates/synop-compute/src/hybrid_ops.rs`): GVA(`H_v % H_k == 0`), 융합 L2 정규화(`eps = 1e-6`), `q / sqrt(D_k)`, $g = -\exp(a_{\log})\operatorname{softplus}(a + \text{dt\_bias})$, $\beta = \sigma(b)$, 그리고 제자리 FP32 상태 갱신 `[B, H_v, D_k, D_v]`를 지원하는 정확 CPU + CUDA NVRTC Gated DeltaNet 커널입니다.
- **`gated_deltaproduct_recurrence`** (`crates/synop-compute/src/hybrid_ops.rs`): 5D `k [B, S, n_h, H_k, D_k]`와 `v [B, S, n_h, H_v, D_v]` 위에서 토큰당 `n_h >= 1` 마이크로 스텝, `allow_neg_eigval`(`beta = 2 * sigmoid(b)` vs `sigmoid(b)`), GVA, 제자리 FP32 상태 `[B, H_v, D_k, D_v]` 갱신을 실행하는 정확 CPU + CUDA NVRTC Householder-곱 커널입니다.
- **`adaptive_delta_state_update`** (`crates/synop-compute/src/hybrid_ops.rs`): 루프/적응형 델타 상태를 위해 수치적으로 클램핑된 softplus로 $\text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$를 계산하는 융합 CPU + CUDA 커널입니다.
- **`delta_seq_fwd` & `gdp_fwd`** (`crates/synop-compute/src/ops.rs`): `DeltaSeqMode`(`GLA`, `GatedDeltaNet`, `KDA`, `ComplexKDA`, `SolarDelta`, `Muir`) 및 랭크-$n_h$ `gdp_fwd`를 포괄하는 범용 Layer 1 디스패처입니다.
- **`LinearAttentionVariant::{DeltaNet, Gdn, Gdn2, Kda}`** (`crates/synop-nn/src/linear_attn/`): L2 QK 정규화, 분리형 `wk_erase`(`Gdn2` / RWKV-7), 저랭크 `w_alpha_in -> w_alpha_out` 및 `w_g_in -> w_g_out`(`Kda`), `beta` 스케일링을 `linear_attention_recurrence(GatedDelta)`에 직접 연결하는 구체 Layer 3 구성입니다.
- **`PureRecurrentVariant` & `PureRecurrentConfig`** (`SynOP-Serve/src/models/pure_recurrent.rs`): 토큰-시프트 WKV / 분리형 키 RWKV-7 Goose와 `ReLU^2` ChannelMix를 포함하여 8종 순수 순환 변형(`Mamba1`, `Mamba2`, `Rwkv`, `Rwkv6`, `Rwkv7`, `Gla`, `RetNet`, `DeltaNet`)을 포괄하는 무-KV-캐시 서빙 모델 계열입니다.
- **`RecurrentLayerState`, `RecurrentSeqSnapshot`, `OffloadedRecurrentSequence`, `RecurrentStatePool`** (`crates/synop-serve/src/exec/composable_kv/recurrent_pool.rs`): 층별 `conv_state [1, conv_dim, conv_window]`와 `rec_state [1, num_v_heads, head_k_dim, head_v_dim]`를 관리하고, 추측 디코드 롤백용 스트림 정렬 CoW `snapshot`/`restore` 및 트랜잭션 D2H/H2D 선점 스왑(`offload_sequence_to_host` / `restore_sequence_from_host`)을 제공하는 모델-비의존 Layer 5 $O(1)$ 상태 풀입니다.
- **`RecurrentStateKind`, `StateSlotHandle` (16B POD), `StateSnapshotToken` (32B POD), `HybridSequenceState`, `PagedStatePool`** (`crates/synop-serve/src/core/state_and_online.rs`): `SsmMambaSsd`, `LinearAttnFastWeight`, `RnnLstmGru`, `SpikingLifAlif`, `HybridKvPlusSsm`, `HybridKvPlusSnn` 전반에서 Layer 4 `ModelStateSlot`을 감싸고 $O(1)$ `Arc` CoW 스냅샷(`0B` HBM 복사)을 제공하는 ABA 세대 번호 보호 코어 Layer 5 상태 풀입니다.

---

### 5.4 Test-Time Training (TTT-Linear) 및 Titans 고속 가중치 신경 메모리

#### 논문 인용
- **TTT**: Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, Carlos Guestrin. *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"*. ICML 2025. [`arXiv:2407.04620`](https://arxiv.org/abs/2407.04620)
- **Titans**: Ali Behrouz, Peilin Zhong, Vahab Mirrokni. *"Titans: Learning to Memorize at Test Time"*. NeurIPS 2025. [`arXiv:2501.00663`](https://arxiv.org/abs/2501.00663)

#### 핵심 통찰 및 수학적 정식화
문맥을 고정 선형 벡터나 외적 행렬로 압축하는 대신, TTT와 Titans는 순환 은닉 상태 자체를 **고속 신경망 가중치(fast neural network weights)** $(W_t, b_t)$로 취급하여 추론 시점에 자기지도 미니배치 경사 하강법으로 재구성 오차 $\ell(W, b; x_k, x_v) = \frac{1}{2}\|x_k W + b - x_v\|_2^2$를 실시간 최소화합니다:

$$W_{\text{next}} = W_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r\, x_{k,r}^\top \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right), \qquad b_{\text{next}} = b_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right)$$

$$y_r = x_{q,r} + \operatorname{LayerNorm}\!\left(x_{q,r} W_{\text{next}} + b_{\text{next}}\right)$$

#### SynOP 구현 객체 (`synop-compute`, `synop-nn`)
- **`ttt_linear_inner_step`** (`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`): 토큰별 적응 학습률 `eta [M]`을 적용해 `(w_fast [D, D], b_fast [D])` 위에서 1회 미니배치(`[M, D]`) 내부 루프 SGD 스텝과 LayerNorm-잔차 쿼리 판독을 수행하고 `(output, w_fast_next, b_fast_next)`를 반환하는 Layer 1 CPU + 융합 CUDA NVRTC 커널(`synop_ttt_fast_weight_update_f32` + `synop_ttt_query_ln_residual_f32`)입니다.
- **`TttLinearBlock`** (`crates/synop-nn/src/scientific.rs`): `wk`, `wv`, `wq`, `w_lr`(토큰별 $\eta_t = \text{base\_lr} \cdot \sigma(\text{lr\_logits}_t)$ 출력), `wo`, 메타-학습 초기 고속 가중치 `w_fast_init [D, D]`·`b_fast_init [D]`, 그리고 `norm: RmsNorm`을 보유하는 Layer 3 `Module + PortModule`입니다. `forward_adapt_with_overlay`는 `[seq_len, hidden_size]`를 `mini_batch_size` 윈도우로 분할해 `ttt_linear_inner_step`으로 `(w_fast, b_fast)`를 반복 적응시키고 `(residual_out, final_w_fast, final_b_fast)`를 반환합니다.

---

## 섹션 6: 잔차 고속도로, 조건부 메모리 및 동적 청킹

### 6.1 Hyper-Connections (HC), Birkhoff 다양체 mHC, Raon-mHC, Gated Residual 및 Attention Residuals (AttnRes)

#### 논문 인용
- **Hyper-Connections (HC)**: Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, Xun Zhou (ByteDance Seed). *"Hyper-Connections"*. ICLR 2025. [`arXiv:2409.19606`](https://arxiv.org/abs/2409.19606)
- **Manifold-Constrained Hyper-Connections (mHC)**: DeepSeek-AI. *"mHC: Manifold-Constrained Hyper-Connections"*. 2025. [`arXiv:2512.24880`](https://arxiv.org/abs/2512.24880)
- **KRAFTON Raon-mHC**: KRAFTON AI. *"Raon-1 / Raon-mHC Closed-Form Helmert-Radial Birkhoff Parameterization"*. 공식 오픈 릴리스. [`github.com/krafton-ai/Raon-1-mini`](https://github.com/krafton-ai/Raon-1-mini) · [`huggingface.co/KRAFTON/Raon-1-mini`](https://huggingface.co/KRAFTON/Raon-1-mini)
- **Attention Residuals (AttnRes)**: Kimi Team (Moonshot AI). *"Attention Residuals"*. 2026. [`arXiv:2603.15031`](https://arxiv.org/abs/2603.15031)

#### 핵심 통찰 및 수학적 정식화
- **Hyper-Connections**: 단일 잔차 스트림 $x \in \mathbb{R}^{D}$를 $n$개의 병렬 분기 $X \in \mathbb{R}^{n \times D}$로 확장하고 학습된 사전 축약 $\alpha_{\text{pre}}$, 분기 간 혼합 행렬 $H \in \mathbb{R}^{n \times n}$, 사후 주입 가중치 $\beta_{\text{post}}$를 적용합니다:

$$u = \sum_{j=1}^n \alpha_{\text{pre}, j} X_j, \qquad X'_i = \sum_{j=1}^n H_{ij} X_j + \beta_{\text{post}, i}\, F(u)$$

- **mHC (Birkhoff 다면체 제약)**: 무제약 $H$는 항등 보존성을 깨뜨려 깊이에 따라 신호 노름을 폭발시킵니다. $H \in \mathcal{B}_n$(이중 확률 행렬: $H_{ij} \ge 0$, $H \mathbf{1} = \mathbf{1}$, $\mathbf{1}^\top H = \mathbf{1}^\top$)으로 제약하면 스펙트럼 노름 $\|H\|_2 \le 1$과 정확한 볼록 보존이 보장됩니다:
  - **DeepSeek-V4 Sinkhorn-Knopp**: $\exp(M - \max M)$에 대해 행·열 정규화를 $K$회 교대 반복합니다.
  - **KRAFTON Raon Helmert-Radial (무반복 정확 닫힌 해)**: $(n \times (n-1))$ 직교 **Helmert 기저** $Q$($Q^\top \mathbf{1} = 0$, $Q^\top Q = I_{n-1}$)를 구성해 무제약 행렬 $Z \in \mathbb{R}^{(n-1)\times(n-1)}$을 정확한 영합(zero-sum) 섭동 $E = Q Z Q^\top$으로 사상하고, 엄격히 양수인 내부 중심 $B = \frac{1}{2}(I + \frac{1}{n}\mathbf{1}\mathbf{1}^\top)$ 주위에서 $\rho = \max(0, \max_{i,j} -E_{ij}/B_{ij})$로 방사 축소하여 $\Phi = B + \frac{E}{1+\rho} \in \mathcal{B}_n$을 얻은 뒤, $\gamma = \sigma(\eta)$로 항등 행렬과 혼합($H = (1 - \gamma)I + \gamma\Phi$)합니다.
- **Attention Residuals (Full & Block AttnRes)**: 균일한 $+1$ 깊이 누적을 학습된 의사-쿼리 $w_l \in \mathbb{R}^D$ 기반의 깊이-축 소프트맥스 어텐션으로 대체하여 PreNorm 희석을 해소합니다:

$$h_l = \sum_i \operatorname{softmax}_i\!\left(\frac{\langle w_l,\ \operatorname{RMSNorm}(v_i)\rangle}{\sqrt{D}}\right) v_i$$

  Block AttnRes는 매 $B_{\text{blk}}$층마다 누적 합을 블록 요약으로 봉인해 깊이 메모리를 $O(L)$ 대신 $O(N_{\text{blocks}})$로 제한합니다.

#### SynOP 구현 객체 (`synop-compute/src/frontier_ops.rs`, `synop-nn/src/connections.rs`)
- **`mhc_branch_mix_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): 호스트 왕복 없이 `[N, n_branches, D]` 위에서 `out[t, i, d] = sum_j H[i, j] * streams[t, j, d] + beta_post[i] * sub_out[t, d]`를 실행하는 융합 CPU + CUDA NVRTC 커널(`synop_mhc_branch_mix_fwd`)입니다.
- **`ResidualStreamState`** (`crates/synop-nn/src/connections.rs`): `Single(DenseTensor)`, `MultiBranch { streams, batch, seq_len, num_branches, d_model }` (`init_multi_branch` / `multi_branch_init_fwd`로 디바이스 초기화), 그리고 `DepthHistory { current, block_summaries, partial_block, layers_in_current_block, block_size }` (`init_depth_history`)를 지원하는 태그드 상태 컨테이너입니다.
- **`BirkhoffProjector`** (`crates/synop-nn/src/connections.rs`): 두 가지 구체 구현을 갖춘 개방형 SPI(`method_name`, `num_branches`, `param_len`, `project(&[f32]) -> Vec<f32>`)입니다:
  - **`SinkhornKnoppProjector`**: $n^2$개 원시 파라미터 위 안정화 반복 Sinkhorn-Knopp(`"mhc_sinkhorn_knopp"`).
  - **`RaonHelmertRadialProjector`** + **`build_helmert_basis`** + **`RaonProjectionDetail`**: $(n-1)^2$개 파라미터 위 정확한 닫힌 해 무반복 Birkhoff 투영기(`"mhc_raon_helmert_radial"`)로, `(H, Phi, E, rho, gamma)`를 반환하는 `project_detailed`를 노출합니다.
- **`ResidualConnection`** (`crates/synop-nn/src/connections.rs`): 6가지 모드를 포괄하는 5개 구체 구현을 가진 개방형 SPI(`connection_name`, `num_branches`, `prepare_sublayer_input`, `merge_sublayer_output`, `merge_sublayer_output_with_overlay`, `collapse_to_single`, 파라미터 인트로스펙션)입니다:
  - **`StandardResidual`**: 고전 단일 스트림 `x + F(x)`.
  - **`HyperConnection`**: 무제약 $n$-분기 확장 잔차 스트림.
  - **`ManifoldHyperConnection`**: `Arc<dyn BirkhoffProjector>`(`new_sinkhorn` / `new_raon_helmert`)로 파라미터화되고 심플렉스 정규화 `alpha_pre_logits` 및 `2 * sigmoid(beta_post_logits)`를 사용하는 Birkhoff 제약 mHC.
  - **`GatedResidualConnection`**: 완만하게 평활화된 이중 확률 기저 `0.85 I + (0.15/n) 11^T`와 토큰별 동적 `gate_proj: Linear`를 결합해 디바이스 상주 `gated_residual_mix_fwd`(`ParamOverlay` 완전 지원)로 실행하는 $n$-분기 확장 스트림.
  - **`AttentionResidualConnection`**: 호스트 텐서 판독 없이 `copy_async`로 깊이 후보를 디바이스에 적재하고 `attn_res_depth_mix_fwd`를 실행하는 통합 Full(`full_attn_res`, `block_size = 1`) 및 Block(`block_attn_res`, `block_size >= 2`) AttnRes.

---

### 6.2 Engram 조건부 메모리 ($O(1)$ 정적 N-Gram 조회)

#### 논문 인용
- **Engram**: Xin Cheng, Wangding Zeng, Damai Dai, Qinyu Chen, Bingxuan Wang, Zhenda Xie, et al. (DeepSeek-AI & Peking University). *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"*. 2026. [`arXiv:2601.07372`](https://arxiv.org/abs/2601.07372)

#### 핵심 통찰 및 수학적 정식화
MoE의 *조건부 연산(conditional computation)*에 상보적으로, **Engram**은 정적 언어·사실 패턴을 위한 네이티브 $O(1)$ *조건부 메모리 조회(conditional memory lookup)*를 제공합니다:
1. **토크나이저 정규화**: 대소문자, 공백, 토크나이저 접두 변형(`Ġ`, `▁`)을 정규 토큰 ID로 통합해 의미적으로 동등한 N-gram이 테이블 슬롯을 공유하도록 합니다.
2. **멀티-헤드 소수-버킷 N-Gram 해싱**: 서로 다른 소수 버킷 크기를 가진 $K$개의 독립 헤드로 후행 $n$-gram($n \in \{2, 3, \dots\}$)을 해싱해 충돌을 억제하고 조회 임베딩 $e_t = \frac{1}{K}\sum_{h=1}^K E[\text{hash}_h(c_{t-n+1..t})]$를 평균합니다.
3. **문맥 인식 메모리 게이트**: 지역 문맥이 정적 N-gram 사전 지식과 충돌할 때 RMSNorm 내적 게이팅으로 조회 메모리를 억제합니다:

$$g_t = \sigma\!\left(\frac{\langle \operatorname{RMSNorm}(h_t),\ \operatorname{RMSNorm}(W_k e_t)\rangle}{\sqrt{D}}\right), \qquad h'_t = h_t + g_t \cdot (W_v e_t)$$

해시 주소가 순수하게 토큰 ID에만 의존하므로, 수 GB 규모의 정적 테이블을 호스트/CXL DRAM(`HostOffload`)에 상주시키고 결정론적 무-VRAM 프리페치로 활용할 수 있습니다.

#### SynOP 구현 객체 (`synop-compute/src/frontier_ops.rs`, `synop-nn/src/engram.rs`)
- **`engram_multihead_lookup_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): `table [E, d_mem]`과 `indices [T, K] (I32)` 위에서 경계 검사 포함 멀티-헤드 테이블 gather 및 $1/K$ 평균을 수행하는 CPU + CUDA NVRTC 커널(`synop_engram_multihead_lookup_fwd`)입니다.
- **`TokenCanonicalizer` & `LutTokenCanonicalizer`** (`crates/synop-nn/src/engram.rs`): 공백/`Ġ`/`▁` 제거 및 ASCII 소문자화를 수행하는 개방형 SPI 및 사전 계산 LUT 정규화기(`from_vocab_surfaces`, `identity`, `unique_canonical_count`)입니다.
- **`MultiHeadNgramHasher`** (`crates/synop-nn/src/engram.rs`): 연속된 고유 소수 버킷 크기(`next_prime(base_buckets + h * 7)`)와 평탄 테이블 오프셋을 배정하고 `hash_sequence`에서 BOS 패딩 센티널을 깔끔하게 처리하는 결정론적 $O(T \cdot K)$ 다차 N-gram 해셔입니다.
- **`MemoryTableResidency`, `EngramConfig`, `EngramMemoryBlock`** (`crates/synop-nn/src/engram.rs`): `DeviceHbm`(HBM 상주 CUDA gather)과 `HostOffload`(`permanent_table_device_bytes() == 0`, 호스트 RAM에서 활성 배치 행만 gather)를 모두 지원하는 Layer 3 `Module + PortModule`(`PORT_HIDDEN`, `PORT_TOKEN_IDS`)입니다. `w_k`, `w_v`, `norm_h`, `norm_k`를 소유하고 `ParamOverlay`를 전파하며 `engram_context_gate_fwd`로 디바이스 상주 문맥 게이팅을 실행합니다.

---

### 6.3 H-Net: 토크나이저 없는 동적 청킹 계층 네트워크

#### 논문 인용
- **H-Net**: Sukjun Hwang, Brandon Wang, Albert Gu. *"Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"*. 2025. [`arXiv:2507.07955`](https://arxiv.org/abs/2507.07955)

#### 핵심 통찰 및 수학적 정식화
고정 BPE 토크나이저를 원시 UTF-8 바이트 위에서 종단간 학습되는 계층적 분할로 대체합니다:
1. **바이트 인코더**: 세밀한 $O(S)$ 순환 인코더(GDN/KDA `LinearAttention` 또는 SSM)가 원시 바이트를 문맥 표현 $h_t$로 사상합니다.
2. **코사인-비유사도 경계 라우터**: 인접 표현으로부터 청크 시작 확률 $p_t = \frac{1}{2}\!\left(1 - \cos(W_q h_t,\ W_k h_{t-1})\right)$을 예측해 경계 비트 $b_t = \mathbb{I}[p_t \ge \tau]$($b_0 = 1$)를 출력합니다.
3. **가변 길이 패킹 및 메인 백본**: 경계 위치만 추출해 `cu_seqlens`로 색인된 무패딩 가변 길이 청크 `[total_chunks, D_main]`을 구성하고, `flash_attn_varlen`으로 고용량 트랜스포머 백본을 실행합니다.
4. **EMA 평활화 및 신뢰도 가중 디청킹**: 청크 출력을 $\bar{z}_m = p_m z_m + (1 - p_m)\bar{z}_{m-1}$로 평활화한 뒤 직통(straight-through) 신뢰도 가중치 $c_t = b_t p_t + (1 - b_t)(1 - p_t)$로 바이트 해상도에 브로드캐스트하여 인코더 잔차 $h_t + c_t \bar{z}_{m(t)}$에 더하고 세밀한 바이트 디코더로 복원합니다.

#### SynOP 구현 객체 (`synop-nn/src/hnet.rs`)
- **`HNetConfig`**: `byte_level_default`를 제공하는 설정 구조체(`d_byte`, `d_main`, `n_main_heads`, `n_main_kv_heads`, `d_ff_byte`, `d_ff_main`, `boundary_threshold`, `norm_eps`)입니다.
- **`DynamicChunkRouter`**: `wq`, `wk`(`Linear`)와 클램핑된 `threshold`를 보유하며 `Module`과 `synop_math::cosine_similarity_f64` 기반 `route` -> `(probs: Vec<f32>, mask: Vec<bool>)`를 구현합니다.
- **`HNetRaggedBackbone`**: Layer 1 `flash_attn_varlen(VarlenFlashAttnParams::causal)`을 통해 패딩 없는 가변 길이 `[total_chunks, d_main]` 청크 위에서 네이티브로 동작하는 완전한 GQA 트랜스포머 + SwiGLU 블록(`norm1`, `wq/wk/wv/wo`, `norm2`, `w_gate/w_up/w_down`)입니다.
- **`HNetBlock`**: `byte_embed [256, d_byte]`, `byte_encoder: HybridSequenceBlock`(GDN `LinearAttention`), `router`, `up_proj`, `main_backbone`, `down_proj`, `byte_decoder: HybridSequenceBlock`을 소유하는 종단간 `Module + PortModule`입니다. 토크나이저 없는 원시 UTF-8 입력용 `embed_utf8_batch`, `forward_hnet_with_overlay`, 출력 포트 `PORT_CHUNK_RATIOS`를 노출합니다.

---

## 섹션 7: 조합형 희소 Mixture-of-Experts (MoE)

### 7.1 Switch, ST-MoE, MegaBlocks, Mixtral, DeepSeekMoE, 무보조손실 균형화 및 LatentMoE

#### 논문 인용
- **Switch Transformers**: William Fedus, Barret Zoph, Noam Shazeer. *"Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"*. JMLR 2022. [`arXiv:2101.03961`](https://arxiv.org/abs/2101.03961)
- **ST-MoE (Router Z-Loss)**: Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, William Fedus. *"ST-MoE: Designing Stable and Transferable Sparse Expert Models"*. 2022. [`arXiv:2202.08906`](https://arxiv.org/abs/2202.08906)
- **MegaBlocks (Dropless MoE)**: Trevor Gale, Deepak Narayanan, Cliff Young, Matei Zaharia. *"MegaBlocks: Efficient Sparse Training with Mixture-of-Experts"*. MLSys 2023. [`arXiv:2211.15841`](https://arxiv.org/abs/2211.15841)
- **Mixtral of Experts**: Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, et al. (Mistral AI). *"Mixtral of Experts"*. 2024. [`arXiv:2401.04088`](https://arxiv.org/abs/2401.04088)
- **DeepSeekMoE**: Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, et al. (DeepSeek-AI). *"DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models"*. ACL 2024. [`arXiv:2401.06066`](https://arxiv.org/abs/2401.06066)
- **Auxiliary-Loss-Free Load Balancing**: Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, Damai Dai (DeepSeek-AI). *"Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts"*. 2024. [`arXiv:2408.15664`](https://arxiv.org/abs/2408.15664)
- **LatentMoE (NVIDIA Nemotron 3)**: Pradeep Elango et al. (NVIDIA). *"LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts"*. 2026. [`arXiv:2601.18089`](https://arxiv.org/abs/2601.18089)

#### 핵심 통찰 및 수학적 정식화
SynOP은 전체 MoE 설계 공간을 **6개의 직교 SPI**로 분해하여 모든 주요 라우팅·안정화·디스패치·압축 기법을 포괄합니다:
- **친화도 및 선택**: 라우터 친화도 $s_{t,e} = \operatorname{softmax}(W_g x_t)_e$(Mixtral/Switch) 또는 $\sigma(W_g x_t)_e$(DeepSeek-V3)를 계산하며, 선택적으로 각 그룹의 상위-2 친화도 합으로 선별된 상위 `topk_groups` 전문가 그룹 안에서만 Top-$K$를 선택(`GroupLimitedTopK`)하여 노드 간 전문가 병렬화(EP) 통신량을 상한 제한합니다.
- **무보조손실 부하 균형화(Auxiliary-Loss-Free Load Balancing)**: 비미분 전문가별 바이어스 $b_e$를 *오직* Top-$K$ 선택 단계($s_{t,e}^{\text{sel}} = s_{t,e} + b_e$)에만 더하고 출력 게이트 가중치는 바이어스 없는 $s_{t,e}$로만 계산하며, 매 스텝 후 주 손실 그래디언트를 교란하지 않고 $b_e \leftarrow \operatorname{clamp}(b_e + \gamma\,\operatorname{sign}(\bar{L} - L_e))$로 갱신합니다.
- **상보적 손실**: Switch 전역 부하 균형 손실 $\mathcal{L}_{\text{switch}} = E \sum_e f_e P_e$, DeepSeek-V3 상보 시퀀스별 균형 손실 $\mathcal{L}_{\text{seq}}$, ST-MoE 라우터 Z-손실 $\mathcal{L}_z = \frac{1}{T}\sum_t (\operatorname{logsumexp}(z_t))^2$를 지원합니다.
- **세분화 + 공유 전문가**: 상시 활성 공유 전문가(`SharedExpertBranch`, 선택적 시그모이드 게이팅)와 세분화 라우팅 SwiGLU 전문가를 무손실(MegaBlocks 가변 길이 연속 슬라이스) 또는 엄격 용량 계수 $\lceil c \cdot T \cdot K / E \rceil$ 아래에서 실행합니다.
- **LatentMoE 병목**: 전문가 실행 및 EP All-to-All 직전에 $W_{\text{down}}: D \to d_{\text{lat}}$(선택적 `RmsNorm` 포함)로 토큰을 축소 투영하고 이후 $W_{\text{up}}: d_{\text{lat}} \to D$로 복원하여 통신량과 전문가 가중치 대역폭을 $D / d_{\text{lat}}$배 절감합니다.

#### SynOP 구현 객체 (`synop-compute`, `synop-nn/src/moe/`)
- **`moe_topk_permute_fwd` & `moe_unpermute_combine_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): 토큰을 전문가별 연속 버킷 `[M, D]`로 패킹하고 가중 전문가 출력을 `[T, D]`로 원자적 누적(CUDA `atomicAdd`)하는 CPU + CUDA NVRTC 희소 gather/scatter 커널입니다.
- **`moe_topk_router`, `moe_swiglu_ffn`, `latent_moe_ffn`, `moe_load_balance_loss`, `moe_update_router_bias`** (`crates/synop-compute/src/ops.rs`): 바이어스 포함 Softmax/Sigmoid 라우팅, 그룹 SwiGLU FFN, 선택적 잠재 RMSNorm을 갖춘 LatentMoE 하향/상향 투영, Switch 균형 손실, 부호 기반 바이어스 갱신을 수행하는 융합 Layer 1 CPU + CUDA MoE 커널입니다.
- **`MoeTokenProjector`, `IdentityProjector`, `LatentBottleneckProjector`** (`crates/synop-nn/src/moe/router.rs`): 표준 $D$-차원 MoE와 NVIDIA LatentMoE(`w_down`, `w_up`, 선택적 `latent_norm`, `compression_ratio()`, 오버레이 지원) 사이를 매끄럽게 전환하는 SPI 1입니다.
- **`AffinityKind`, `RoutingSelection`, `AuxLossFreeBiasState`, `MoeBalancePolicy`, `MoeRoutingTelemetry`, `TokenDropPolicy`, `MoeDispatchPolicy`, `MoeRoutingPlan`, `UniversalMoeRouter`** (`crates/synop-nn/src/moe/router.rs`): `Softmax`/`Sigmoid` 친화도, `StandardTopK` / `GroupLimitedTopK`, `AuxLossFreeBiasState::update_from_loads`, 통합 Switch/Seq/Z-손실 텔레메트리(`load_cv`, `max_overload_ratio`, `drop_rate`), 그리고 `Dropless` vs `CapacityFactor { factor, drop_policy: FirstCome | HighestProb }` 디스패치 계획을 구현하는 SPI 2–4입니다.
- **`SwiGluExpert`, `SwiGluExpertBank`, `SharedExpertBranch`, `UniversalMoeConfig`, `UniversalMoeBlock`** (`crates/synop-nn/src/moe/block.rs`): 그룹 연속 D2D 전문가 슬라이스(`forward_grouped_with_overlay`), 선택적 디바이스 상주 시그모이드 게이트 `SharedExpertBranch`(`row_sigmoid_scale_fwd`), 종단간 `PortModule` 오케스트레이션(`forward_moe_with_overlay` + `update_load_balance_bias`)을 실행하는 SPI 5–6입니다.

---

## 섹션 8: 공간 비전 및 3D `SE(3)`-불변 기하 어텐션

### 8.1 Axial Attention, 다중 스케일 변형 가능 어텐션 (MSDeformAttn) 및 Swin 이동 윈도우 어텐션

#### 논문 인용
- **Axial Attention**: Jonathan Ho, Nal Kalchbrenner, Dirk Weissenborn, Tim Salimans. *"Axial Attention in Multidimensional Transformers"*. 2019. [`arXiv:1912.12180`](https://arxiv.org/abs/1912.12180)
- **Deformable DETR (`MSDeformAttn`)**: Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai. *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*. ICLR 2021. [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159)
- **Swin Transformer**: Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo. *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*. ICCV 2021. [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030)

#### 핵심 통찰 및 수학적 정식화
- **Axial Attention**: 2D $O((HW)^2)$ 또는 3D $O((THW)^2)$ 격자 어텐션을 높이·너비(및 선택적 인과/양방향 시간) 축의 순차 1D 패스로 분해하여 전역 수용장을 유지하면서 비용을 $O(HW(H+W))$ 또는 $O(THW(T+H+W))$로 축소합니다.
- **다중 스케일 변형 가능 어텐션 (`MSDeformAttn`)**: 각 쿼리 $q$가 $L$개 특징 피라미드 레벨 전반에서 기준점 $\hat{p}_{q,l}$ 주위의 학습된 $P$개 2D 샘플링 오프셋 $\Delta p_{hlp}$에만 쌍선형 보간으로 주의를 기울입니다:

$$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}) = \sum_{h=1}^H W_h \left[\sum_{l=1}^L \sum_{p=1}^P A_{qhlp} \cdot W'_h\, x^l\!\left(\phi_l(\hat{p}_{ql}) + \Delta p_{qhlp}\right)\right]$$

- **Swin Window Attention**: 2D 특징 맵을 비중첩 $M \times M$ 윈도우(`W-MSA`)와 순환 이동 윈도우(`SW-MSA`)로 교대 분할하고, $(\Delta y + M - 1)(2M - 1) + (\Delta x + M - 1)$로 색인되는 학습 가능 2D 상대 위치 바이어스 테이블 $B \in \mathbb{R}^{(2M-1)^2 \times H}$를 적용합니다.

#### SynOP 구현 객체 (`synop-nn/src/spatial_attn.rs`, `#![forbid(unsafe_code)]`)
- **`AxialAttentionConfig` & `AxialAttention`**: `new_2d`/`new_3d`로 구성되어 무-D2H `permute_nd` + `reshape` + 선택적 잔차 연결로 디바이스 상주 `UniversalAttention` 패스(`time_attn`, `height_attn`, `width_attn`)를 조합해 `forward_2d`(`[B, H, W, C]`)와 `forward_3d`(`[B, T, H, W, C]`)를 실행합니다.
- **`ms_deform_attn_core_f32` & `ms_deform_attn_core_bwd_f32`**: PyTorch 동등(`align_corners=False`, 영패딩 경계) 정확 다중 스케일 쌍선형 격자 샘플링 순전파 커널과 `(d_value, d_sampling_locations, d_attention_weights)`를 반환하는 해석적 역전파입니다.
- **`MSDeformAttnConfig` & `MultiScaleDeformableAttention`**: `synop_math::softmax_slice_f32`로 $L \cdot P$에 대한 소프트맥스 가중치와 레벨-스케일 좌표 `ref + offset / (W_l, H_l)`를 계산한 뒤 `ms_deform_attn_core_f32`를 호출하는 완전한 Layer 3 모듈(`value_proj`, `sampling_offsets`, `attention_weights`, `output_proj`)입니다.
- **`SwinWindowAttention`**: `cyclic_shift_2d_tensor`, `window_partition_2d_tensor`, `PositionEncodingKind::RelativeBias2D { window_h: window_size, window_w: window_size }`로 설정된 `UniversalAttention`, `window_reverse_2d_tensor`, 그리고 역이동을 100% 디바이스 상주 경로로 결합합니다.

---

### 8.2 AlphaFold2: `SE(3)`-불변 포인트 어텐션 (IPA), 삼각 쌍 갱신 및 FAPE

#### 논문 인용
- **AlphaFold2**: John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, et al. (DeepMind). *"Highly accurate protein structure prediction with AlphaFold"*. *Nature*, Vol. 596, pp. 583–589, 2021. [`DOI: 10.1038/s41586-021-03819-2`](https://doi.org/10.1038/s41586-021-03819-2)

#### 핵심 통찰 및 수학적 정식화
구조 생물학 모델은 단일 잔기 표현 $s \in \mathbb{R}^{N \times c_s}$, 쌍(pair) 에지 표현 $z \in \mathbb{R}^{N \times N \times c_z}$, 잔기별 3D 강체 프레임 $T_i = (R_i, t_i) \in \mathrm{SE}(3)$ 위에서 동작합니다:
- **불변 포인트 어텐션 (Algorithm 22)**: 스칼라 내적 친화도, 쌍 바이어스 $b_{ij}^h$, 그리고 $T_i, T_j$를 통해 전역 공간으로 변환된 쿼리/키 포인트 간 유클리드 거리 제곱을 결합합니다:

$$a_{ij}^h = \operatorname{softmax}_j\!\left(w_L \left(\frac{(q_i^h)^\top k_j^h}{\sqrt{c}} + b_{ij}^h - \frac{\gamma_h w_C}{2} \sum_{p=1}^{N_{\text{qk}}} \left\|T_i(q_i^{h,p}) - T_j(k_j^{h,p})\right\|_2^2\right)\right)$$

  가중 전역 값 포인트 $\sum_j a_{ij}^h T_j(v_j^{h,p})$를 쿼리 잔기 $i$의 로컬 프레임 $T_i^{-1}$로 되돌리고(L2 노름과 연결), 임의의 전역 강체 변환 $g \in \mathrm{SE}(3)$ 아래에서 정확한 $\mathrm{SE}(3)$ 불변성을 보장합니다.
- **삼각 곱셈 갱신 (Algorithms 11 & 12)**: 게이트 출력 방향($\sum_k a_{ik} \odot b_{jk}$) 및 입력 방향($\sum_k a_{ki} \odot b_{kj}$) 축약을 통해 쌍 표현 위의 거리 삼각 부등식을 강제합니다.
- **삼각 자기 어텐션 (Algorithms 13 & 14)**: 시그모이드 출력 게이팅과 함께 행(`StartingNode`, 바이어스 $b_{jk}$) 및 열(`EndingNode`, 바이어스 $b_{ki}$) 축을 따라 쌍-편향 축 어텐션을 수행합니다.
- **FAPE 손실 (Algorithm 28)**: 엄격히 $\mathrm{SE}(3)$-불변인 클램핑 로컬 프레임 원자 거리 오차 $\frac{1}{N_{\text{f}} N_{\text{p}}}\sum_{i,j}\min\!\left(\|T_{\text{pred},i}^{-1}(x_{\text{pred},j}) - T_{\text{true},i}^{-1}(x_{\text{true},j})\|_2,\ d_{\text{clamp}}\right) / Z$입니다.

#### SynOP 구현 객체 (`synop-nn/src/bio_attn.rs`, `#![forbid(unsafe_code)]`)
- **`Rigid3D`**: `synop_math::algebra::{SE3, SO3}` 리-군 프리미티브(`identity`, `rot_from_quat`, `frame_se3`, `from_se3_frames`, `apply_point`, `invert_apply_point`, `left_compose_global`)에 기반한 $N$개 `SE(3)` 강체 프레임 배치(`rot: Vec<[f32; 9]>`, `trans: Vec<[f32; 3]>`)입니다.
- **`fape_loss`**: `synop_math::analysis::vector_distance(..., NormKind::L2)`를 사용하는 정확한 클램핑 `SE(3)`-불변 Frame Aligned Point Error 함수입니다.
- **`IpaConfig` & `InvariantPointAttention`**: 정확한 스케일링 인자 $w_L = \sqrt{1/3}$, $w_C = \sqrt{2 / (9 N_{\text{qk}})}$, 멀티코어 CPU 스레드풀 병렬화(`parallel_for_chunks_mut`), 정확한 로컬 프레임 좌표 + 노름 연결을 갖춘 완전한 AlphaFold2 Algorithm 22 모듈(`linear_q`, `linear_kv`, `linear_q_points`, `linear_kv_points`, `linear_b`, $\operatorname{softplus}(w) \approx 1.0$이 되도록 `0.54132485`로 초기화된 `head_weights`, `linear_out`)입니다.
- **`TriangleDirection` (`Outgoing`, `Incoming`) & `TriangleMultiplicativeUpdate`**: 무-D2H로 `[c_hidden, N, N]` 위 배치 GEMM을 통해 출력(`a_c @ b_c^T`) 및 입력(`a_c^T @ b_c`) 축약을 수행하는 100% 디바이스 상주 게이트 쌍 갱신 모듈(`norm_in`, `linear_a_p/g`, `linear_b_p/g`, `norm_out`, `linear_z`, `linear_g`)입니다.
- **`TriangleAttnAxis` (`StartingNode`, `EndingNode`) & `TriangleAttention`**: 무-D2H로 행/열 축 순열(`permute_nd`), 스케일 배치 GEMM + 쌍 바이어스 + 소프트맥스, 시그모이드 출력 게이팅을 수행하는 100% 디바이스 상주 쌍-편향 삼각 자기 어텐션(`norm`, `linear_q/k/v/b/g`, `linear_out`)입니다.
