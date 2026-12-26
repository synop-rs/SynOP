# Research Paper to Implementation Encyclopedia — Volume 1: Attention, Sequence Mixing, Long-Context KV Compression & Sparse/Quantized Compute

:::tldr
- **Scope** | Authoritative research-to-code encyclopedia mapping **66 verified papers and official technical releases** onto **250 implemented Rust symbols** (`struct`, `enum`, `trait`, `const`, `type`, `fn`) across Layer 1 (`synop-compute`), Layer 3 (`synop-nn`), Layer 5 (`synop-serve`), and the serving runtime (`SynOP-Serve`).
- **Architectural Axis** | Covers all eight pillars of modern sequence computation: (1) IO-aware FlashAttention & programmable attention kernels, (2) GQA/MLA projections, RoPE/YaRN/M-RoPE/ALiBi & RMSNorm/SwiGLU foundations, (3) native block-sparse, quantized & multimodal frontier attention, (4) PagedAttention, RadixAttention, StreamingLLM, SnapKV, FastKV, DuoAttention, Quest & TurboQuant/QJL KV systems, (5) linear attention, SSMs, delta-rule RNNs & TTT/Titans fast-weight memory, (6) Hyper-Connections, Birkhoff-manifold mHC, AttnRes, Engram & H-Net dynamic chunking, (7) composable 6-SPI Mixture-of-Experts, and (8) vision/spatial & `SE(3)`-invariant 3D geometric attention.
- **Zero-Dependency Execution Contract** | Every object maps paper equations directly onto zero-external-crate Rust + NVRTC CUDA kernels + C-ABI `dlopen` porting SPIs, maintaining strict numerical invariants and cross-backend CPU/GPU parity.
:::

---

## Architecture Lineage Map: Research Papers to SynOP Layers

```mermaid
flowchart LR
    subgraph PAPERS["Research Paper Lineages (66 Verified Citations)"]
        P_FA["IO-Aware Softmax: FA1 / FA2 / FA3 / FA4 / FlashDecoding / FlashInfer / FlexAttn"]:::copper
        P_PROJ["Projections & PosEnc: GQA / MLA / SWA / RoPE / YaRN / M-RoPE / ALiBi / RMSNorm / SwiGLU"]:::copper
        P_SPARSE["Sparse & Quantized Attn: MSA2 / NSA / DSA / SageAttn1-2 / Radial / SVG2"]:::copper
        P_KV["Serving KV & Compression: PagedAttn / RadixAttn / StreamingLLM / SnapKV / FastKV / DuoAttn / Quest / QJL / TurboQuant"]:::copper
        P_REC["O(1) Recurrent & Fast Weights: LinearAttn / RetNet / GLA / Mamba1-2 / DeltaNet / GDN / DeltaProduct / KDA / Lightning / RWKV7 / TTT / Titans"]:::copper
        P_RES["Highways & Memory: HyperConn / mHC / Raon-mHC / AttnRes / Engram / H-Net"]:::copper
        P_MOE["Sparse MoE: Switch / ST-MoE / MegaBlocks / Mixtral / DeepSeekMoE / AuxLossFree / LatentMoE"]:::copper
        P_DOM["Spatial & 3D Geometric: AxialAttn / MSDeformAttn / Swin / AlphaFold2 IPA & Triangle"]:::copper
    end

    subgraph L1["Layer 1: synop-compute (CPU + Fused CUDA NVRTC Kernels)"]
        C_FA["flash_attn_port: FlashAttnTileConfig / flash_attn_dispatch / ExternalFlashAttnPort / flash_attn_varlen / cascade_merge_lse / flex_attention_fwd"]:::teal
        C_KV["turboquant & kv_compress_ops: turboquant_paged_attention_splitk / select_obs_window_indices / compute_head_retrieval_scores / quest_block_sparse_scores"]:::teal
        C_FRONT["frontier_ops & multimodal_frontier_ops: msa2_* / radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn / mhc_branch_mix_fwd / engram_multihead_lookup_fwd / moe_topk_permute_fwd"]:::teal
        C_HYB["hybrid_ops & specialized_ops: linear_attention_recurrence / gated_deltanet_recurrence / gated_deltaproduct_recurrence / causal_conv1d_silu / partial_mrope / ssm_scan / ttt_linear_inner_step / mamba1_s6_fwd / mamba2_ssd_fwd"]:::teal
    end

    subgraph L3["Layer 3: synop-nn (Composable Modules & Open SPIs)"]
        N_ATTN["universal_attn & sparse_attn: UniversalAttention / AttentionProjectionKind / SparseAttentionBlock / KvSequenceCompressor"]:::copper
        N_MIX["linear_attn & specialized & scientific: SequenceMixer / LinearAttention (8 variants) / HybridSequenceBlock / SsmBlock / TttLinearBlock"]:::copper
        N_RES["connections & engram & hnet: ResidualConnection / BirkhoffProjector / ManifoldHyperConnection / AttentionResidualConnection / EngramMemoryBlock / HNetBlock"]:::copper
        N_MOE["moe & spatial_attn & bio_attn: UniversalMoeBlock / UniversalMoeRouter / AxialAttention / MultiScaleDeformableAttention / SwinWindowAttention / InvariantPointAttention / TriangleAttention"]:::copper
    end

    subgraph L5["Layer 5: synop-serve & SynOP-Serve (Production Serving Runtime)"]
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

## Quick-Reference Paper-to-Object Master Index

| Section | Papers / Reports (Verified IDs) | Primary Crates & Source Files |
| :--- | :--- | :--- |
| **1. Hardware-IO Softmax & Programmable Attention** | FlashAttention (`2205.14135`), FlashAttention-2 (`2307.08691`), FlashAttention-3 (`2407.08608`), FlashAttention-4 (`2603.05451`), Flash-Decoding (2023 blog), FlashInfer (`2501.01005`), FlexAttention (`2412.05496`) | `synop-compute/src/flash_attn_port/{mod.rs,port.rs,dispatch.rs}`, `serving_attn.rs`, `ops.rs` |
| **2. Projections, PosEnc & Foundations** | GQA (`2305.13245`), DeepSeek-V2 MLA (`2405.04434`), DeepSeek-V3 (`2412.19437`), Mistral 7B SWA (`2310.06825`), Gemma 2 (`2408.00118`), RoFormer/RoPE (`2104.09864`), YaRN (`2309.00071`), Qwen2-VL M-RoPE (`2409.12191`), ALiBi (`2108.12409`), RMSNorm (`1910.07467`), SwiGLU (`2002.05202`) | `synop-nn/src/universal_attn/{mod.rs,config.rs,forward.rs}`, `layers.rs`, `synop-compute/src/{ops.rs,hybrid_ops.rs,kv_compress_ops.rs}`, `synop-serve/src/exec/composable_kv/mla_cache.rs`, `SynOP-Serve/src/models/deepseek_mla.rs` |
| **3. Frontier Sparse, Quantized & Video Attention** | MSA (`2606.13392`), MSA2 (`2612.07395`), NSA (`2502.11089`), DeepSeek-V3.2 DSA (`2512.02556`), SageAttention (`2410.02367`), SageAttention2 (`2411.10958`), Radial Attention (`2506.19852`), SVG2 (`2505.18875`) | `synop-compute/src/{frontier_ops.rs,multimodal_frontier_ops.rs,ops.rs}`, `synop-nn/src/sparse_attn.rs`, `synop-serve/src/offload_kv.rs` |
| **4. Serving KV Memory, Prefix Trees, Pruning & TurboQuant** | PagedAttention (`2309.06180`), SGLang/RadixAttention (`2312.07104`), StreamingLLM (`2309.17453`), SnapKV (`2404.14469`), FastKV (`2502.01068`), DuoAttention (`2410.10819`), Quest (`2406.10774`), QJL (`2406.03482`), TurboQuant (`2504.19874`) | `synop-serve/src/core/{kv/*,prefix_radix.rs}`, `synop-serve/src/exec/composable_kv/*`, `synop-compute/src/{turboquant.rs,kv_compress_ops.rs,serving_attn.rs}` |
| **5. Linear Attention, SSMs, Delta-Rule RNNs & TTT/Titans** | Linear Attention (`2006.16236`), RetNet (`2307.08621`), GLA (`2312.06635`), Mamba (`2312.00752`), Mamba-2 SSD (`2405.21060`), DeltaNet (`2406.06484`), Gated DeltaNet (`2412.06464`), DeltaProduct (`2502.10297`), Kimi Linear/KDA (`2510.26692`), MiniMax-01 Lightning (`2501.08313`), RWKV (`2305.13048`), RWKV-7 (`2503.14456`), TTT (`2407.04620`), Titans (`2501.00663`) | `synop-nn/src/{linear_attn/*,specialized.rs,scientific.rs}`, `synop-compute/src/{specialized_ops.rs,hybrid_ops.rs,ops.rs,special_domain_ops/scan_ttt.rs}`, `synop-serve/src/{core/state_and_online.rs,exec/composable_kv/recurrent_pool.rs}`, `SynOP-Serve/src/models/{hybrid_sequence.rs,pure_recurrent.rs}` |
| **6. Residual Highways, Conditional Memory & Dynamic Chunking** | Hyper-Connections (`2409.19606`), mHC (`2512.24880`), KRAFTON Raon-mHC (official release), Attention Residuals (`2603.15031`), Engram (`2601.07372`), H-Net (`2507.07955`) | `synop-nn/src/{connections.rs,engram.rs,hnet.rs}`, `synop-compute/src/frontier_ops.rs` |
| **7. Composable Mixture-of-Experts (MoE)** | Switch Transformers (`2101.03961`), ST-MoE (`2202.08906`), MegaBlocks (`2211.15841`), Mixtral (`2401.04088`), DeepSeekMoE (`2401.06066`), Aux-Loss-Free Balancing (`2408.15664`), LatentMoE (`2601.18089`) | `synop-nn/src/moe/{mod.rs,router.rs,block.rs}`, `synop-compute/src/{frontier_ops.rs,ops.rs}` |
| **8. Spatial Vision & 3D Geometric Attention** | Axial Attention (`1912.12180`), Deformable DETR (`2010.04159`), Swin Transformer (`2103.14030`), AlphaFold2 (`Nature 596:583-589`) | `synop-nn/src/{spatial_attn.rs,bio_attn.rs}` |

---

## Section 1: Hardware-IO Exact Softmax Attention & Programmable Kernels

### 1.1 FlashAttention Generations (FA1, FA2, FA3, FA4) & External Porting SPI

#### Paper Citations
- **FlashAttention**: Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"*. NeurIPS 2022. [`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135)
- **FlashAttention-2**: Tri Dao. *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"*. ICLR 2024. [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)
- **FlashAttention-3**: Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"*. NeurIPS 2024. [`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)
- **FlashAttention-4**: Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao. *"FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling"*. 2026. [`arXiv:2603.05451`](https://arxiv.org/abs/2603.05451)

#### Core Insight & Mathematical Formulation
Standard scaled dot-product attention materializes $S = \tau Q K^\top \in \mathbb{R}^{N \times N}$ and $P = \text{softmax}(S)$ in GPU off-chip HBM, incurring $\Theta(N^2)$ memory traffic. The FlashAttention family tiles $Q$ into blocks of $B_r$ rows and $(K, V)$ into blocks of $B_c$ columns inside on-chip SRAM, applying exact **online softmax** across blocks $j = 1, \dots, T_c$:

$$m_i^{(j)} = \max\left(m_i^{(j-1)},\ \tilde{m}_{ij}\right), \qquad \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}}\ell_i^{(j-1)} + \sum_{k \in B_j} e^{S_{ik} - m_i^{(j)}}$$

$$O_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) O_i^{(j-1)} + \tilde{P}_{ij} V_j, \qquad O_i = \operatorname{diag}(\ell_i^{(T_c)})^{-1} O_i^{(T_c)}, \qquad \text{LSE}_i = m_i^{(T_c)} + \ln \ell_i^{(T_c)}$$

- **FA1 → FA2**: Defers output division by $\ell_i$ until the loop epilogue, swaps the loop nesting to parallelize over query blocks $Q$ across CTAs, and splits warps along $Q$ rather than $K$ to eliminate cross-warp shared-memory reductions.
- **FA3 (Hopper SM90a)**: Introduces producer-consumer warp specialization overlapping TMA asynchronous bulk copies with 4th-generation asynchronous `wgmma.mma_async` instructions, interleaved softmax/GEMM pipelining, and FP8 incoherent block quantization.
- **FA4 (Blackwell SM100a/SM103a)**: Addresses asymmetric hardware scaling (2× tensor throughput against flat SRAM/SFU throughput) by keeping accumulators resident in dedicated on-chip **Tensor Memory (`TMEM`)** driven by single-thread 5th-generation `tcgen05.mma` instructions with zero-shuffle online softmax.

#### SynOP Implemented Objects (`synop-compute/src/flash_attn_port/`)
- **`FLASH_ATTN_TILED_CUDA_SRC`** (`crates/synop-compute/src/flash_attn_port/cuda_src.rs`, re-exported in `mod.rs`): Embedded zero-dependency CUDA NVRTC source containing SM-tuned tiled kernels (`synop_fa1_tiled_smem_fwd`, `synop_fa2_warp_mma_smem_fwd`, `synop_fa2_sm120_blockscaled_fwd`, `synop_fa3_hopper_async_fwd`, `synop_fa3_hopper_tc_bf16_fwd`, `synop_fa3_hopper_tc_bf16_native_fwd`, `synop_fa4_blackwell_sm100_fwd`, `synop_fa4_blackwell_tc_bf16_fwd`, `synop_fa4_blackwell_tc_bf16_native_fwd`).
- **`FlashAttnTileConfig`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Copyable hardware tile/pipeline descriptor (`version`, `br`, `bc`, `num_warps`, `pipeline_stages`, `use_cp_async`, `use_tma`, `use_wgmma`, `use_tcgen05_tmem`, `use_sm120_block_scaled_mma`, `recommended_kv_fp8`, `recommended_kv_nvfp4`, `splitk_min_ctx`, `cuda_kernel_entry`). Its `const fn for_profile` and `const fn for_version` map `GpuArchProfile` directly to exact ISA-safe tile geometries:
  - `Fa4BlackwellTcgen05Tmem`: `br=128, bc=128, num_warps=8, pipeline_stages=4`, `use_tcgen05_tmem=true`, `use_wgmma=false` (enforces SM100/103 ISA isolation), FP8 & NVFP4 KV enabled.
  - `Fa3HopperWgmmaTma`: `br=128, bc=64, num_warps=8, pipeline_stages=3`, `use_wgmma=true` (Hopper SM90 exclusive), `use_tma=true`, FP8 KV enabled.
  - `Fa2Sm120BlockScaled`: `br=64, bc=64, num_warps=4, pipeline_stages=2`, `use_sm120_block_scaled_mma=true`, `use_wgmma=false`, `use_tcgen05_tmem=false` (Blackwell consumer SM120 lacks Hopper `wgmma` and datacenter `tcgen05`/TMEM).
  - `Fa2WarpMma`: `br=64`, `bc=64` on Ampere SM80 (`CudaAmpereDcSm80`) or `bc=32` on Ada/Turing, `num_warps=4, pipeline_stages=2`.
  - `Fa1Tiled`: `br=32, bc=32, num_warps=4, pipeline_stages=1`.
  - `SdpaFallback`: `br=16, bc=16, num_warps=1, pipeline_stages=1`.
- **`FlashAttnCallDesc<'a>`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Unified forward call descriptor over contiguous `[B, H, S, D]` tensors (`q`, `k`, `v`, `is_causal`, `scale`, `sliding_window: Option<usize>`, `logit_softcap: Option<f32>`, `requested_version: Option<FlashAttentionVersion>`).
- **`FlashAttnExecReceipt`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Telemetry receipt returned on every call (`backend_name`, `version`, `arch_family`, `sm_arch`, `used_external_port`).
- **`ExternalFlashAttnPort`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Dyn-compatible (`Send + Sync`, compile-time checked via `const _: Option<&dyn ExternalFlashAttnPort> = None`) SPI enabling third-party FA2/FA3/FA4, FlashInfer, cuDNN SDPA, ROCm CK, or Metal attention plugins via `port_name`, `supported_version`, `supports_profile`, and `forward_sdpa -> (DenseTensor, DenseTensor)`.
- **`ExternalFlashAttnCFn`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Standard C-ABI function pointer signature for symbol `synop_ext_flash_attn_fwd_v1` taking `(stream_ptr, q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale, softcap, fa_version) -> i32`.
- **`DynamicLibFlashAttnPort`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Zero-crate `dlopen` adapter wrapping `Arc<DynamicLib>` (`synop-hal::pal`) via `load_c_abi(path, name, version, min_sm, max_sm)`. Validates SM range `[min_sm..=max_sm]` and ISA compatibility before invoking the C-ABI symbol on the active `CudaStream`.
- **`FlashAttnBackendRegistry`** (`crates/synop-compute/src/flash_attn_port/port.rs`): Process-global `OnceLock<RwLock<Vec<Arc<dyn ExternalFlashAttnPort>>>>` registry with `global()`, `register()` (prepends highest dispatch priority), `unregister()`, and `find_matching()`.
- **`resolve_flash_attention_version`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Enforces hard ISA guardrails—rejects `Fa3HopperWgmmaTma` on SM100/SM120 and `Fa4BlackwellTcgen05Tmem` on SM120 with `ComputeError::InvalidArgument`, or defaults to `profile.preferred_fa`.
- **`flash_attn_dispatch`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Top-level Layer 1 dispatcher: checks `FlashAttnBackendRegistry` first; for native BF16 inputs with `1 <= head_dim <= 128`, auto-routes to Hopper WGMMA (`flash_attn_fa3_hopper_wgmma_bf16`) or Blackwell `tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`); otherwise launches the SM-tuned NVRTC kernel with exact ping-pong SMEM sizing (`4 * bc_tile * head_dim * 4` for FA3/FA4 8-warp CTAs) or exact CPU online-softmax reference (`cpu_flash_attn_exact`) supporting GQA, `s_k - s_q` causal shift, sliding window, and softcap.
- **`flash_attn_fa3_hopper_wgmma_bf16`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Direct Hopper SM90a (`compute_90a`) 4th-gen Tensor Core entrypoint launching 2 warp-groups (`256` threads, `Br=128, Bc=64`) executing `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16`, selecting `synop_fa3_hopper_tc_bf16_native_fwd` for BF16 I/O or `synop_fa3_hopper_tc_bf16_fwd` for FP32 I/O.
- **`flash_attn_fa4_blackwell_tcgen05_bf16`** (`crates/synop-compute/src/flash_attn_port/dispatch.rs`): Direct Blackwell SM100a/SM103a (`compute_100a`) 5th-gen Tensor Core entrypoint launching 4 warps (`128` threads = 128 TMEM rows, `Br=128, Bc=64`) using `tcgen05.mma.cta_group::1.kind::f16` + `tcgen05.alloc`/`ld`/`st`/`dealloc` with $\le 80\text{ KiB}$ SMEM and zero-shuffle online softmax.
- **`sdpa`, `sdpa_cached`, `sdpa_bwd`** (`crates/synop-compute/src/ops.rs`): General Layer 1 scaled dot-product attention forward (returning `(out, lse)`), KV-cached forward, and exact recomputation backward used by autograd `Tape`.

---

### 1.2 Flash-Decoding Split-K, FlashInfer Cascade LSE & Ragged Varlen Attention

#### Paper Citations
- **Flash-Decoding**: Tri Dao, Daniel Haziza, Francisco Massa, Grigory Sizov. *"Flash-Decoding for long-context inference"*. PyTorch & Stanford CRFM Technical Blog, October 2023. [`pytorch.org/blog/flash-decoding/`](https://pytorch.org/blog/flash-decoding/) · [`crfm.stanford.edu/2023/10/12/flashdecoding.html`](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
- **FlashInfer**: Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze. *"FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving"*. 2025. [`arXiv:2501.01005`](https://arxiv.org/abs/2501.01005)

#### Core Insight & Mathematical Formulation
During autoregressive decoding ($S_q = 1$, small batch $B$), parallelizing only over $(B, H)$ severely underutilizes modern GPUs. **Flash-Decoding** splits the KV sequence into $P$ partitions (`num_splits`), computing partial outputs $(O^{(p)}, \text{LSE}^{(p)})$ in parallel across SMs, and merges them via exact **Log-Sum-Exp reduction**. **FlashInfer** generalizes this algebra into **Cascade / Shared-Prefix Attention** and **Ragged Variable-Length (`cu_seqlens`) Packing**, combining a shared-prefix stage $(O_1, L_1)$ with a per-request suffix stage $(O_2, L_2)$ identically to single-pass full attention:

$$L_{\text{merged}} = \max(L_1, L_2) + \ln\!\left(e^{L_1 - \max(L_1, L_2)} + e^{L_2 - \max(L_1, L_2)}\right)$$

$$O_{\text{merged}} = e^{L_1 - L_{\text{merged}}} O_1 + e^{L_2 - L_{\text{merged}}} O_2$$

#### SynOP Implemented Objects (`synop-compute/src/serving_attn.rs`)
- **`VarlenFlashAttnParams`**: Copyable config struct (`scale`, `is_causal`, `sliding_window: Option<usize>`, `logit_softcap: Option<f32>`) with `causal(head_dim)` and `bidirectional(head_dim)` constructors.
- **`flash_attn_varlen`**: Zero-padding ragged FlashAttention over packed `[total_q, H_q, D]` queries and `[total_k, H_kv, D]` keys/values indexed by `cu_seqlens_q[B+1]` and `cu_seqlens_k[B+1]` (`I32`, built with `i32_tensor_from_slice`). Supports GQA (`H_q % H_kv == 0`, `1 <= head_dim <= 256`), sliding window, softcap, and returns `(out, lse)` on native CPU or CUDA NVRTC. Powers continuous batching, mixed chunked prefill+decode, and `HNetRaggedBackbone`.
- **`cascade_merge_lse`**: Exact two-stage LSE merger taking `(o1, lse1, o2, lse2)` (auto-casting non-F32 outputs to FP32 for accumulation and casting back) on native CPU or CUDA NVRTC. Used by Cascade Shared-Prefix serving (`ComposableKvCache::attend_cascade_prefix_batch`), StreamingLLM dual-branch sink decoding (`attention_sink_decode_ex`, `turboquant_sink_attention_ex`), and Ring Attention context parallelism.

---

### 1.3 FlexAttention (Programmable Score Modification & Block Masks)

#### Paper Citation
- **FlexAttention**: Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, Horace He. *"FlexAttention: A Programming Model for Generating Optimized Attention Kernels"*. 2024. [`arXiv:2412.05496`](https://arxiv.org/abs/2412.05496)

#### Core Insight & Mathematical Formulation
Rather than authoring bespoke fused kernels for every mask/bias combination (causal, sliding window, ALiBi, softcap, packed document masks), FlexAttention defines a programmable **score modification** function $f_{\text{mod}}$ applied inside the tiled FlashAttention inner loop alongside a coarse-grained **`block_mask`** skipping fully masked tiles:

$$\tilde{S}_{b,h,q,k} = f_{\text{mod}}\!\left(\tau\, q_{b,h,q}^\top k_{b,h,k},\ b,\ h,\ q,\ k\right)$$

#### SynOP Implemented Object (`synop-compute/src/ops.rs`)
- **`flex_attention_fwd`**: Layer 1 CPU + CUDA NVRTC kernel over 4D `[B, H, S, D]` tensors (`F32`/`BF16`/`F16`) accepting `score_mod: FlexScoreMod` (`none`, `causal`, `sliding_window`, `alibi`, `softcap`, `causal_softcap`, `sliding_window_softcap`, `document_mask`), `window_size`, `scale`, `softcap`, plus optional `alibi_slopes`, `doc_ids`, and `block_mask` tensors.

---

## Section 2: Attention Projections, Positional Encodings & Transformer Foundations

### 2.1 Grouped-Query Attention (GQA), Sliding Window Attention (SWA) & Logit Soft-Capping

#### Paper Citations
- **GQA**: Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai. *"GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"*. EMNLP 2023. [`arXiv:2305.13245`](https://arxiv.org/abs/2305.13245)
- **Sliding Window Attention (Mistral 7B)**: Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, et al. (Mistral AI). *"Mistral 7B"*. 2023. [`arXiv:2310.06825`](https://arxiv.org/abs/2310.06825)
- **Local-Global Interleaving & Logit Soft-Capping (Gemma 2)**: Gemma Team (Google DeepMind). *"Gemma 2: Improving Open Language Models at a Practical Size"*. 2024. [`arXiv:2408.00118`](https://arxiv.org/abs/2408.00118)

#### Core Insight & Mathematical Formulation
- **GQA**: Partitions $H_q$ query heads into $H_{kv}$ groups ($g = H_q / H_{kv}$), sharing one $(K, V)$ head per group (`MHA` when $H_{kv} = H_q$, `MQA` when $H_{kv} = 1$), reducing KV cache memory and decode bandwidth by $g\times$ while preserving MHA quality.
- **SWA**: Restricts attention visibility to $q - W < k \le q$, bounding per-layer KV footprint at $O(W)$ while $L$ stacked layers retain an $O(L \cdot W)$ effective receptive field.
- **Logit Soft-Capping**: Bounds raw attention scores smoothly prior to softmax via $S' = c \cdot \tanh(S / c)$ ($c > 0$) to prevent attention-logit explosion in deep/wide networks.

#### SynOP Implemented Objects (`synop-nn/src/universal_attn/`)
- **`AttentionMaskMode`** (`config.rs`): Exhaustive 6-variant enum covering:
  - `Causal` ($k \le q$)
  - `Bidirectional` (unmasked encoder/DiT/ViT)
  - `SlidingWindow { window_size }` ($q - W < k \le q$)
  - `CrossAttention` (Q from `PORT_HIDDEN`, KV from `PORT_ENCODER_KV`/`PORT_COND`)
  - `BlockDiffusion { block_size }` (causal across blocks $\lfloor k/B \rfloor \le \lfloor q/B \rfloor$, bidirectional inside each block)
  - `HybridPrefixBidirectional { prefix_len, block_len }` (TiDAR causal clean prefix + block-bidirectional draft/verify suffix in one pass)
- **`AttentionProjectionKind`** (`config.rs`): Enum selecting `StandardGqa { wq, wk, wv, n_heads, n_kv_heads, head_dim }` (enforcing `n_heads % n_kv_heads == 0`) or `MultiHeadLatent { wq_a, wq_b, wkv_a, wk_b, wv_b, n_heads, q_lora_rank, kv_lora_rank, qk_head_dim, v_head_dim }`.
- **`UniversalAttentionConfig`** (`config.rs`): Full configuration struct (`d_model`, `kv_in_dim`, `n_heads`, `n_kv_heads`, `head_dim`, `mask_mode`, `pos_encoding`, `qk_norm`, `qk_norm_eps`, `logit_softcap`, `use_bias`) with `causal_gqa`, `bidirectional`, and `cross_attention` presets.
- **`UniversalAttention`** (`config.rs`, `forward.rs`): Unified Layer 3 attention module implementing `Module`, `PortModule`, and `SequenceMixer` (`mixer_kind() == SequenceMixerKind::SoftmaxAttention`) with full `ParamOverlay` (LoRA/Adapter/Quant) propagation. Executes a three-tier zero-D2H dispatch inside `general_sdpa`: (1) fused L1 `sdpa` for standard Causal/Bidirectional/CrossAttention; (2) fused L1 `block_diffusion_attn_fwd` for SWA, softcap, BlockDiffusion, and HybridPrefixBidirectional; (3) general device-resident batched GEMM + `softmax` for ALiBi, 2D relative bias, asymmetric MLA `v_head_dim`, and arbitrary additive masks.

---

### 2.2 Multi-Head Latent Attention (MLA — DeepSeek-V2 & DeepSeek-V3)

#### Paper Citations
- **DeepSeek-V2**: DeepSeek-AI. *"DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"*. 2024. [`arXiv:2405.04434`](https://arxiv.org/abs/2405.04434)
- **DeepSeek-V3**: DeepSeek-AI. *"DeepSeek-V3 Technical Report"*. 2024. [`arXiv:2412.19437`](https://arxiv.org/abs/2412.19437)

#### Core Insight & Mathematical Formulation
MLA replaces full multi-head KV caching with joint low-rank key-value compression into a shared latent vector $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll H \cdot d_h$) paired with a small **decoupled RoPE key** $k_t^R \in \mathbb{R}^{d_r}$:

$$c_t^{KV} = W^{DKV} h_t, \qquad k_t^C = W^{UK} c_t^{KV}, \qquad v_t^C = W^{UV} c_t^{KV}, \qquad k_t^R = \operatorname{RoPE}(W^{KR} h_t)$$

During decode, **matrix absorption** folds $W^{UK}$ directly into the query projection ($q_{\text{abs}} = q^C (W^{UK})^\top$) so attention scores are computed directly against cached latent vectors without ever materializing full keys or values:

$$(q_t^C)^\top (W^{UK} c_j^{KV}) + (q_t^R)^\top k_j^R = \left((W^{UK})^\top q_t^C\right)^\top c_j^{KV} + (q_t^R)^\top k_j^R$$

#### SynOP Implemented Objects (`synop-nn`, `synop-compute`, `synop-serve`)
- **`UniversalAttention::new_mla` & `AttentionProjectionKind::MultiHeadLatent`** (`crates/synop-nn/src/universal_attn/config.rs`, `forward.rs`): Owns `wq_a` (`d_model -> q_lora_rank`), `wq_b` (`q_lora_rank -> n_heads * qk_head_dim`), `wkv_a` (`d_model -> kv_lora_rank`), `wk_b` (`kv_lora_rank -> n_heads * qk_head_dim`), `wv_b` (`kv_lora_rank -> n_heads * v_head_dim`), and `wo` (`n_heads * v_head_dim -> d_model`) with full LoRA `ParamOverlay` paths (`q_a_proj`, `q_b_proj`, `kv_a_proj`, `k_b_proj`, `v_b_proj`, `o_proj`).
- **`mla_dense_fwd`** (`crates/synop-compute/src/ops.rs`): Layer 1 absorbed dense MLA kernel taking `q_nope [B, H, S_q, d_c]`, `q_pe [B, H, S_q, d_r]`, `c_kv [B, S_kv, d_c]`, `k_pe [B, S_kv, d_r]` (CUDA fast path for `d_c <= 512, d_r <= 128`, `F32`/`BF16`/`F16`).
- **`absorbed_mla_paged_attention`** (`crates/synop-compute/src/serving_attn.rs`): Layer 1 paged absorbed MLA decode kernel attending directly over physical latent pages `c_kv_cache [num_blocks, block_size, r]` (`1 <= r <= 512`) via `block_tables` and `context_lens`, returning `(out_latent [B, H, r], lse [B, H])` on CPU & CUDA NVRTC.
- **`MlaLatentKvCache`**, **`MlaLatentKvStats`**, **`OffloadedMlaSequence`** (`crates/synop-serve/src/exec/composable_kv/mla_cache.rs`): Production Layer 5 paged latent cache supporting three automatic storage regimes: (1) `FusedF32` (`[B_phys, blk, r + d_pe]` when `r + d_pe <= 512`, running fused `absorbed_mla_paged_attention`), (2) `SplitF32` (separate `c_kv` and `k_pe` when `r + d_pe > 512`), and (3) `TurboQuantLatent` (compacting `c_kv` via `TurboQuantPagedKvBuffers` padded to power-of-2 `storage_r <= 512` while keeping `k_pe` exact FP32). Supports Quest dynamic block-sparse decoding (`set_block_sparse`), zero-copy CoW `fork_sequence`, speculative `rewind_sequence`, and full D2H/H2D preemption (`offload_sequence_to_host` / `restore_sequence_from_host`).

---

### 2.3 RoPE, YaRN, 3D Multimodal M-RoPE & ALiBi

#### Paper Citations
- **RoPE**: Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu. *"RoFormer: Enhanced Transformer with Rotary Position Embedding"*. 2021. [`arXiv:2104.09864`](https://arxiv.org/abs/2104.09864)
- **YaRN**: Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. *"YaRN: Efficient Context Window Extension of Large Language Models"*. ICLR 2024. [`arXiv:2309.00071`](https://arxiv.org/abs/2309.00071)
- **3D Multimodal M-RoPE**: Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, et al. (Qwen Team). *"Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution"*. 2024. [`arXiv:2409.12191`](https://arxiv.org/abs/2409.12191)
- **ALiBi**: Ofir Press, Noah A. Smith, Mike Lewis. *"Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"*. ICLR 2022. [`arXiv:2108.12409`](https://arxiv.org/abs/2108.12409)

#### Core Insight & Mathematical Formulation
- **RoPE**: Applies position-dependent 2D rotations $R_{\Theta, m}^d$ to dimension pairs $(x_i, x_{i+d/2})$ (NeoX split-half) or $(x_{2i}, x_{2i+1})$ (interleaved) with inverse frequencies $\theta_i = \theta_{\text{base}}^{-2i/d}$, ensuring $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$ depends strictly on relative offset $n - m$.
- **YaRN (NTK-by-parts + Temperature Scaling)**: Blends interpolated ($\theta_i / s$) and extrapolated ($\theta_i$) frequencies across a wavelength ramp $[\beta_{\text{fast}}, \beta_{\text{slow}}]$ and rescales attention logits by $t^{-1} = m(s)^2$ where $m(s) = 0.1\,\text{mscale}\ln(s) + 1.0$.
- **3D M-RoPE**: Partitions rotary channels into three even sections $(d_T, d_H, d_W)$ driven by 3-axis coordinates `pos_thw[3, B, S]` (collapsing to 1D RoPE when $T = H = W$ for text tokens).
- **ALiBi**: Removes positional embeddings entirely and adds a static, parameter-free linear penalty $-m_h |q - k|$ with per-head geometric slopes $m_h = 2^{-8h / H}$ (and interleaved half-step slopes when $H$ is not a power of 2).

#### SynOP Implemented Objects (`synop-compute`, `synop-nn`, `SynOP-Serve`)
- **`rope` & `rope_bwd`** (`crates/synop-compute/src/ops.rs`): Device-resident NeoX half-split 1D RoPE forward & analytical backward on `[B, H, S, D]` with `theta` and `pos_offset`.
- **`rope_with_pos_ids`** (`crates/synop-compute/src/kv_compress_ops.rs`): General 1D/partial RoPE (`0 < rope_dim <= D`, even) accepting arbitrary `I32` `pos_ids` (`[S]` or `[B, S]`), toggling both split-half (`interleaved = false`) and Meta/DeepSeek interleaved (`interleaved = true`) layouts natively on CPU and CUDA.
- **`partial_mrope`** (`crates/synop-compute/src/hybrid_ops.rs`): Fused CPU + CUDA NVRTC interleaved 3D Multimodal RoPE over `q [B, H_q, S, D]`, `k [B, H_kv, S, D]`, and `pos_thw [3, B, S]` (`I32`), supporting partial rotary factors (e.g., `mrope_section = [11, 11, 10]`, `rotary_dim = 64`, `pass_dim = 192`).
- **`PositionEncodingKind`** (`crates/synop-nn/src/universal_attn/config.rs`, `forward.rs`): 5-variant enum (`None`, `Rope { theta, pos_offset }`, `MultiAxisRope { theta, axis_dims: [usize; 3] }`, `Alibi`, `RelativeBias2D { window_h, window_w }`). Includes device-resident `UniversalAttention::apply_multiaxis_rope`, exact `UniversalAttention::alibi_slopes(n_heads)` (handling both power-of-2 and non-power-of-2 head counts), and `UniversalAttention::build_relative_position_index_2d`.
- **`YarnScalingConfig`, `yarn_get_mscale`, `apply_yarn_rope_bhsd`** (`SynOP-Serve/src/models/deepseek_mla.rs`): Exact HuggingFace-compatible YaRN implementation (`factor`, `original_max_position_embeddings`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim`) computing the exact ramp mask, `mscale / mscale_all_dim` rotary amplitude scaling, and `DeepSeekMlaConfig::attn_scale()` ($d_{qk}^{-1/2} \cdot \text{yarn\_get\_mscale}(s, \text{mscale\_all\_dim})^2$).

---

### 2.4 RMSNorm & SwiGLU Foundations

#### Paper Citations
- **RMSNorm**: Biao Zhang, Rico Sennrich. *"Root Mean Square Layer Normalization"*. NeurIPS 2019. [`arXiv:1910.07467`](https://arxiv.org/abs/1910.07467)
- **SwiGLU**: Noam Shazeer. *"GLU Variants Improve Transformer"*. 2020. [`arXiv:2002.05202`](https://arxiv.org/abs/2002.05202)

#### Core Insight & Mathematical Formulation
- **RMSNorm** drops mean re-centering from LayerNorm, retaining re-scaling invariance at lower compute cost: $\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}} \odot w$. Modern variants add zero-centered residual weights $(1 + w)$ (Gemma/Qwen3-Next), output SiLU gating $\operatorname{RMSNorm}(x) \odot \operatorname{SiLU}(g)$ (Mamba-2/GDN), or AdaLN affine modulation $\operatorname{RMSNorm}(x) \odot (1 + \gamma) + \beta$ (DiT/MMDiT).
- **SwiGLU** replaces standard MLP nonlinearities with a gated bilinear projection: $\operatorname{SwiGLU}(x) = \left(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$.

#### SynOP Implemented Objects (`synop-compute`, `synop-nn`)
- **`rmsnorm` & `rmsnorm_bwd`** (`crates/synop-compute/src/ops.rs`): Schema-validated (`RMS_NORM 0x0108`) CPU + CUDA RMSNorm emitting `(normalized, rstd [F32])` and exact backward pass.
- **`RmsNorm`** (`crates/synop-nn/src/layers.rs`): Layer 3 module holding `weight: DenseTensor [d_model]` (unit-initialized) and `eps: f32`, implementing `forward_train` (tape-recorded), `forward_infer`, and `forward_infer_with_overlay`.
- **`rmsnorm_zero_centered`, `rmsnorm_gated`, `adaln_rmsnorm`, `embedding_gather_f32`** (`crates/synop-compute/src/hybrid_ops.rs`): Fused CPU + CUDA NVRTC kernels implementing zero-centered RMSNorm ($x \cdot \text{rsqrt}(\overline{x^2}+\varepsilon)\cdot(1+w)$), SiLU-gated RMSNorm, broadcastable AdaLN-modulated RMSNorm, and direct BF16/F32 vocab gather without upcasting multi-GB embedding tables.
- **`swiglu` & `swiglu_bwd`** (`crates/synop-compute/src/ops.rs`): Fused elementwise $\operatorname{SiLU}(\text{gate}) \odot \text{up}$ forward and backward kernels across CPU and CUDA.

---

## Section 3: Native Sparse, Quantized & Multimodal Frontier Attention

### 3.1 MiniMax Sparse Attention 2 (MSA2), DeepSeek NSA & DeepSeek-V3.2 DSA

#### Paper Citations
- **MiniMax Sparse Attention (MSA)**: MiniMax. *"MiniMax Sparse Attention"*. 2026. [`arXiv:2606.13392`](https://arxiv.org/abs/2606.13392)
- **MiniMax Sparse Attention 2 (MSA2)**: MiniMax. *"MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale"*. 2026. [`arXiv:2612.07395`](https://arxiv.org/abs/2612.07395)
- **Native Sparse Attention (NSA)**: Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, et al. (DeepSeek-AI). *"Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention"*. 2025. [`arXiv:2502.11089`](https://arxiv.org/abs/2502.11089)
- **DeepSeek-V3.2 / DSA**: DeepSeek-AI. *"DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models"*. 2025. [`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556)

#### Core Insight & Mathematical Formulation
Hardware-aligned native sparse attention replaces $O(S^2)$ dense attention with a two-branch co-design: a lightweight **Index Branch** selects the top-$K$ causally visible key-value blocks, and a **Main Branch** executes exact attention exclusively over those selected blocks (always forcing the query's local block).
- **MSA2 Innovations**:
  1. **Shared-KV MQA with Rotary-Free Value**: Stores a single shared KV vector $c_j = [R_j c_j^R;\ c_j^N] \in \mathbb{R}^{d_h}$ per token (`16 tokens × 256 dims × 1B FP8 = 4,096 B` = exact 4 KB OS/PCIe page). Keys use full $c_j[0..d_h]$ while values use only the unrotated suffix $v_j = c_j[d_R..d_h]$ ($d_v = d_h - d_R$). In backward, $dK$ and $dV$ fuse on-chip into ONE `dKVAccm` buffer.
  2. **Learned-Probe 4× Softmax Pool Index Keys**: Compresses consecutive post-RoPE index keys $k_j^I$ in windows $W_g$ of size $C$ using a calibrated probe vector $\hat{q} \in \mathbb{R}^{d_I}$ initialized to $\mathbb{E}[q^I]$: $\tilde{k}_g = \sum_{j \in W_g} \operatorname{softmax}_j(\hat{q}^\top k_j^I / \sqrt{d_I})\, k_j^I$.
  3. **Exp-Free Raw-Logit Max-Max Block Scoring**: Computes block scores via $s_{i,b} = \max_{h \in [H_I]} \max_{w \in b} (q_{i,h}^I)^\top \tilde{k}_w / \sqrt{d_I}$ with **zero SFU `exp()` instructions**, packing each candidate into an order-preserving 32-bit key `(ordered_f16_score << 16) | block_id` (supporting 65,536 blocks = 1M+ tokens).
  4. **Shared-LSE Window KL Distillation**: Aligns compressed indexer logits $\bar{s}_{h,g}$ against detached Main-Branch teacher window probabilities $P_{h,g}$ via a single cross-head shared log-normalizer $\bar{L} = \ln\left(\frac{1}{H_I}\sum_r e^{L_r}\right)$, decomposing into $\mathcal{L}_{\text{distill}} + \mathcal{L}_{\text{head}}$ while excluding the local block to prevent causal leakage.
  5. **2-Layer Lookahead Prefetch**: Feeds layer $n-2$'s hidden state $x'_{n-2}$ through layer $n$'s `lookahead_norm` + indexer to prefetch 4 KB FP8 KV pages from host RAM two layers ahead.
- **NSA**: Combines three gated branches (coarse compressed tokens, top-$N$ selected fine-grained blocks, and a local sliding window) trained end-to-end.

#### SynOP Implemented Objects (`synop-compute`, `synop-nn`, `synop-serve`)
- **`msa2_softmax_pool_keys_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): CPU + CUDA NVRTC kernel (`synop_msa2_softmax_pool_keys_fwd`) performing register-tiled learned-probe Softmax Pool over `k_idx [B, S, d_I]` with `1 <= win_c <= 16`.
- **`pack_msa2_score_block_u32` & `unpack_msa2_block_id`** (`crates/synop-compute/src/frontier_ops.rs`): IEEE-754 F16 sign-magnitude bit-flip encoder/decoder producing monotonically sortable `u32` `(score_code << 16) | block_id` keys.
- **`msa2_exp_free_block_score_topk`** (`crates/synop-compute/src/frontier_ops.rs`): CPU + CUDA NVRTC kernel (`synop_msa2_exp_free_block_score_fwd`) computing zero-`exp()` Max-Max causal block scores and packed-`u32` Top-K block selection with guaranteed local-block inclusion.
- **`msa2_shared_kv_sparse_attn_fwd` & `msa2_shared_kv_sparse_attn_bwd`** (`crates/synop-compute/src/frontier_ops.rs`): Q-outer / KV-inner Shared-KV MQA sparse forward and backward kernels (`synop_msa2_shared_kv_sparse_attn_fwd` / `_bwd`) slicing rotary-free values `kv_shared[d_r..d_h]` and merging $dK$ + $dV$ into a single on-chip `dkv_accm` atomic accumulator.
- **`msa2_shared_lse_window_kl_loss`** (`crates/synop-compute/src/frontier_ops.rs`): Exact Shared-LSE Window KL distillation loss returning `(l_kl, l_head)` while masking out the query's local block.
- **`KvSequenceCompressor`** (`crates/synop-nn/src/sparse_attn.rs`): Dyn-compatible SPI (`compressor_name`, `compression_ratio`, `compress_keys`) with 5 concrete implementations:
  - **`IdentityCompressor`**: 1:1 token indexer (DeepSeek DSA).
  - **`AvgPoolCompressor`**: Windowed average pooling via `avg_pool_keys_fwd` (Qwen QSA).
  - **`SoftmaxPoolCompressor`**: Holds learnable `probe_q [d_idx]` with `calibrate_from_queries` ($\hat{q} = \mathbb{E}[q^I]$) and dispatches to `msa2_softmax_pool_keys_fwd` (MSA2).
  - **`FpsL2KMeansCompressor`**: Unbalanced Farthest-Point-Sampling (initialized from max-L2-norm key) + Lloyd L2 K-Means per block preserving outlier keys (MSA2 Appendix G / CSA).
  - **`HeavyKvCompressor`**: Heavy-hitter max-norm key blended with window mean via `residual_blend` (DeepSeek HCA).
- **`SparseAttentionVariant`, `SparseAttentionConfig`, `SparseAttentionBlock`** (`crates/synop-nn/src/sparse_attn.rs`): Unified `Module + PortModule + SequenceMixer` supporting `Msa2`, `Dsa`, `Csa`, `Hca`, `Qsa`, and `GatedMla` (SiLU output gate `o_gate_proj`). Exposes lookahead and distillation packet ports `PORT_LOOKAHEAD_HIDDEN`, `PORT_PRECOMPUTED_TOPK`, `PORT_SELECTED_TOPK`, and `PORT_AUX_KL_LOSS`, with `compute_indexer_topk` and `forward_detailed`.
- **`OffloadedKvPage`, `OffloadPrefetchStats`, `LookaheadPrefetchTicket`, `OffloadedSparseKvPrefetcher`** + constants `MSA2_OFFLOAD_BLOCK_TOKENS` (`16`), `MSA2_OFFLOAD_HEAD_DIM` (`256`), `MSA2_OFFLOAD_PAGE_BYTES` (`4096`) (`crates/synop-serve/src/offload_kv.rs`): Host-RAM 4 KB FP8 E4M3 page store (`quantize_from_f32` / `dequantize_to_f32` scaled by `max_abs / 240.0`), bounded HBM LRU cache, 2-layer lookahead `schedule_lookahead_prefetch`, and zero-D2H D2D assembly via `consume_prefetched_blocks`.
- **`nsa_attention_fwd`, `dilated_sparse_attn_fwd`, `hca_attention_fwd`, `csa_attention_fwd`, `gdla_attention_fwd`** (`crates/synop-compute/src/ops.rs`): Direct Layer 1 CPU + CUDA kernels for 3-branch DeepSeek NSA, LongNet-style dilated attention, Heavily/Compressed Sparse Attention (HCA/CSA), and Grouped Differential Latent Attention (GDLA).

---

### 3.2 Quantized & Multimodal Video Sparse Attention (SageAttention, Radial Attention, SVG2)

#### Paper Citations
- **SageAttention**: Jintao Zhang, Jia Wei, Pengle Zhang, Jun Zhu, Jianfei Chen. *"SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration"*. ICLR 2025. [`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367)
- **SageAttention2**: Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen. *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*. ICML 2025. [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958)
- **Radial Attention**: Xingyang Li, Muyang Li, Tianle Cai, Haocheng Xi, Shuo Yang, Yujun Lin, et al. *"Radial Attention: O(n log n) Sparse Attention with Energy Decay for Long Video Generation"*. 2025. [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852)
- **Sparse VideoGen2 (SVG2)**: Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang, Han Cai, et al. *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*. 2025. [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875)

#### Core Insight & Mathematical Formulation
- **SageAttention (Key Outlier Smoothing + Block INT8)**: Exploits softmax shift-invariance ($\operatorname{softmax}(q^\top (K - \mathbf{1}\bar{k}^\top)) = \operatorname{softmax}(q^\top K)$) by subtracting channel-wise key mean $\bar{k}_d = \frac{1}{N}\sum_t K_{t,d}$ to suppress massive channel outliers before symmetric per-block INT8 quantization ($\hat{Q}, \hat{K} \in [-127, 127]$), while keeping softmax and value accumulation in high precision.
- **Radial Attention ($O(N \log N)$ Spatiotemporal Energy Decay)**: Video DiT attention energy decays geometrically with temporal distance $\Delta t = |t_q - t_k|$. Assigning spatial half-window width $b(\Delta t) = \max\!\left(1,\ \lfloor W_0 / 2^{\lfloor \log_2(\Delta t + 1) \rfloor} \rfloor\right)$ reduces complexity from $O(N^2)$ to $O(N \log N)$.
- **SVG2 (Semantic-Aware K-Means Permutation)**: Rather than masking tokens by fixed spatial coordinates (which fragments memory into scattered reads), SVG2 clusters keys via Lloyd K-Means, permutes $(K, V)$ into contiguous semantic blocks, routes queries against cluster centroids (`top_k_clusters`), runs dense block attention, and scatters outputs back.

#### SynOP Implemented Objects (`synop-compute/src/multimodal_frontier_ops.rs`)
- **`sage_smooth_quant_attn`**: CPU + CUDA NVRTC kernel over `[B, H_q, N, D]` / `[B, H_kv, N, D]` (`H_q % H_kv == 0`) performing channel-wise key mean subtraction, per-`block_size` symmetric INT8 quantization (`[-127, 127]`), dequantized integer dot-product scoring, online stabilized softmax, and FP32 value aggregation (with optional `causal` masking).
- **`radial_spatiotemporal_attn`**: CPU + CUDA NVRTC kernel indexing 3D `(T, S)` sequences as `i = t * spatial_tokens + s` with exact hierarchical spatial decay `band(dt) = (base_band_width >> floor_log2(dt + 1)).max(1)` and optional `causal_temporal` future-frame masking. Returns `(out [B, H, N, D], active_density)` where single-frame wide bands match exact dense SDPA.
- **`svg2_semantic_block_sparse_attn`**: CPU + CUDA NVRTC kernel executing deterministic strided-initialization Lloyd K-Means (`num_clusters`, `kmeans_iters`) per `(batch, h_kv)`, contiguous cluster permutation, centroid scoring with `top_k_clusters` selection (forcing each query's own cluster to guarantee strictly positive softmax normalization), block-sparse attention, and inverse scatter. Returns `(out, active_density)` and recovers exact dense SDPA when `top_k_clusters == num_clusters`.

---

## Section 4: Long-Context Serving KV Memory, Prefix Trees, Pruning & Online Quantization

### 4.1 PagedAttention (vLLM) & RadixAttention (SGLang)

#### Paper Citations
- **PagedAttention (vLLM)**: Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. *"Efficient Memory Management for Large Language Model Serving with PagedAttention"*. SOSP 2023. [`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180)
- **RadixAttention (SGLang)**: Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. *"SGLang: Efficient Execution of Structured Language Model Programs"*. NeurIPS 2024. [`arXiv:2312.07104`](https://arxiv.org/abs/2312.07104)

#### Core Insight & Mathematical Formulation
- **PagedAttention**: Partitions each sequence's KV cache into fixed-size logical blocks of $B_{\text{tok}}$ tokens mapped through a per-sequence block table $\pi_s[j] \in \{0, \dots, M-1\}$ onto non-contiguous physical pages. Eliminates internal/external fragmentation and enables $O(1)$-per-page Copy-on-Write (CoW) for beam search and shared prefixes.
- **RadixAttention**: Organizes cached KV pages in an LRU **radix tree** keyed by token-page sequences, enabling automatic prefix reuse across multi-turn chats, agents, and few-shot prompts without recomputing prefill.

#### SynOP Implemented Objects (`synop-compute/src/serving_attn.rs`, `synop-serve/src/core/kv/`, `synop-serve/src/core/prefix_radix.rs`)
- **`KvCacheStorageMode`** (`serving_attn.rs`): Storage format enum (`F32`, `Int8PerToken`, `Fp8E4M3PerToken`).
- **`PagedAttentionParams`** (`serving_attn.rs`): Decode configuration (`scale`, `num_splits`, `kv_mode`, `sliding_window`, `num_sink_tokens`, `logit_softcap`) with `default_for_head_dim`.
- **`paged_kv_scatter` & `paged_attention_splitk`** (`serving_attn.rs`): Layer 1 CPU + CUDA NVRTC kernels scattering new tokens `[N, H_kv, D]` into physical `[num_blocks, block_size, H_kv, D]` slabs (with fused INT8/FP8 quantization) and running non-contiguous Split-K FlashDecoding with online-softmax LSE reduction, GQA, sliding window, sink visibility (`t < num_sink_tokens || t >= ctx_len - window`), softcap, and on-the-fly dequantization.
- **`PagedBlockId`, `PageLeaseKind`, `KvQuantKind`** (`core/kv/types.rs`): Fixed-layout POD identifiers—4B `PagedBlockId(u32)`, 1B `PageLeaseKind` (`DmaRead`/`DmaWrite`/`HostSwapDma`), and 1B `KvQuantKind` (`UnquantizedDense`, `Fp8E4M3Fn`, `Fp8E5M2`, `Fp8E4M3Fnuz`, `Int4SymmetricGroup`, `Int4AsymmetricGroup`, `MlaCompressedLatent`, `TurboQuant3Bit`, `TurboQuant4Bit`).
- **`KvPageEntry` (16B), `KvRewindReceipt` (32B), `KvBlockQuantDesc` (48B), `SeqLayerReady` (64B)** (`core/kv/types.rs`): Compile-time size/alignment-verified Pure C99 PODs. `KvBlockQuantDesc` computes exact `block_bytes` for dense F32 and TurboQuant 3/4-bit layouts, emits a FNV-1a 32-bit `quant_fingerprint()` preventing cross-precision radix cache poisoning, and checks hardware dtype compatibility via `resolve_dtype_for_profile`. `SeqLayerReady` embeds a 24B `HalEventToken` DMA fence for zero-latency scheduler wakeups (`deliver_to`).
- **`PagedKvPool`, `PagedBlockLease`, `PageLeaseGuard`** (`core/kv/pool.rs`): Physical page pool using a single bit-packed `AtomicU64` state word per block (`[ref:24 | dma_pin:24 | gen:12 | flags:4]`). `PagedBlockLease` provides RAII ref-counted ownership, `clone_ref()` ($O(1)$ CoW), and `acquire_dma_pin()`. `PageLeaseGuard` seals physical pages against preemption, eviction, and speculative UAF rewind until DMA completion (`dma_pin_cnt == 0`).
- **`KvBlockTable` (`PagedKvBlockTable`) & `KvCacheManager`** (`core/kv/manager.rs`): Per-sequence logical-to-physical mapping with `attach_prefix_leases`, `cow_fork`, and `truncate_to_tokens` (immediately freeing unpinned tail pages while marking DMA-pinned pages `FLAG_DEFERRED_RECLAIM`). `KvCacheManager` orchestrates multi-sequence allocation, reserve prewarming, OOM recovery (`OOM_PRIORITY = 48`, strictly out-of-lock drops), fork-epoch safety (`ForkEpochStamp`), and host swap-out/in.
- **`RadixEdgeKey`** (`core/prefix_radix.rs`): Collision-proof 4-tuple isolation key `(page_tokens, adapter_slot_id, mm_hash: ModalityHash, quant_fingerprint)` with precomputed 64-bit FNV-1a hash—structurally preventing cross-LoRA, cross-multimodal, and cross-precision KV cache poisoning.
- **`PrefixCacheMetrics` (64B POD), `RadixEvictionGuard`, `PrefixMatchResult`, `PrefixRadixCache`** (`core/prefix_radix.rs`): Arena-backed LRU radix prefix cache (`OOM_PRIORITY = 8`, reclaimed first in the OOM ladder) offering `match_prefix_and_fork` ($O(1)$/page CoW + RAII branch eviction seal), `insert_committed_prefix`, `release_sequence_prefix_refs`, and DMA-pin-safe `evict_lru_pages` (skipping pinned pages and dropping leases strictly outside locks).

---

### 4.2 StreamingLLM, SnapKV, FastKV (TSP), DuoAttention & Quest Dynamic Block-Sparsity

#### Paper Citations
- **StreamingLLM**: Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. *"Efficient Streaming Language Models with Attention Sinks"*. ICLR 2024. [`arXiv:2309.17453`](https://arxiv.org/abs/2309.17453)
- **SnapKV**: Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, Deming Chen. *"SnapKV: LLM Knows What You are Looking for Before Generation"*. NeurIPS 2024. [`arXiv:2404.14469`](https://arxiv.org/abs/2404.14469)
- **FastKV (TSP)**: Dongwon Jo, Jiwon Song, Yulhwa Kim, Jae-Joon Kim. *"FastKV: KV Cache Compression for Fast Long-Context Processing with Token-Selective Propagation"*. ACL Findings 2025. [`arXiv:2502.01068`](https://arxiv.org/abs/2502.01068)
- **DuoAttention**: Guangxuan Xiao, Jiaming Tang, Jingwei Zuo, Junxian Guo, Shang Yang, Haotian Tang, Yao Fu, Song Han. *"DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads"*. ICLR 2025. [`arXiv:2410.10819`](https://arxiv.org/abs/2410.10819)
- **Quest**: Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, Song Han. *"Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference"*. ICML 2024. [`arXiv:2406.10774`](https://arxiv.org/abs/2406.10774)

#### Core Insight & Mathematical Formulation
- **StreamingLLM**: Retains $S_{\text{sink}}$ initial tokens (absorbing excess softmax probability mass) plus a rolling window of $W$ recent tokens, keeping KV memory $O(1)$ across infinite generation streams.
- **SnapKV**: Uses the prompt's trailing observation window $W_{\text{obs}}$ to vote on historical token importance $I_{h, j} = \frac{1}{W_{\text{obs}} g}\sum_{q \in W_{\text{obs}}}\sum_{h_q \in G(h)} \operatorname{softmax}(q_{h_q}^\top K_h / \sqrt{d})_j$, smooths $I_{h,\cdot}$ via 1D pooling (`Max` or `Avg` of kernel $k$) to preserve contiguous semantic clusters, pins sinks + observation window, and retains top-$K$ middle tokens per head.
- **FastKV (TSP)**: Evaluates importance at a chosen mid-depth layer $\ell_{\text{TSP}}$ and propagates only a fraction $\rho_{\text{TSP}}$ of hidden states to deeper layers (reducing prefill FLOPs), cleanly **decoupling** prefill token propagation from per-layer SnapKV decoding retention budgets.
- **DuoAttention**: Separates KV heads globally into **Retrieval heads** (retaining full or SnapKV-budgeted KV) and **Streaming heads** (using bounded sink + window KV), reordering projection weights so both subsets occupy contiguous head slices with zero gather overhead.
- **Quest**: Keeps all physical KV blocks intact losslessly while maintaining per-block coordinate bounding boxes $(k_{\min}[b,h,d], k_{\max}[b,h,d])$ and scoring each candidate block against the live decode query via its exact dot-product upper bound:

$$U_{b, h_{kv}} = \max_{h_q \in G(h_{kv})} \tau \sum_{d=0}^{D-1} \max\!\left(q_{h_q,d} \cdot k_{\min}[b,h_{kv},d],\ q_{h_q,d} \cdot k_{\max}[b,h_{kv},d]\right)$$

#### SynOP Implemented Objects (`synop-compute/src/kv_compress_ops.rs`, `serving_attn.rs`, `synop-serve/src/exec/composable_kv/`)
- **`KvPoolKind` & `ObsWindowSelectParams`** (`kv_compress_ops.rs`): 1D pooling enum (`Max`/`Avg`) and selection parameter bundle (`obs_window`, `num_sink_tokens`, `kv_budget`, `pool_kernel`, `pool_kind`, `scale`, `logit_softcap`, `shared_across_heads`).
- **`obs_window_attn_scores`, `pool1d_importance_scores`, `select_obs_window_indices`, `gather_kv_by_head_indices`** (`kv_compress_ops.rs`): Complete Layer 1 CPU + CUDA NVRTC pipeline computing GQA-averaged causal observation-window attention scores `[H_kv, S]`, symmetric 1D pooling, strictly ascending deterministic kept-index selection (`[K]` shared or `[H_kv, K]` per-head), and dense KV compaction into `[K, H_kv, D]`.
- **`compute_head_retrieval_scores`, `reorder_weight_rows_by_heads`, `reorder_weight_cols_by_heads`** (`kv_compress_ops.rs`): Layer 1 DuoAttention calibration primitive computing middle-context attention mass `[H_kv]` ($S_{\text{sink}} \le t_k < t_q - W_{\text{recent}}$) and dtype-preserving (`F32`/`BF16`/`F16`) head permutation utilities for zero-gather contiguous retrieval/streaming splits.
- **`paged_kv_block_minmax_reset`, `paged_kv_block_minmax_update`, `quest_block_sparse_scores`** (`kv_compress_ops.rs`): Lock-free CUDA (`atomicCAS` float min/max) & CPU physical-block bounding-box maintenance and exact GQA upper-bound block scorer returning `[B, H_kv, max_blocks]` (`-1e30` for out-of-range, `+1e30` for unindexed sentinels).
- **`attention_sink_decode` & `attention_sink_decode_ex`** (`serving_attn.rs`): Decoupled StreamingLLM decoder executing `flash_attn_varlen` separately over pinned sink KV and sliding-window KV and merging both via exact `cascade_merge_lse` (with optional `logit_softcap`).
- **`KvCompressionCodec`, `AttentionExecutionMode`, `RecurrentKvCacheMode`, `LayerKvConfig`, `ServingComboSpec`** (`composable_kv/spec.rs`): Orthogonal composition matrix pairing 5 execution layouts (`FlashAttention`, `PagedAttention`, `AttentionSink`, `PagedAttentionSink`, `CascadePrefixPaged`) with 8 codecs (`F32`, `Int8PerToken`, `Fp8E4M3PerToken`, `TurboQuant2BitQjl`, `TurboQuant3BitFast`, `TurboQuant3BitQjl`, `TurboQuant4BitFast`, `TurboQuant4BitQjl`), plus `RecurrentKvCacheMode` (`PerLoop` vs `LastLoop`) for looped-depth models and heterogeneous `LayerKvConfig` (`qk_head_dim != v_head_dim`, per-layer `sliding_window`, `logit_softcap`, `attn_scale`).
- **`BlockSparseConfig`, `KvScorePoolMode`, `SnapKvConfig`, `FastKvTspConfig`, `KvPruningPolicy`** (`composable_kv/policy.rs`): Validated configuration structs with exact budget invariants (`obs_window + num_sink_tokens <= kv_budget`, `target_tsp_len`, `effective_layer_prefill_kv_len`).
- **`DuoLayerHeadSpec`, `DuoHeadProfile`, `DuoSplitRuntime`** (`composable_kv/policy.rs`, `duo_cache.rs`): Global cross-layer retrieval-head ranking (`from_scores`), GQA query-head order expansion (`q_head_order` / `inverse_q_head_order`), zero-dependency JSON roundtrip (`to_json` / `from_json`), and contiguous split sub-cache runtime (`ret_cache` + `str_cache` using `slice_dim` / `cat_dim` only on mixed layers).
- **`ComposableKvCache`, `ComposableKvStats`, `OffloadedKvSequence`** (`composable_kv/cache.rs`): Unified Layer 5 serving KV facade integrating all `ServingComboSpec` combinations, SnapKV/FastKV prefill pruning, Quest dynamic block-sparse decode (`set_block_sparse`), DuoAttention calibration taps (`start_duo_calibration` / `finish_duo_calibration`) and split execution (`new_with_duo_profile`), Cascade prefix batching (`attend_cascade_prefix_batch`), speculative verification (`verify_layer_causal`) and rollback (`rewind_sequence`), D2D CoW `fork_sequence`, and host preemption (`offload_sequence_to_host` / `restore_sequence_from_host`).

---

### 4.3 TurboQuant & 1-Bit QJL Unbiased Inner-Product Residual Correction

#### Paper Citations
- **QJL**: Amir Zandieh, Majid Daliri, Insu Han. *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*. AAAI 2025. [`arXiv:2406.03482`](https://arxiv.org/abs/2406.03482)
- **TurboQuant**: Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni. *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"*. ICLR 2026. [`arXiv:2504.19874`](https://arxiv.org/abs/2504.19874)

#### Core Insight & Mathematical Formulation
Data-oblivious online vector quantization eliminates calibration passes and per-block min/max metadata overhead:
1. **Orthogonal Random Preconditioning**: Applies an orthogonal randomized Hadamard rotation $R = \frac{1}{\sqrt{D}} H_D D_{\text{sign}}$ ($O(D \log D)$ in-register Fast Walsh-Hadamard Transform, exact $R^\top R = I$) to normalized vectors $u = x / \|x\|_2$, making coordinates approximately i.i.d. $\mathcal{N}(0, 1/D)$.
2. **Stage 1 — Optimal Lloyd-Max Scalar Quantization (PolarQuant)**: Quantizes each rotated coordinate of $u$ to 2, 3, or 4 bits using exact Gaussian Max-Lloyd centroids scaled by $1/\sqrt{D}$, storing only the bit-packed codes and one FP32 norm $r = \|x\|_2$.
3. **Stage 2 — 1-Bit QJL Unbiased Inner-Product Residual Correction**: Because MSE-optimal quantizers introduce inner-product bias on Keys, the unit-sphere residual $e = u - \hat{u}$ is projected through an independent randomized transform $S$, storing $\gamma = \|e\|_2$ and 1-bit signs $z = \operatorname{sign}(S e) \in \{\pm 1\}^D$. The inner product estimator $\hat{y} = r \left(\langle R q, \hat{u} \rangle + \gamma \sqrt{\frac{\pi}{2}}\frac{1}{D}\langle S q, z \rangle\right)$ is **strictly unbiased** ($\mathbb{E}[\hat{y}] = \langle q, x \rangle$).
4. **Zero-Inverse-Rotation Decode**: Because $R$ is orthogonal, $\langle q, k \rangle = \langle R_k q, R_k k \rangle$ and $\sum_j p_j v_j = R_v^\top \left(\sum_j p_j (R_v v_j)\right)$: each query is rotated once, all K/V pages are scored and accumulated directly in rotated space, and a single inverse transform $R_v^\top$ runs on the final reduced output.

#### SynOP Implemented Objects (`synop-compute/src/turboquant.rs`)
- **`TurboQuantBits`**: `#[repr(u8)]` enum (`Bits2 = 2`, `Bits3 = 3`, `Bits4 = 4`) with `from_u8`, `bits()`, and `packed_bytes(head_dim)`.
- **`TurboQuantConfig`**: Per-layer quantization config (`bits_k`, `bits_v`, `enable_qjl_k`, deterministic SplitMix64 seeds `seed_k`, `seed_v`, `seed_qjl`) with named presets `balanced_3bit_qjl`, `fast_3bit`, `ultra_2bit_qjl`, `high_4bit`, `for_layer`, plus exact `effective_bits_per_elem` and `compression_ratio_vs_bf16`.
- **`LLOYD_MAX_2BIT`, `LLOYD_MAX_2BIT_THRESH`, `LLOYD_MAX_3BIT`, `LLOYD_MAX_3BIT_THRESH`, `LLOYD_MAX_4BIT`, `LLOYD_MAX_4BIT_THRESH`**: Exact precomputed Max-Lloyd Gaussian `N(0, 1)` centroids and decision boundaries (4, 8, and 16 levels).
- **`validate_turboquant_head_dim`**: Enforces power-of-2 `head_dim` in `[16, 512]` required for in-register WHT butterfly stages.
- **`TurboQuantPagedKvBuffers`**: Physical paged pool owning `k_packed`, `v_packed` (`U8`), `k_norms`, `v_norms` (`F32`), and optional `k_qjl_signs` (`[B_phys, blk, H_kv, D/8]` `U8`) & `k_qjl_gammas` (`F32`), with `allocate` and `total_bytes`.
- **`turboquant_paged_kv_scatter`, `turboquant_paged_attention_splitk`, `turboquant_dequantize_slots`**: CPU + CUDA NVRTC kernels executing on-the-fly WHT rotation + Lloyd-Max + QJL scatter into physical pages, zero-inverse-rotation Split-K FlashDecoding over packed pages, and exact slot dequantization.
- **`TurboQuantCompressedTensor`, `turboquant_quantize_kv`, `turboquant_dequantize_kv`**: Layout-agnostic contiguous compressed KV representation (`packed`, `norms`, optional `qjl_signs`/`qjl_gammas`) sharing the exact same WHT + Lloyd-Max + QJL kernels via zero-copy 1-block reshape (`as_single_block_k_v`).
- **`turboquant_flash_attention`, `turboquant_flash_attention_ex`, `turboquant_sink_attention`, `turboquant_sink_attention_ex`**: Zero-inverse-rotation contiguous TurboQuant FlashAttention (with `sliding_window` and `logit_softcap`) and hybrid StreamingLLM Attention Sink × TurboQuant (keeping sink tokens in exact FP32 while compressing the sliding window with TurboQuant and merging via `cascade_merge_lse`).

---

## Section 5: Linear Attention, State Space Models, Delta-Rule RNNs & Test-Time Memory

### 5.1 Linear Attention, RetNet, GLA & MiniMax-01 Lightning Attention (Additive & Gated Decay)

#### Paper Citations
- **Linear Attention**: Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret. *"Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"*. ICML 2020. [`arXiv:2006.16236`](https://arxiv.org/abs/2006.16236)
- **RetNet**: Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, Furu Wei. *"Retentive Network: A Successor to Transformer for Large Language Models"*. 2023. [`arXiv:2307.08621`](https://arxiv.org/abs/2307.08621)
- **Gated Linear Attention (GLA)**: Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim. *"Gated Linear Attention Transformers with Hardware-Efficient Training"*. ICML 2024. [`arXiv:2312.06635`](https://arxiv.org/abs/2312.06635)
- **MiniMax-01 Lightning Attention**: MiniMax. *"MiniMax-01: Scaling Foundation Models with Lightning Attention"*. 2025. [`arXiv:2501.08313`](https://arxiv.org/abs/2501.08313)

#### Core Insight & Mathematical Formulation
Removing softmax exposes matrix-multiplication associativity, compressing history into a fixed-size matrix state $S_t \in \mathbb{R}^{D_k \times D_v}$ with $O(T)$ time and $O(1)$ inference memory:

$$S_t = \operatorname{Diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad y_t = S_t^\top q_t$$

- **StandardLinear**: Kernel feature map $\phi(x) = \operatorname{ELU}(x) + 1$, $\alpha_t = \mathbf{1}$, $\beta_t = 1$.
- **RetNet**: Fixed multi-scale per-head geometric decay $\gamma_h = 1 - 2^{-5 - h}$, $\beta_t = 1$.
- **GLA**: Data-dependent channel-wise forget gate $\alpha_t = \sigma(W_\alpha x_t) \in (0, 1)^{D_k}$ with gated RMSNorm output.
- **Lightning Attention**: Depth- and head-scaled fixed exponential slope decay $\gamma_{l,h} = \exp\!\left(-2^{-8(h+1)/H}\cdot\max(1 - l/L, 0.1)\right)$ paired with SiLU-activated Q/K/V and gated RMSNorm readout in hybrid linear+GQA stacks.

#### SynOP Implemented Objects (`synop-nn/src/linear_attn/`, `synop-compute/src/specialized_ops.rs`, `SynOP-Serve/src/models/hybrid_sequence.rs`)
- **`LinearAttnRecurrenceMode`** (`crates/synop-compute/src/specialized_ops.rs`): Enum separating `Additive` ($S_t = \operatorname{Diag}(\alpha_t)S_{t-1} + \beta_t k_t v_t^\top$) from `GatedDelta` ($S_{\text{dec}} = \operatorname{Diag}(\alpha_t)S_{t-1},\ u_t = S_{\text{dec}}^\top k_{\text{erase},t},\ S_t = S_{\text{dec}} + \beta_t k_t(v_t - u_t)^\top$).
- **`linear_attention_recurrence`** (`crates/synop-compute/src/specialized_ops.rs`): Unified Layer 1 CPU + CUDA NVRTC kernel (`synop_s_linear_attn_fwd`) over `q/k [B, H, T, D_k]` (`1 <= D_k <= 256`), optional decoupled `k_erase`, `v [B, H, T, D_v]`, scalar `[B, H, T, 1]` or vector `[B, H, T, D_k]` decay `alpha`, `beta [B, H, T]`, and optional `init_state [B, H, D_k, D_v]`, returning `(y, final_state)`.
- **`LinearAttentionVariant`** (`crates/synop-nn/src/linear_attn/mixer.rs`): 8-variant enum unifying `StandardLinear`, `RetNet`, `Gla`, `Mamba2Ssd`, `DeltaNet`, `Gdn`, `Gdn2`, and `Kda`.
- **`SequenceMixerKind` & `SequenceMixer`** (`crates/synop-nn/src/linear_attn/mixer.rs`): Dyn-compatible class-equivalence SPI (`mixer_kind`, `d_model`, `is_recurrent_o1`, `recurrent_state_shape`, `forward_sequence_with_state`) implemented uniformly by `UniversalAttention`, `LinearAttention`, `SsmBlock`, and `SparseAttentionBlock`.
- **`LinearAttentionConfig` & `LinearAttention`** (`crates/synop-nn/src/linear_attn/layer.rs`): Layer 3 module implementing `Module + PortModule + SequenceMixer` (with `PORT_STATE_IN` / `PORT_STATE_OUT` and full `ParamOverlay`), owning variant-specific projections (`wq`, `wk`, optional `wk_erase`, `wv`, optional low-rank `w_alpha_in`/`w_alpha_out`, optional `w_beta`, optional `w_g_in`/`w_g_out`, `out_norm`, `wo`), device-resident L2 QK normalization (`eps=1e-6`), and `exp(-softplus(x))` clamping.
- **`HybridSequenceBlock`** (`crates/synop-nn/src/linear_attn/mixer.rs`): Polymorphic Transformer/Hybrid block holding `norm1`, `mixer: Arc<dyn SequenceMixer>`, `norm2`, and SwiGLU FFN (`w_gate`, `w_up`, `w_down`), enabling arbitrary hybrid ratios (e.g., 3:1 GDN:GQA, 3:1 KDA:MLA, Jamba/Zamba) via one `PortModule` interface.
- **`LightningLinearLayer`** (`SynOP-Serve/src/models/hybrid_sequence.rs`): Production MiniMax-01/M1 layer owning `q_proj`, `k_proj`, `v_proj`, `g_proj`, `o_proj`, `norm_w`, and depth-scaled `head_decay [num_heads]`, dispatching recurrent updates with $O(1)$ state carryover.

---

### 5.2 Mamba (S6) & Mamba-2 State Space Duality (SSD)

#### Paper Citations
- **Mamba (S6)**: Albert Gu, Tri Dao. *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*. COLM 2024. [`arXiv:2312.00752`](https://arxiv.org/abs/2312.00752)
- **Mamba-2 (SSD)**: Tri Dao, Albert Gu. *"Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality"*. ICML 2024. [`arXiv:2405.21060`](https://arxiv.org/abs/2405.21060)

#### Core Insight & Mathematical Formulation
- **Mamba (Selective SSM / S6)**: Replaces LTI SSM parameters with input-dependent projections $(\Delta_t, B_t, C_t)$, discretizing via zero-order hold $\bar{A}_t = \exp(\Delta_t A)$, $\bar{B}_t = \Delta_t B_t$ into the selective recurrence $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t^\top h_t + D x_t$, preceded by a short causal depthwise `Conv1d + SiLU` and followed by SiLU multiplicative gating.
- **Mamba-2 (State Space Duality)**: Proves that scalar-identity structured SSMs ($A_t = a_t I$) are dual to masked linear attention over $N$-semiseparable matrices, enabling Tensor-Core chunkwise matrix multiplications and direct execution through the unified additive linear-attention recurrence (`alpha = exp(-softplus(g))`, `beta = softplus(dt)`).

#### SynOP Implemented Objects (`synop-compute`, `synop-nn`, `synop-serve`, `SynOP-Serve`)
- **`ssm_scan` & `ssm_scan_bwd`** (`crates/synop-compute/src/specialized_ops.rs`): General CPU + CUDA selective scan (`n_state <= 32`) returning `(y, h_states)` and analytical backward `(dx, da, db, dc)` integrated into `synop-math::Tape`.
- **`mamba1_s6_fwd`, `mamba2_ssd_fwd`, `mamba3_fwd`, `s4_fwd`, `lmu_fwd`, `hippo_matrix`** (`crates/synop-compute/src/ops.rs`): Dedicated Layer 1 CPU + CUDA kernels covering Mamba-1 S6 (`N <= 64`, optional `d_skip` & `z_gate`), Mamba-2 SSD (`N <= 256`, returning `(out, final_state)`), Mamba-3 (5D MIMO exponential-trapezoidal + complex RoPE state), S4 complex diagonal global FFT convolution (`cuFFT` on CUDA), Legendre Memory Unit (`lmu_fwd`), and HiPPO (`"legs"`/`"legt"`) state-matrix construction.
- **`causal_conv1d_silu`** (`crates/synop-compute/src/hybrid_ops.rs`): Unified prefill / chunked-prefill / $O(1)$ decode depthwise causal Conv1d + SiLU kernel (`x [B, C, S]`, `weight [C, K]` or `[C, 1, K]`, `K >= 2`) updating the `[B, C, K-1]` ring buffer `conv_state` in-place on CPU & CUDA NVRTC.
- **`SsmBlock`** (`crates/synop-nn/src/specialized.rs` & `linear_attn/mixer.rs`): Layer 3 selective SSM module (`w_a`, `w_b`, `w_c`, `w_out`) implementing `Module + UnaryModule + PortModule + SequenceMixer` (`SequenceMixerKind::StateSpaceModel`, `is_recurrent_o1() == true`).
- **`parallel_associative_scan` & `parallel_associative_scan_bwd`** (`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`): Blelloch work-efficient tree-parallel prefix scan for general linear recurrences $h_t = a_t h_{t-1} + b_t$ using the associative operator $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\ a_2 b_1 + b_2)$ on CPU and CUDA NVRTC (`synop_parallel_assoc_scan_f32`), with exact reverse-mode backward.

---

### 5.3 DeltaNet, Gated DeltaNet (GDN), DeltaProduct, Kimi Delta Attention (KDA) & RWKV-7 "Goose"

#### Paper Citations
- **DeltaNet**: Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim. *"Parallelizing Linear Transformers with the Delta Rule over Sequence Length"*. NeurIPS 2024. [`arXiv:2406.06484`](https://arxiv.org/abs/2406.06484)
- **Gated DeltaNet (GDN)**: Songlin Yang, Jan Kautz, Ali Hatamizadeh. *"Gated Delta Networks: Improving Mamba2 with Delta Rule"*. ICLR 2025. [`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464)
- **DeltaProduct**: Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi. *"DeltaProduct: Increasing the Expressivity of DeltaNet Through Products of Householders"*. 2025. [`arXiv:2502.10297`](https://arxiv.org/abs/2502.10297)
- **Kimi Linear / Kimi Delta Attention (KDA)**: Kimi Team (Moonshot AI). *"Kimi Linear: An Expressive, Efficient Attention Architecture"*. 2025. [`arXiv:2510.26692`](https://arxiv.org/abs/2510.26692)
- **RWKV**: Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Stella Biderman, et al. *"RWKV: Reinventing RNNs for the Transformer Era"*. EMNLP 2023. [`arXiv:2305.13048`](https://arxiv.org/abs/2305.13048)
- **RWKV-7 "Goose"**: Bo Peng, Ruichong Zhang, Daniel Goldstein, Eric Alcaide, Haowen Hou, Janna Lu, et al. *"RWKV-7 "Goose" with Expressive Dynamic State Evolution"*. 2025. [`arXiv:2503.14456`](https://arxiv.org/abs/2503.14456)

#### Core Insight & Mathematical Formulation
Additive linear attention suffers from associative-memory interference because new key-value pairs simply pile onto $S_t$. **Delta-rule linear RNNs** perform targeted erasure and error-driven memory updates via generalized Householder transitions:

$$S_{\text{dec}} = \operatorname{Diag}(\alpha_t)\, S_{t-1}, \qquad S_t = S_{\text{dec}}\!\left(I - \beta_t k_{\text{erase},t} k_t^\top\right) + \beta_t v_t k_t^\top = S_{\text{dec}} + \beta_t \left(v_t - S_{\text{dec}}^\top k_{\text{erase},t}\right) k_t^\top$$

- **DeltaNet**: $\alpha_t = 1$, $k_{\text{erase}} = k$ (L2-normalized), $\beta_t \in (0, 2)$ allowing full reflections ($\beta = 2$) and exact erasures ($\beta = 1$).
- **Gated DeltaNet (GDN)**: Combines Mamba-2's scalar head forget gate $g_t = -\exp(A_{\log})\,\operatorname{softplus}(a_t + \text{dt\_bias})$, $\alpha_t = \exp(g_t)$ with the delta rule and Grouped-Value Attention ($H_v / H_k$).
- **DeltaProduct**: Applies $n_h \ge 1$ sequential rank-1 Householder micro-steps per token ($H_t = \prod_{j=1}^{n_h} (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$) with optional negative eigenvalues (`allow_neg_eigval => beta = 2 * sigmoid(b)`), transcending $\mathsf{TC}^0$ state-tracking limits.
- **Kimi Delta Attention (KDA)**: Introduces fine-grained low-rank per-channel decay $\alpha_t = \exp(-\operatorname{softplus}(W_b\,\operatorname{SiLU}(W_a x_t))) \in (0,1)^{D_k}$, $\beta_t \in (0, 1)$, L2-normalized Q/K, and low-rank SiLU output gating, paired 3:1 with MLA.
- **RWKV-7 "Goose" & GDN-2**: Generalizes the delta transition with channel-wise decay and decoupled removal/replacement keys ($k_{\text{erase},t} \neq k_t$), provably recognizing all regular languages in $O(1)$ per-step memory.

#### SynOP Implemented Objects (`synop-compute`, `synop-nn`, `synop-serve`, `SynOP-Serve`)
- **`gated_deltanet_recurrence`** (`crates/synop-compute/src/hybrid_ops.rs`): Exact CPU + CUDA NVRTC kernel for Gated DeltaNet supporting GVA (`H_v % H_k == 0`), fused L2-normalization (`eps = 1e-6`), `q / sqrt(D_k)`, $g = -\exp(a_{\log})\operatorname{softplus}(a + \text{dt\_bias})$, $\beta = \sigma(b)$, and in-place FP32 state update `[B, H_v, D_k, D_v]`.
- **`gated_deltaproduct_recurrence`** (`crates/synop-compute/src/hybrid_ops.rs`): Exact CPU + CUDA NVRTC Householder-product kernel executing `n_h >= 1` micro-steps per token over 5D `k [B, S, n_h, H_k, D_k]` and `v [B, S, n_h, H_v, D_v]`, `allow_neg_eigval` (`beta = 2 * sigmoid(b)` vs `sigmoid(b)`), GVA, and in-place FP32 state `[B, H_v, D_k, D_v]`.
- **`adaptive_delta_state_update`** (`crates/synop-compute/src/hybrid_ops.rs`): Fused CPU + CUDA kernel computing $\text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$ with numerically clamped softplus for looped/adaptive-delta states.
- **`delta_seq_fwd` & `gdp_fwd`** (`crates/synop-compute/src/ops.rs`): General Layer 1 dispatchers covering `DeltaSeqMode` (`GLA`, `GatedDeltaNet`, `KDA`, `ComplexKDA`, `SolarDelta`, `Muir`) and rank-$n_h$ `gdp_fwd`.
- **`LinearAttentionVariant::{DeltaNet, Gdn, Gdn2, Kda}`** (`crates/synop-nn/src/linear_attn/`): Concrete Layer 3 configurations wiring L2 QK norm, decoupled `wk_erase` (`Gdn2` / RWKV-7), low-rank `w_alpha_in -> w_alpha_out` and `w_g_in -> w_g_out` (`Kda`), and `beta` scaling directly onto `linear_attention_recurrence(GatedDelta)`.
- **`PureRecurrentVariant` & `PureRecurrentConfig`** (`SynOP-Serve/src/models/pure_recurrent.rs`): Zero-KV-cache serving model family covering all 8 pure-recurrent variants (`Mamba1`, `Mamba2`, `Rwkv`, `Rwkv6`, `Rwkv7`, `Gla`, `RetNet`, `DeltaNet`) with token-shift WKV / decoupled-key RWKV-7 Goose and `ReLU^2` ChannelMix.
- **`RecurrentLayerState`, `RecurrentSeqSnapshot`, `OffloadedRecurrentSequence`, `RecurrentStatePool`** (`crates/synop-serve/src/exec/composable_kv/recurrent_pool.rs`): Model-agnostic Layer 5 $O(1)$ state pool managing per-layer `conv_state [1, conv_dim, conv_window]` and `rec_state [1, num_v_heads, head_k_dim, head_v_dim]` with stream-ordered CoW `snapshot`/`restore` (for speculative decode rollback) and transactional D2H/H2D preemption (`offload_sequence_to_host` / `restore_sequence_from_host`).
- **`RecurrentStateKind`, `StateSlotHandle` (16B POD), `StateSnapshotToken` (32B POD), `HybridSequenceState`, `PagedStatePool`** (`crates/synop-serve/src/core/state_and_online.rs`): Core Layer 5 ABA-generation-guarded CoW state pool wrapping Layer 4 `ModelStateSlot` across `SsmMambaSsd`, `LinearAttnFastWeight`, `RnnLstmGru`, `SpikingLifAlif`, `HybridKvPlusSsm`, and `HybridKvPlusSnn` with $O(1)$ `Arc` CoW snapshots (`0B` HBM copy).

---

### 5.4 Test-Time Training (TTT-Linear) & Titans Fast-Weight Neural Memory

#### Paper Citations
- **TTT**: Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, Carlos Guestrin. *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"*. ICML 2025. [`arXiv:2407.04620`](https://arxiv.org/abs/2407.04620)
- **Titans**: Ali Behrouz, Peilin Zhong, Vahab Mirrokni. *"Titans: Learning to Memorize at Test Time"*. NeurIPS 2025. [`arXiv:2501.00663`](https://arxiv.org/abs/2501.00663)

#### Core Insight & Mathematical Formulation
Rather than compressing context into a fixed linear vector or outer-product matrix, TTT and Titans treat the recurrent hidden state itself as **fast neural network weights** $(W_t, b_t)$ updated on-the-fly at inference time via self-supervised mini-batch gradient descent minimizing reconstruction error $\ell(W, b; x_k, x_v) = \frac{1}{2}\|x_k W + b - x_v\|_2^2$:

$$W_{\text{next}} = W_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r\, x_{k,r}^\top \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right), \qquad b_{\text{next}} = b_{\text{fast}} - \frac{1}{M}\sum_{r=1}^{M} \eta_r \!\left(x_{k,r} W_{\text{fast}} + b_{\text{fast}} - x_{v,r}\right)$$

$$y_r = x_{q,r} + \operatorname{LayerNorm}\!\left(x_{q,r} W_{\text{next}} + b_{\text{next}}\right)$$

#### SynOP Implemented Objects (`synop-compute`, `synop-nn`)
- **`ttt_linear_inner_step`** (`crates/synop-compute/src/special_domain_ops/scan_ttt.rs`): Layer 1 CPU + fused CUDA NVRTC (`synop_ttt_fast_weight_update_f32` + `synop_ttt_query_ln_residual_f32`) executing one mini-batch (`[M, D]`) inner-loop SGD step on `(w_fast [D, D], b_fast [D])` with token-wise adaptive learning rates `eta [M]`, followed by LayerNorm-residual query readout, returning `(output, w_fast_next, b_fast_next)`.
- **`TttLinearBlock`** (`crates/synop-nn/src/scientific.rs`): Layer 3 `Module + PortModule` owning `wk`, `wv`, `wq`, `w_lr` (emitting per-token $\eta_t = \text{base\_lr} \cdot \sigma(\text{lr\_logits}_t)$), `wo`, meta-learned initial fast weights `w_fast_init [D, D]` and `b_fast_init [D]`, and `norm: RmsNorm`. `forward_adapt_with_overlay` chunks `[seq_len, hidden_size]` into `mini_batch_size` windows, iteratively adapting `(w_fast, b_fast)` via `ttt_linear_inner_step` and returning `(residual_out, final_w_fast, final_b_fast)`.

---

## Section 6: Residual Highways, Conditional Memory & Dynamic Chunking

### 6.1 Hyper-Connections (HC), Birkhoff-Manifold mHC, Raon-mHC, Gated Residual & Attention Residuals (AttnRes)

#### Paper Citations
- **Hyper-Connections (HC)**: Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, Xun Zhou (ByteDance Seed). *"Hyper-Connections"*. ICLR 2025. [`arXiv:2409.19606`](https://arxiv.org/abs/2409.19606)
- **Manifold-Constrained Hyper-Connections (mHC)**: DeepSeek-AI. *"mHC: Manifold-Constrained Hyper-Connections"*. 2025. [`arXiv:2512.24880`](https://arxiv.org/abs/2512.24880)
- **KRAFTON Raon-mHC**: KRAFTON AI. *"Raon-1 / Raon-mHC Closed-Form Helmert-Radial Birkhoff Parameterization"*. Official Open Release. [`github.com/krafton-ai/Raon-1-mini`](https://github.com/krafton-ai/Raon-1-mini) · [`huggingface.co/KRAFTON/Raon-1-mini`](https://huggingface.co/KRAFTON/Raon-1-mini)
- **Attention Residuals (AttnRes)**: Kimi Team (Moonshot AI). *"Attention Residuals"*. 2026. [`arXiv:2603.15031`](https://arxiv.org/abs/2603.15031)

#### Core Insight & Mathematical Formulation
- **Hyper-Connections**: Expands the single residual stream $x \in \mathbb{R}^{D}$ into $n$ parallel branches $X \in \mathbb{R}^{n \times D}$ with learned pre-reduction $\alpha_{\text{pre}}$, cross-branch mixing matrix $H \in \mathbb{R}^{n \times n}$, and post-injection weights $\beta_{\text{post}}$:

$$u = \sum_{j=1}^n \alpha_{\text{pre}, j} X_j, \qquad X'_i = \sum_{j=1}^n H_{ij} X_j + \beta_{\text{post}, i}\, F(u)$$

- **mHC (Birkhoff Polytope Constraint)**: Unconstrained $H$ breaks identity preservation and explodes signal norms across depth. Constraining $H \in \mathcal{B}_n$ (doubly stochastic: $H_{ij} \ge 0$, $H \mathbf{1} = \mathbf{1}$, $\mathbf{1}^\top H = \mathbf{1}^\top$) guarantees spectral norm $\|H\|_2 \le 1$ and exact convex conservation:
  - **DeepSeek-V4 Sinkhorn-Knopp**: Alternating row/column normalizations of $\exp(M - \max M)$ for $K$ iterations.
  - **KRAFTON Raon Helmert-Radial (Zero-Iteration Exact Closed Form)**: Constructs the $(n \times (n-1))$ orthogonal **Helmert basis** $Q$ ($Q^\top \mathbf{1} = 0$, $Q^\top Q = I_{n-1}$), maps unconstrained $Z \in \mathbb{R}^{(n-1)\times(n-1)}$ to exact zero-sum perturbation $E = Q Z Q^\top$, shrinks radially around strictly positive interior center $B = \frac{1}{2}(I + \frac{1}{n}\mathbf{1}\mathbf{1}^\top)$ with $\rho = \max(0, \max_{i,j} -E_{ij}/B_{ij})$ to yield $\Phi = B + \frac{E}{1+\rho} \in \mathcal{B}_n$, and blends with identity $H = (1 - \gamma)I + \gamma\Phi$, $\gamma = \sigma(\eta)$.
- **Attention Residuals (Full & Block AttnRes)**: Eliminates PreNorm dilution by replacing uniform $+1$ depth accumulation with depth-wise softmax attention over prior layer/block summaries $\{v_i\}$ using a learned pseudo-query $w_l \in \mathbb{R}^D$:

$$h_l = \sum_i \operatorname{softmax}_i\!\left(\frac{\langle w_l,\ \operatorname{RMSNorm}(v_i)\rangle}{\sqrt{D}}\right) v_i$$

  Block AttnRes seals running sums every $B_{\text{blk}}$ layers, bounding depth memory at $O(N_{\text{blocks}})$ instead of $O(L)$.

#### SynOP Implemented Objects (`synop-compute/src/frontier_ops.rs`, `synop-nn/src/connections.rs`)
- **`mhc_branch_mix_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): Fused CPU + CUDA NVRTC kernel (`synop_mhc_branch_mix_fwd`) executing `out[t, i, d] = sum_j H[i, j] * streams[t, j, d] + beta_post[i] * sub_out[t, d]` over `[N, n_branches, D]` with zero host roundtrips.
- **`ResidualStreamState`** (`crates/synop-nn/src/connections.rs`): Tagged state container supporting `Single(DenseTensor)`, `MultiBranch { streams, batch, seq_len, num_branches, d_model }` (device-initialized via `init_multi_branch` / `multi_branch_init_fwd`), and `DepthHistory { current, block_summaries, partial_block, layers_in_current_block, block_size }` (`init_depth_history`).
- **`BirkhoffProjector`** (`crates/synop-nn/src/connections.rs`): Open SPI (`method_name`, `num_branches`, `param_len`, `project(&[f32]) -> Vec<f32>`) with two implementations:
  - **`SinkhornKnoppProjector`**: Stabilized iterative Sinkhorn-Knopp over $n^2$ raw parameters (`"mhc_sinkhorn_knopp"`).
  - **`RaonHelmertRadialProjector`** + **`build_helmert_basis`** + **`RaonProjectionDetail`**: Exact closed-form zero-iteration Birkhoff projector over $(n-1)^2$ parameters (`"mhc_raon_helmert_radial"`) exposing `project_detailed` returning `(H, Phi, E, rho, gamma)`.
- **`ResidualConnection`** (`crates/synop-nn/src/connections.rs`): Open SPI (`connection_name`, `num_branches`, `prepare_sublayer_input`, `merge_sublayer_output`, `merge_sublayer_output_with_overlay`, `collapse_to_single`, parameter introspection) with 5 concrete implementations covering 6 modes:
  - **`StandardResidual`**: Classic single-stream `x + F(x)`.
  - **`HyperConnection`**: Unconstrained $n$-branch widened residual stream.
  - **`ManifoldHyperConnection`**: Birkhoff-constrained mHC parameterized by `Arc<dyn BirkhoffProjector>` (`new_sinkhorn` / `new_raon_helmert`) with simplex-normalized `alpha_pre_logits` and `2 * sigmoid(beta_post_logits)`.
  - **`GatedResidualConnection`**: $n$-branch widened stream with mildly smoothed doubly-stochastic base `0.85 I + (0.15/n) 11^T` and per-token dynamic `gate_proj: Linear` dispatched to device-resident `gated_residual_mix_fwd` (with full `ParamOverlay`).
  - **`AttentionResidualConnection`**: Unified Full (`full_attn_res`, `block_size = 1`) and Block (`block_attn_res`, `block_size >= 2`) AttnRes stacking depth candidates on-device via `copy_async` and executing `attn_res_depth_mix_fwd` with zero host tensor readbacks.

---

### 6.2 Engram Conditional Memory ($O(1)$ Static N-Gram Lookup)

#### Paper Citation
- **Engram**: Xin Cheng, Wangding Zeng, Damai Dai, Qinyu Chen, Bingxuan Wang, Zhenda Xie, et al. (DeepSeek-AI & Peking University). *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"*. 2026. [`arXiv:2601.07372`](https://arxiv.org/abs/2601.07372)

#### Core Insight & Mathematical Formulation
Complementary to MoE's *conditional computation*, **Engram** provides native $O(1)$ *conditional memory lookup* for static linguistic and factual patterns:
1. **Tokenizer Canonicalization**: Collapses case, whitespace, and tokenizer prefix variants (`Ġ`, `▁`) into canonical token IDs so semantically equivalent N-grams share table slots.
2. **Multi-Head Prime-Bucket N-Gram Hashing**: Hashes trailing $n$-grams ($n \in \{2, 3, \dots\}$) across $K$ independent heads with distinct prime bucket counts to suppress hash collisions, averaging retrieved embeddings $e_t = \frac{1}{K}\sum_{h=1}^K E[\text{hash}_h(c_{t-n+1..t})]$.
3. **Context-Aware Memory Gate**: Suppresses retrieved memory when local context conflicts with static N-gram priors via RMSNorm dot-product gating:

$$g_t = \sigma\!\left(\frac{\langle \operatorname{RMSNorm}(h_t),\ \operatorname{RMSNorm}(W_k e_t)\rangle}{\sqrt{D}}\right), \qquad h'_t = h_t + g_t \cdot (W_v e_t)$$

Because hash addresses depend purely on token IDs, multi-GB static tables can reside in Host/CXL DRAM (`HostOffload`) with deterministic zero-VRAM prefetching.

#### SynOP Implemented Objects (`synop-compute/src/frontier_ops.rs`, `synop-nn/src/engram.rs`)
- **`engram_multihead_lookup_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): CPU + CUDA NVRTC kernel (`synop_engram_multihead_lookup_fwd`) performing bounds-checked multi-head table gather and $1/K$ averaging over `table [E, d_mem]` and `indices [T, K] (I32)`.
- **`TokenCanonicalizer` & `LutTokenCanonicalizer`** (`crates/synop-nn/src/engram.rs`): Open SPI and precomputed LUT canonicalizer (`from_vocab_surfaces`, `identity`, `unique_canonical_count`) stripping whitespace / `Ġ` / `▁` and lowercasing ASCII tokens.
- **`MultiHeadNgramHasher`** (`crates/synop-nn/src/engram.rs`): Deterministic $O(T \cdot K)$ multi-order N-gram hasher assigning distinct consecutive prime bucket sizes (`next_prime(base_buckets + h * 7)`) and flat table offsets, handling BOS padding sentinels cleanly in `hash_sequence`.
- **`MemoryTableResidency`, `EngramConfig`, `EngramMemoryBlock`** (`crates/synop-nn/src/engram.rs`): Layer 3 `Module + PortModule` (`PORT_HIDDEN`, `PORT_TOKEN_IDS`) supporting both `DeviceHbm` (HBM-resident CUDA gather) and `HostOffload` (`permanent_table_device_bytes() == 0`, gathering only active batch rows from host RAM). Owns `w_k`, `w_v`, `norm_h`, `norm_k`, propagates `ParamOverlay`, and executes device-resident context gating via `engram_context_gate_fwd`.

---

### 6.3 H-Net: Tokenizer-Free Dynamic Chunking Hierarchical Network

#### Paper Citation
- **H-Net**: Sukjun Hwang, Brandon Wang, Albert Gu. *"Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"*. 2025. [`arXiv:2507.07955`](https://arxiv.org/abs/2507.07955)

#### Core Insight & Mathematical Formulation
Replaces fixed BPE tokenizers with end-to-end learned hierarchical segmentation directly over raw UTF-8 bytes:
1. **Byte Encoder**: Fine-grained $O(S)$ recurrent encoder (`LinearAttention` GDN/KDA or SSM) maps raw bytes to contextual representations $h_t$.
2. **Cosine-Dissimilarity Boundary Router**: Predicts chunk-start probability from adjacent representations: $p_t = \frac{1}{2}\!\left(1 - \cos(W_q h_t,\ W_k h_{t-1})\right)$, emitting boundary bit $b_t = \mathbb{I}[p_t \ge \tau]$ (with $b_0 = 1$).
3. **Ragged Packing & Main Backbone**: Extracts only boundary positions into zero-padding ragged chunks `[total_chunks, D_main]` indexed by `cu_seqlens`, executing a high-capacity Transformer backbone via `flash_attn_varlen`.
4. **EMA Smoothing & Confidence-Weighted DeChunking**: Smooths chunk outputs $\bar{z}_m = p_m z_m + (1 - p_m)\bar{z}_{m-1}$, broadcasts them back to byte resolution with straight-through confidence weighting $c_t = b_t p_t + (1 - b_t)(1 - p_t)$, adds the encoder residual $h_t + c_t \bar{z}_{m(t)}$, and decodes through a fine-grained byte decoder.

#### SynOP Implemented Objects (`synop-nn/src/hnet.rs`)
- **`HNetConfig`**: Configuration struct (`d_byte`, `d_main`, `n_main_heads`, `n_main_kv_heads`, `d_ff_byte`, `d_ff_main`, `boundary_threshold`, `norm_eps`) with `byte_level_default`.
- **`DynamicChunkRouter`**: Holds `wq`, `wk` (`Linear`) and clamped `threshold`, implementing `Module` and `route` returning `(probs: Vec<f32>, mask: Vec<bool>)` via `synop_math::cosine_similarity_f64`.
- **`HNetRaggedBackbone`**: Complete GQA Transformer + SwiGLU block (`norm1`, `wq/wk/wv/wo`, `norm2`, `w_gate/w_up/w_down`) operating natively on ragged `[total_chunks, d_main]` chunks with zero padding via Layer 1 `flash_attn_varlen(VarlenFlashAttnParams::causal)`.
- **`HNetBlock`**: Complete end-to-end `Module + PortModule` owning `byte_embed [256, d_byte]`, `byte_encoder: HybridSequenceBlock` (GDN `LinearAttention`), `router`, `up_proj`, `main_backbone`, `down_proj`, and `byte_decoder: HybridSequenceBlock`. Exposes `embed_utf8_batch` (zero-tokenizer raw UTF-8 ingestion), `forward_hnet_with_overlay`, and output port `PORT_CHUNK_RATIOS`.

---

## Section 7: Composable Sparse Mixture-of-Experts (MoE)

### 7.1 Switch, ST-MoE, MegaBlocks, Mixtral, DeepSeekMoE, Aux-Loss-Free Balancing & LatentMoE

#### Paper Citations
- **Switch Transformers**: William Fedus, Barret Zoph, Noam Shazeer. *"Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"*. JMLR 2022. [`arXiv:2101.03961`](https://arxiv.org/abs/2101.03961)
- **ST-MoE (Router Z-Loss)**: Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, William Fedus. *"ST-MoE: Designing Stable and Transferable Sparse Expert Models"*. 2022. [`arXiv:2202.08906`](https://arxiv.org/abs/2202.08906)
- **MegaBlocks (Dropless MoE)**: Trevor Gale, Deepak Narayanan, Cliff Young, Matei Zaharia. *"MegaBlocks: Efficient Sparse Training with Mixture-of-Experts"*. MLSys 2023. [`arXiv:2211.15841`](https://arxiv.org/abs/2211.15841)
- **Mixtral of Experts**: Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, et al. (Mistral AI). *"Mixtral of Experts"*. 2024. [`arXiv:2401.04088`](https://arxiv.org/abs/2401.04088)
- **DeepSeekMoE**: Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, et al. (DeepSeek-AI). *"DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models"*. ACL 2024. [`arXiv:2401.06066`](https://arxiv.org/abs/2401.06066)
- **Auxiliary-Loss-Free Load Balancing**: Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, Damai Dai (DeepSeek-AI). *"Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts"*. 2024. [`arXiv:2408.15664`](https://arxiv.org/abs/2408.15664)
- **LatentMoE (NVIDIA Nemotron 3)**: Pradeep Elango et al. (NVIDIA). *"LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts"*. 2026. [`arXiv:2601.18089`](https://arxiv.org/abs/2601.18089)

#### Core Insight & Mathematical Formulation
SynOP decomposes the full MoE design space into **6 orthogonal SPIs** capturing every major routing, stabilization, dispatch, and compression mechanism:
- **Affinity & Selection**: Computes router affinities $s_{t,e} = \operatorname{softmax}(W_g x_t)_e$ (Mixtral/Switch) or $\sigma(W_g x_t)_e$ (DeepSeek-V3), optionally restricting Top-$K$ selection to the top `topk_groups` expert groups scored by the sum of each group's top-2 affinities (`GroupLimitedTopK`) to bound inter-node Expert Parallelism (EP) communication.
- **Auxiliary-Loss-Free Load Balancing**: Adds a non-differentiable per-expert bias $b_e$ *exclusively* during Top-$K$ selection ($s_{t,e}^{\text{sel}} = s_{t,e} + b_e$) while computing output gate weights strictly from bias-free $s_{t,e}$, updating $b_e \leftarrow \operatorname{clamp}(b_e + \gamma\,\operatorname{sign}(\bar{L} - L_e))$ after each step without perturbing main-loss gradients.
- **Complementary Losses**: Supports Switch global load-balance loss $\mathcal{L}_{\text{switch}} = E \sum_e f_e P_e$, DeepSeek-V3 complementary sequence-wise balance loss $\mathcal{L}_{\text{seq}}$, and ST-MoE Router Z-Loss $\mathcal{L}_z = \frac{1}{T}\sum_t (\operatorname{logsumexp}(z_t))^2$.
- **Fine-Grained + Shared Experts**: Combines always-active shared experts (`SharedExpertBranch`, optionally sigmoid-gated) with fine-grained routed SwiGLU experts executed either droplessly (MegaBlocks variable-length contiguous slices) or under a hard capacity factor $\lceil c \cdot T \cdot K / E \rceil$.
- **LatentMoE Bottleneck**: Projects tokens through $W_{\text{down}}: D \to d_{\text{lat}}$ (with optional `RmsNorm`) prior to expert execution and EP All-to-All, expanding back via $W_{\text{up}}: d_{\text{lat}} \to D$ afterward—cutting communication and expert weight bandwidth by $D / d_{\text{lat}}$.

#### SynOP Implemented Objects (`synop-compute`, `synop-nn/src/moe/`)
- **`moe_topk_permute_fwd` & `moe_unpermute_combine_fwd`** (`crates/synop-compute/src/frontier_ops.rs`): CPU + CUDA NVRTC sparse gather/scatter-atomic kernels packing tokens into expert-contiguous buckets `[M, D]` and accumulating weighted expert outputs back to `[T, D]` (`atomicAdd` on CUDA).
- **`moe_topk_router`, `moe_swiglu_ffn`, `latent_moe_ffn`, `moe_load_balance_loss`, `moe_update_router_bias`** (`crates/synop-compute/src/ops.rs`): Fused Layer 1 CPU + CUDA MoE kernels supporting Softmax/Sigmoid routing with bias, grouped SwiGLU FFN, LatentMoE down/up projection with optional latent RMSNorm, Switch balance loss, and sign-based bias update.
- **`MoeTokenProjector`, `IdentityProjector`, `LatentBottleneckProjector`** (`crates/synop-nn/src/moe/router.rs`): SPI 1 switching seamlessly between standard $D$-dim MoE and NVIDIA LatentMoE (`w_down`, `w_up`, optional `latent_norm`, `compression_ratio()`, overlay-aware).
- **`AffinityKind`, `RoutingSelection`, `AuxLossFreeBiasState`, `MoeBalancePolicy`, `MoeRoutingTelemetry`, `TokenDropPolicy`, `MoeDispatchPolicy`, `MoeRoutingPlan`, `UniversalMoeRouter`** (`crates/synop-nn/src/moe/router.rs`): SPIs 2–4 implementing `Softmax`/`Sigmoid` affinities, `StandardTopK` / `GroupLimitedTopK`, `AuxLossFreeBiasState::update_from_loads`, combined Switch/Seq/Z-loss telemetry (`load_cv`, `max_overload_ratio`, `drop_rate`), and `Dropless` vs `CapacityFactor { factor, drop_policy: FirstCome | HighestProb }` dispatch planning.
- **`SwiGluExpert`, `SwiGluExpertBank`, `SharedExpertBranch`, `UniversalMoeConfig`, `UniversalMoeBlock`** (`crates/synop-nn/src/moe/block.rs`): SPIs 5–6 executing grouped contiguous D2D expert slices (`forward_grouped_with_overlay`), optional device-resident sigmoid-gated `SharedExpertBranch` (`row_sigmoid_scale_fwd`), and end-to-end `PortModule` orchestration (`forward_moe_with_overlay` + `update_load_balance_bias`).

---

## Section 8: Spatial Vision & 3D `SE(3)`-Invariant Geometric Attention

### 8.1 Axial Attention, Multi-Scale Deformable Attention & Swin Shifted-Window Attention

#### Paper Citations
- **Axial Attention**: Jonathan Ho, Nal Kalchbrenner, Dirk Weissenborn, Tim Salimans. *"Axial Attention in Multidimensional Transformers"*. 2019. [`arXiv:1912.12180`](https://arxiv.org/abs/1912.12180)
- **Deformable DETR (`MSDeformAttn`)**: Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai. *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*. ICLR 2021. [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159)
- **Swin Transformer**: Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo. *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*. ICCV 2021. [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030)

#### Core Insight & Mathematical Formulation
- **Axial Attention**: Factorizes 2D $O((HW)^2)$ or 3D $O((THW)^2)$ grid attention into sequential 1D passes along Height, Width (and optional Causal/Bidirectional Time), reducing cost to $O(HW(H+W))$ or $O(THW(T+H+W))$ while maintaining global receptive fields.
- **Multi-Scale Deformable Attention**: Attends each query $q$ exclusively to $P$ learned 2D sampling offsets $\Delta p_{hlp}$ around reference point $\hat{p}_{q,l}$ across $L$ feature pyramid levels via bilinear interpolation:

$$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}) = \sum_{h=1}^H W_h \left[\sum_{l=1}^L \sum_{p=1}^P A_{qhlp} \cdot W'_h\, x^l\!\left(\phi_l(\hat{p}_{ql}) + \Delta p_{qhlp}\right)\right]$$

- **Swin Window Attention**: Partitions 2D feature maps into non-overlapping $M \times M$ windows (`W-MSA`) alternating with cyclically shifted windows (`SW-MSA`) using a learnable 2D relative position bias table $B \in \mathbb{R}^{(2M-1)^2 \times H}$ indexed by $(\Delta y + M - 1)(2M - 1) + (\Delta x + M - 1)$.

#### SynOP Implemented Objects (`synop-nn/src/spatial_attn.rs`, `#![forbid(unsafe_code)]`)
- **`AxialAttentionConfig` & `AxialAttention`**: Configures (`new_2d`, `new_3d`) and composes device-resident `UniversalAttention` passes (`time_attn`, `height_attn`, `width_attn`) using zero-D2H `permute_nd` + `reshape` + optional residual skips in `forward_2d` (`[B, H, W, C]`) and `forward_3d` (`[B, T, H, W, C]`).
- **`ms_deform_attn_core_f32` & `ms_deform_attn_core_bwd_f32`**: Exact functional PyTorch-parity (`align_corners=False`, zero-padded boundary) multi-scale bilinear grid-sampling forward kernel and exact analytical backward returning `(d_value, d_sampling_locations, d_attention_weights)`.
- **`MSDeformAttnConfig` & `MultiScaleDeformableAttention`**: Complete Layer 3 module (`value_proj`, `sampling_offsets`, `attention_weights`, `output_proj`) computing softmax weights over $L \cdot P$ via `synop_math::softmax_slice_f32`, level-scaled coordinates `ref + offset / (W_l, H_l)`, and invoking `ms_deform_attn_core_f32`.
- **`SwinWindowAttention`**: Combines `cyclic_shift_2d_tensor`, `window_partition_2d_tensor`, `UniversalAttention` configured with `PositionEncodingKind::RelativeBias2D { window_h: window_size, window_w: window_size }`, `window_reverse_2d_tensor`, and inverse shift on a 100% device-resident path.

---

### 8.2 AlphaFold2: `SE(3)`-Invariant Point Attention (IPA), Triangle Pair Updates & FAPE

#### Paper Citation
- **AlphaFold2**: John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, et al. (DeepMind). *"Highly accurate protein structure prediction with AlphaFold"*. *Nature*, Vol. 596, pp. 583–589, 2021. [`DOI: 10.1038/s41586-021-03819-2`](https://doi.org/10.1038/s41586-021-03819-2)

#### Core Insight & Mathematical Formulation
Structural biology models operate over single residue representations $s \in \mathbb{R}^{N \times c_s}$, pairwise edge representations $z \in \mathbb{R}^{N \times N \times c_z}$, and per-residue 3D rigid-body frames $T_i = (R_i, t_i) \in \mathrm{SE}(3)$:
- **Invariant Point Attention (Algorithm 22)**: Combines scalar dot-product affinity, pair bias $b_{ij}^h$, and squared 3D Euclidean distance between query/key points transformed into global space via $T_i, T_j$:

$$a_{ij}^h = \operatorname{softmax}_j\!\left(w_L \left(\frac{(q_i^h)^\top k_j^h}{\sqrt{c}} + b_{ij}^h - \frac{\gamma_h w_C}{2} \sum_{p=1}^{N_{\text{qk}}} \left\|T_i(q_i^{h,p}) - T_j(k_j^{h,p})\right\|_2^2\right)\right)$$

  Weighted global value points $\sum_j a_{ij}^h T_j(v_j^{h,p})$ are pulled back into query residue $i$'s local frame $T_i^{-1}$ (concatenated with their L2 norms), guaranteeing exact $\mathrm{SE}(3)$ invariance under any global rigid transform $g \in \mathrm{SE}(3)$.
- **Triangle Multiplicative Update (Algorithms 11 & 12)**: Enforces metric triangle inequality over pairs via gated outgoing ($\sum_k a_{ik} \odot b_{jk}$) and incoming ($\sum_k a_{ki} \odot b_{kj}$) contractions.
- **Triangle Self-Attention (Algorithms 13 & 14)**: Performs pair-biased axial self-attention along rows (`StartingNode`, bias $b_{jk}$) and columns (`EndingNode`, bias $b_{ki}$) with sigmoid output gating.
- **FAPE Loss (Algorithm 28)**: Strictly $\mathrm{SE}(3)$-invariant clamped local-frame atom distance error $\frac{1}{N_{\text{f}} N_{\text{p}}}\sum_{i,j}\min\!\left(\|T_{\text{pred},i}^{-1}(x_{\text{pred},j}) - T_{\text{true},i}^{-1}(x_{\text{true},j})\|_2,\ d_{\text{clamp}}\right) / Z$.

#### SynOP Implemented Objects (`synop-nn/src/bio_attn.rs`, `#![forbid(unsafe_code)]`)
- **`Rigid3D`**: Batch of $N$ `SE(3)` rigid frames (`rot: Vec<[f32; 9]>`, `trans: Vec<[f32; 3]>`) backed by `synop_math::algebra::{SE3, SO3}` Lie-group primitives (`identity`, `rot_from_quat`, `frame_se3`, `from_se3_frames`, `apply_point`, `invert_apply_point`, `left_compose_global`).
- **`fape_loss`**: Exact clamped `SE(3)`-invariant Frame Aligned Point Error using `synop_math::analysis::vector_distance(..., NormKind::L2)`.
- **`IpaConfig` & `InvariantPointAttention`**: Complete AlphaFold2 Algorithm 22 module (`linear_q`, `linear_kv`, `linear_q_points`, `linear_kv_points`, `linear_b`, `head_weights` initialized at `0.54132485` so $\operatorname{softplus}(w) \approx 1.0$, `linear_out`) with exact scaling factors $w_L = \sqrt{1/3}$, $w_C = \sqrt{2 / (9 N_{\text{qk}})}$, multi-core CPU thread-pool parallelization (`parallel_for_chunks_mut`), and exact local-frame coordinate + norm concatenation.
- **`TriangleDirection` (`Outgoing`, `Incoming`) & `TriangleMultiplicativeUpdate`**: 100% device-resident gated pair update (`norm_in`, `linear_a_p/g`, `linear_b_p/g`, `norm_out`, `linear_z`, `linear_g`) executing outgoing (`a_c @ b_c^T`) and incoming (`a_c^T @ b_c`) contractions as batched GEMMs over `[c_hidden, N, N]` with zero D2H.
- **`TriangleAttnAxis` (`StartingNode`, `EndingNode`) & `TriangleAttention`**: 100% device-resident pair-biased Triangle Self-Attention (`norm`, `linear_q/k/v/b/g`, `linear_out`) executing row/column axis permutations (`permute_nd`), scaled batched GEMM + pair bias + softmax, and sigmoid output gating with zero D2H.
