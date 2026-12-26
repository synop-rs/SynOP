# Looped Architectures, NAVER DLoop Speculation & Hardware-Aware TPS Acceleration

:::tldr
- **Problem Solved** | Weight-tied looped (recurrent-depth) transformers increase reasoning depth without expanding parameter count, but naive $K$-loop decode multiplies HBM weight bandwidth by $K\times$, scales attention KV VRAM by $O(K)$, and stalls speculative decoding behind frequent target-model verifications.
- **Unified Stack** | Layer 0 (`synop-hal`) exposes CUDA L2 persistence pinning (`L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`); Layer 1 (`synop-compute`) supplies CPU + CUDA NVRTC hybrid loop kernels (`gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`); Layer 3 (`synop-nn`) implements NAVER AI Lab **DLoop** (`arXiv:2610.07659`, ICLR 2027) zero-extra-parameter confidence-gated looped speculative drafting (`DLoopSpeculativeDrafter<D>`); Layer 5 (`synop-serve`) provides `RecurrentKvCacheMode::{PerLoop, LastLoop}`, per-layer KV rewind, and the hardware-aware looped scheduling engine (`LoopedL2ResidencyPlanner`, `CrossLoopBatchScheduler`, `ContinuousDepthBatcher`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `LoopedTpsRooflineEstimator`); Layer 6 (`synop-framework::distill`) provides `DepthDistillationTrainer` (24th live trainer, strictly non-RL).
- **Platform Separation & Parity** | Core `SynOP` stays 100% model-agnostic (`INV-5`). External `SynOP-Serve` hosts NVIDIA Nemotron Dory 2.0 (`dory2` / `Dory2ForCausalLM`) on top of these primitives, and all 7 host languages (**Rust · Python zero-NumPy · TypeScript Node-API v9 · C99/C++20 · C#/.NET 8 · Java 23 Panama FFM · Go 1.22+ cgo**) expose verified parity.
:::

---

## 1. The Looped-Transformer Bandwidth Bottleneck

Repeating a weight-tied core block $K$ times per token trades parameter footprint for recurrent compute depth. Under naive single-sequence decode, executing $K$ loops reads the core weight tensor $W$ from HBM $K$ times per emitted token ($K \cdot |W|$ bytes/token), allocates $K$ independent KV cache layers per recurrent attention block, and forces speculative drafters to synchronize with the full $K$-loop target model after every draft burst.

SynOP addresses each bottleneck at its exact architectural layer while maintaining strict acyclic crate boundaries:

```mermaid
flowchart LR
    L0["L0 synop-hal<br/>CUDA L2 Pinning<br/>StreamL2PinGuard"]:::copper
    L1["L1 synop-compute<br/>GDP · AdaLN-RMSNorm<br/>Adaptive-Delta"]:::teal
    L3["L3 synop-nn<br/>DLoopSpeculativeDrafter<br/>Loop-Aware Loss"]:::teal
    L5["L5 synop-serve<br/>LastLoop KV · CDB<br/>LoopFold · LoopCache"]:::copper
    L6["L6 synop-framework<br/>distill::DepthDistillation<br/>Ladder / TopTeacher"]:::slate

    L0 --> L1 --> L3 --> L5
    L3 --> L6
    L5 --> L6
```

:::compare
@col a Naive K-Loop Autoregressive Execution
- Streams core weights from HBM $K$ times per token ($T \cdot K$ passes for $T$ tokens).
- Allocates $O(K)$ separate KV cache layers across recurrent iterations (`PerLoop` only).
- Halted tokens create warp/batch bubbles until the slowest sequence finishes $K_{\max}$ loops.
- Standard speculative drafting triggers a full target verification after every single draft stage.

@col b Hardware-Aware Looped Acceleration + DLoop
- **L2 Persistence + Folding**: Pins small cores or 1–2 layer micro-loops in GPU L2 SRAM (`StreamL2PinGuard`), and folds diagonal `(t, k)` waves (`LoopFoldPlanner`) from $T \cdot K$ to $T + K - 1$ passes.
- **$O(1)$ Recurrent KV (`LastLoop`)**: Reuses one KV slot per recurrent layer via `ComposableKvCache::rewind_layer_sequence`.
- **Loop-Step Refill & Compaction**: `ContinuousDepthBatcher` and `DynamicHaltingCompactor` compact ACT/Engram exits and backfill vacated slots at `loop = 0`.
- **Confidence-Gated DLoop**: `DLoopSpeculativeDrafter<D>` chains consecutive unverified stages via self-hidden states $\tilde{h}$ before a single joint target verify.
:::

---

## 2. Layer 0 Real CUDA L2 Persistence Pinning (`synop-hal`)

Weight-tied recurrent layers reuse the same parameter buffer on loops $2, \dots, K$. Layer 0 (`crates/synop-hal/src/core/{types,device}.rs`, `crates/synop-hal/src/accel/cuda/driver/backend.rs`) exposes hardware-agnostic L2 cache persistence primitives wired directly to the CUDA 11+ Driver API via dynamic `libcuda` dispatch:

- **Capability Discovery (`L2CacheCapabilities`)**: Probed per CUDA device from `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` (`108`) and `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE`. Reports `l2_cache_bytes`, `max_persisting_l2_bytes`, `max_access_policy_window_bytes`, and `supports_l2_pinning`. Unsupported backends (CPU, Metal, pre-Ampere GPUs) cleanly return `L2CacheCapabilities::unsupported_with_l2(...)` with `supports_l2_pinning = false`.
- **Validated Stream Window (`L2AccessPolicyWindow` & `L2AccessProperty`)**: Maps directly to `CUaccessPolicyWindow` and `CUaccessProperty` (`Normal = 0`, `Streaming = 1`, `Persisting = 2`). `L2AccessPolicyWindow::persisting(base_ptr, num_bytes, hit_ratio)` sets `hit_prop = Persisting` and `miss_prop = Streaming`, rejecting `base_ptr == 0` when `num_bytes > 0` (`HalError::NullPointer`) and non-finite or out-of-range `hit_ratio` outside `[0.0, 1.0]`.
- **Context & Stream Driver Operations (`HardwareDevice`)**:
  - `set_persisting_l2_cache_size(bytes)` clamps `bytes` to `max_persisting_l2_bytes` and invokes `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)`.
  - `reset_persisting_l2_cache()` invokes `cuCtxResetPersistingL2Cache()`.
  - `set_stream_l2_access_window(stream, window)` / `clear_stream_l2_access_window(stream)` invoke `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)`.
- **RAII Scope Guard (`StreamL2PinGuard<'a>`)**: `StreamL2PinGuard::pin(device, stream, window)` binds a persisting L2 window to `stream` and automatically clears it (`num_bytes = 0`, `Normal`) on `Drop` or explicit `release()`.

---

## 3. Layer 1 Hybrid Recurrent & Loop-Conditioning Primitives (`synop-compute`)

Layer 1 (`crates/synop-compute/src/hybrid_ops.rs`) provides three dense `F32` model-agnostic compute primitives with identical CPU and fused CUDA NVRTC execution paths plus C99 FFI parity (`synop_c_compute.h`):

### 3.1 Generalized Householder Gated DeltaProduct (`gated_deltaproduct_recurrence`)

Extends rank-1 Gated DeltaNet to $n_h \ge 1$ sequential rank-1 Householder micro-steps per token for prefill ($S \ge 1$) and $O(1)$ decode ($S = 1$) with Grouped-Value Attention (`H_v % H_k == 0`, `hk = hv / (H_v / H_k)`), updating `state: [B, H_v, D_k, D_v]` in place:

- **Inputs**: `q: [B, S, H_k, D_k]`, `k: [B, S, n_h, H_k, D_k]`, `v: [B, S, n_h, H_v, D_v]`, `a: [B, S, H_v]`, `b: [B, S, n_h, H_v]`, `a_log: [H_v]`, `dt_bias: [H_v]`, `allow_neg_eigval: bool`, `&mut state: [B, H_v, D_k, D_v]`.
- **Per-token recurrence** ($t = 0 \dots S-1$):

$$g_t = -\exp(a_{\log}) \cdot \operatorname{softplus}(a_t + b_{\Delta t}), \qquad S \leftarrow \exp(g_t)\, S$$

For each Householder step $j = 0 \dots n_h - 1$:

$$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + \varepsilon}}, \qquad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2.0 & \text{if } \texttt{allow\_neg\_eigval} \\ 1.0 & \text{otherwise} \end{cases}$$

$$S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}\left(v_{t,j} - S^\top \hat{k}_{t,j}\right)\right)^\top, \qquad y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + \varepsilon}\,\sqrt{D_k}}\right)$$

With `allow_neg_eigval = true`, $\beta_{t,j} \in (0, 2)$ permits negative eigenvalues in the transition operator $I - \beta_{t,j}\hat{k}_{t,j}\hat{k}_{t,j}^\top$ (Householder reflections as $\beta_{t,j} \to 2$), yielding rank-$n_h$ orthogonal state updates per token.

### 3.2 Adaptive LayerNorm RMSNorm (`adaln_rmsnorm`)

Modulates RMSNorm outputs using per-loop or per-token conditioning vectors (`x: [..., D]`, `weight: [D]`, broadcastable `scale`, `shift`, finite `eps >= 0`):

$$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$

### 3.3 Adaptive-Delta Loop-Seam State Update (`adaptive_delta_state_update`)

Interpolates recurrent state across loop boundaries (`state`, `proposal: [..., D]`, `gate_logits: [..., 1 | D]`, `base_alpha_raw: [1 | D]`):

$$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$

using numerically stabilized $\operatorname{softplus}(u)$ ($u$ for $u > 20$, $e^u$ for $u < -20$, $\ln(1 + e^u)$ otherwise).

---

## 4. Layer 3 Speculative Drafting: NAVER AI Lab DLoop (`arXiv:2610.07659`, ICLR 2027)

`crates/synop-nn/src/speculative_draft.rs` implements **DLoop: Looped Speculative Decoding** as a zero-extra-parameter higher-order wrapper `DLoopSpeculativeDrafter<D: SpeculativeDrafter>` that composes directly over `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`, or any custom `SpeculativeDrafter`.

### 4.1 Unverified Self-Hidden Carry-Over & Confidence Gating

Every `DraftProposal` carries `final_hidden: Option<DenseTensor>` ($\tilde{h} \in \mathbb{R}^{B \times D}$) — the drafter's own final unverified hidden state for the last token proposed in stage $s$. Inside `DLoopSpeculativeDrafter::propose_looped_draft`:

1. Execute stage $s$ of the inner drafter and cap its output to `remaining = max_total_draft_tokens - total_tokens`.
2. Score each batch item via `dloop_stage_confidence(&probs[..take_k], config.metric)` and synchronize the batch safely using the batch minimum $c_s = \min_b c_{s,b}$.
3. Append drafted tokens, probabilities, confidences, and optional logits; record a `DLoopStageRecord { stage_index, tokens_proposed, confidence_score, continued_loop }`.
4. If `stage_idx + 1 < max_draft_loops`, `total_tokens < max_total_draft_tokens`, `final_hidden` is present, and $c_s \ge \tau$ (`config.confidence_threshold`, default `-0.5`), set `cur_ctx.last_hidden = self_hidden` and `cur_ctx.anchor_tokens = last_drafted_tokens` while preserving verified `DraftContext.target_layer_contexts` — advancing into stage $s + 1$ with **zero target-model calls**.
5. Return `DLoopLoopedProposal`, reporting `stages_executed`, `saved_target_verifies = stages_executed.saturating_sub(1)`, and `stopped_by_confidence_gate`.

| `DLoopConfidenceMetric` Variant | Formula ($\varepsilon = 10^{-7}$, `f64` sum) | Default Threshold Interpretation | C99 Tag (`synop_c_nn.h`) |
| :--- | :--- | :--- | :---: |
| **`SumLogProb`** *(default)* | $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | $\tau = -0.5 \iff \prod_i q_i \ge e^{-0.5} \approx 0.6065$ | `SYNOP_NN_DLOOP_SUM_LOG_PROB` (`0`) |
| **`MeanLogProb`** | $c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | Length-invariant per-token log-probability floor | `SYNOP_NN_DLOOP_MEAN_LOG_PROB` (`1`) |
| **`ProductProb`** | $c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$ | Joint stage acceptance probability floor | `SYNOP_NN_DLOOP_PRODUCT_PROB` (`2`) |

### 4.2 Zero-Extra-Parameter Loop-Aware Training (`compute_dloop_loop_aware_loss`)

Standard drafters trained exclusively on verified target hidden states suffer distribution shift when conditioned on self-generated hidden states $\tilde{h}$ at stages $s \ge 1$. `DLoopSpeculativeDrafter::run_loop_aware_training_rollout` runs `num_stages` unverified chained stages (bypassing the inference confidence gate) and delegates to `compute_dloop_loop_aware_loss(ctx, stage_logits, stage_targets, stage_weights)`:

$$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \, \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$

returning `DLoopLoopAwareLossReport` (`per_stage_ce_loss`, `weighted_total_loss`, `per_stage_mean_confidence`, `stages_trained`) with zero additional trainable parameters.

---

## 5. Layer 5 Looped KV Allocation & Hardware-Aware TPS Acceleration (`synop-serve`)

### 5.1 Dual Recurrent KV Modes (`RecurrentKvCacheMode`) & Per-Layer Rewind

`crates/synop-serve/src/exec/composable_kv/{spec,cache}.rs` separates recurrent KV allocation policy from attention layouts (`Flash`, `Paged`, `AttentionSink`, `PagedAttentionSink`, `CascadePrefixPaged`) and compression codecs (`F32`, `INT8`, `FP8`, `TurboQuant 2/3/4-bit`):

- **`RecurrentKvCacheMode::PerLoop`** (`effective_loop_slots(K) = max(K, 1)`): Allocates one independent KV layer slot per recurrent loop iteration ($O(K)$ attention KV VRAM).
- **`RecurrentKvCacheMode::LastLoop`** (`effective_loop_slots(K) = 1`): Shares a single KV layer slot per recurrent attention layer across all $K$ passes ($O(1)$ attention KV VRAM independent of `max_loops`). On intermediate iterations, the caller invokes `ComposableKvCache::rewind_layer_sequence(&ctx, seq_id, layer_idx, new_len)` to rewind and overwrite only `layer_idx`'s active token entries while keeping non-recurrent layers and `seen_len` untouched.

### 5.2 Looped Speculative Strategies (`SpecDraftStrategy`)

`crates/synop-serve/src/exec/spec_and_lora.rs` extends `SpecDraftStrategy` (10 built-in strategies) with two looped variants:

- **`SpecDraftStrategy::SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }`**: Single-checkpoint self-speculative decoding (`loop_draft`) drafting cheaply at `draft_loops` and verifying in parallel at `target_loops` (`1 <= draft_loops < target_loops`).
- **`SpecDraftStrategy::DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }`**: Confidence-gated multi-stage DLoop drafting using signed millinats (`-500` millinats $= -0.5$ nats `SumLogProb`).

#### `loop_draft` × NAVER `DLoop` Confidence-Gated Speculative Verification Protocol

```mermaid
sequenceDiagram
    autonumber
    participant SCH as Serve Scheduler
    participant DRF as DLoop Drafter (k=1)
    participant KV as KV & GDP State
    participant TGT as Target Verify (k=4)

    SCH->>KV: Snapshot pre-draft KV len & GDP
    SCH->>DRF: Stage 1 draft (verified h, k=1)
    DRF-->>SCH: Tokens t_1..t_a + probs + h_tilde
    Note over SCH,DRF: Stage Gate: sum ln(q_i) >= tau (-0.5 nats) -> continue
    SCH->>DRF: Stage 2..M (carry h_tilde, k=1)
    DRF-->>SCH: Chained tokens + h_tilde_M
    Note over SCH,DRF: Stop when sum ln(q_i) < tau or M reached (M-1 verifies saved)
    SCH->>KV: Rewind draft KV & restore GDP
    SCH->>TGT: Single batched verify (t_1..t_N, k=4)
    TGT-->>SCH: Verified logits & accept prefix L
    SCH->>KV: Commit L accepted + bonus token
    Note over SCH,TGT: Exact bit-for-bit lossless output vs full k=4 decode
```

### 5.3 Hardware-Aware Looped Acceleration Engine (`synop-serve::exec::cross_loop`)

`crates/synop-serve/src/exec/cross_loop.rs` (`#![forbid(unsafe_code)]`) combines L2 residency planning, dynamic halting compaction, loop-step refill, diagonal wavefront folding, cycle-aligned KV batching, and closed-form roofline estimation across seven cooperating acceleration axes:

```mermaid
flowchart TD
    subgraph MEM["Axis 1-2: L2 Cache Residency & Pinning"]
        L2CAP["1. L0 CUDA L2 Pinning<br/>L2AccessPolicyWindow<br/>StreamL2PinGuard"]:::copper
        L2PLN["2. LoopedL2ResidencyPlanner<br/>WholeBlock · MicroLoop<br/>or HBM-Bound Fallback"]:::teal
    end

    subgraph BATCH["Axis 3-5: Wavefront Folding, CDB & Compaction"]
        CDB["3. ContinuousDepthBatcher<br/>Loop-Step Refill at k=0<br/>Zero Pipeline Bubbles"]:::teal
        FOLD["4. LoopFoldPlanner<br/>Causal Diagonal t+k=d<br/>T*K -> T+K-1 Passes"]:::teal
        HALT["5. DynamicHaltingCompactor<br/>ACT Halt + Engram Skip<br/>CrossLoopWave GEMM"]:::teal
    end

    subgraph SPEC["Axis 6-7: Cycle-Aligned KV & Looped Speculation"]
        LCYC["6. LoopCacheCycleBatcher<br/>loop_idx % cycle_period<br/>LastLoop=1 · PerLoop=K"]:::teal
        DLOOP["7. loop_draft x NAVER DLoop<br/>k=1 Self-Hidden Chain<br/>Confidence-Gated Verify"]:::copper
    end

    ROOF["LoopedTpsRooflineEstimator<br/>HBM Traffic Speedup · Decode TPS<br/>Time-to-Solution Speedup"]:::safe

    L2CAP --> L2PLN
    L2PLN -->|"Pinned / HBM Plan"| CDB
    L2PLN -->|"MicroLoop / Folding"| FOLD
    CDB --> HALT
    FOLD --> HALT
    HALT -->|"Cycle-Aligned Batch"| LCYC
    HALT -->|"Draft Width (4/6/8)"| DLOOP
    LCYC --> ROOF
    DLOOP --> ROOF
```

#### GPU L2 Residency Profiles & `LoopedL2ResidencyPlanner`

| `GpuL2HardwareProfile` Preset | Total L2 | Max Persisting L2 | Safe Budget ($\min(\text{persisting}, 0.9 \cdot \text{L2})$) | HBM Bandwidth | L2 Bandwidth |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`h100_sxm()`** (NVIDIA H100 SXM) | `50 MiB` | `38 MiB` | `38 MiB` | `3,350 GB/s` | `12,000 GB/s` |
| **`rtx_4090()`** (NVIDIA RTX 4090) | `72 MiB` | `54 MiB` | `54 MiB` | `1,008 GB/s` | `4,800 GB/s` |
| **`rtx_5090()`** (NVIDIA RTX 5090) | `96 MiB` | `72 MiB` | `72 MiB` | `1,792 GB/s` | `6,500 GB/s` |
| **`rtx_a6000_ada()`** (RTX 6000 Ada) | `96 MiB` | `72 MiB` | `72 MiB` | `960 GB/s` | `5,000 GB/s` |
| **`blackwell_b200()`** (Blackwell B200) | `126 MiB` | `96 MiB` | `96 MiB` | `8,000 GB/s` | `24,000 GB/s` |

Custom or live-probed GPUs use `GpuL2HardwareProfile::from_hal_capabilities(&caps, hbm_gbps, l2_gbps)`. Given `(hw, LoopedWorkingSetSpec)`, `LoopedL2ResidencyPlanner::plan` selects:

1. `LoopedExecutionStrategy::L2PinnedWholeBlock`: full quantized core + active experts fit in `safe_persisting_l2_budget()`; loops $2 \dots K$ hit L2 SRAM.
2. `LoopedExecutionStrategy::L2PinnedMicroLoop`: 1–2 layer micro-loop chunks pin in L2 when `supports_micro_loop == true`.
3. `LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec`: working set overflows L2; recommends `draft_loops = 1` and `recommended_verify_tokens` (`4`, `6`, or `8` based on `l2_overflow_ratio`).

Calling `LoopedL2Plan::try_pin_buffer(&ctx, buffer)` converts a pinned plan directly into an active Layer 0 `Option<StreamL2PinGuard>`.

#### Scheduling, Compaction, Folding & Roofline Components

- **`DynamicHaltingCompactor` & `CrossLoopBatchScheduler`**: Merges active tokens sitting at heterogeneous loop indices into one unified shared-weight GEMM wave (`CrossLoopWave`), evaluating `HaltDecision::{Continue, HaltedByAct, HaltedByBudget, SkippedByEngram}`. High-confidence Engram N-gram lookups (`engram_confidence >= engram_skip_threshold`) immediately cap `target_loops = min_loops` before loop entry.
- **`ContinuousDepthBatcher` (CDB)**: Refills vacated execution slots at **loop-step granularity** (`step_cdb_wave` → `CdbStepReport`, `CdbStats`) directly from `waiting_queue` at `loop = 0`, eliminating iteration-level pipeline bubbles while surviving tokens advance to `loop + 1` in the same GEMM wave.
- **`LoopFoldPlanner`**: Schedules causal diagonal wavefronts `(token_idx = t, loop_idx = k)` satisfying $t + k = d$ (with optional `max_fold_width`), preserving both causal token order $(t - 1, k) < (t, k)$ and loop order $(t, k - 1) < (t, k)$ while cutting sequential HBM weight passes from $T \cdot K$ down to $T + K - 1$ even at batch size 1.
- **`LoopCacheCycleBatcher`**: Aligns pending `LoopCacheTokenRole::{Draft, Verify}` tokens via `nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period` (or `from_recurrent_kv_mode(mode, max_loops)` yielding `cycle_period = 1` for `LastLoop` and `K` for `PerLoop`) into co-executed `LoopCacheAlignedBatch` passes sharing one HBM weight read.
- **`LoopedTpsRooflineEstimator`**: Closed-form hardware roofline estimator (`estimate(&LoopedRooflineInput)` → `LoopedRooflineReport`) computing `naive_hbm_bytes_per_tok`, `optimized_hbm_bytes_per_tok`, `hbm_traffic_speedup`, `estimated_decode_tps`, and `time_to_solution_speedup` across L2 pinning, cross-loop batching, self-speculation, and latent CoT token reduction.

---

## 6. Layer 6 Elastic Depth Distillation (`synop-framework::distill::depth_distillation`)

Elastic Depth Distillation lives strictly inside Layer 6's **non-RL** `distill::` module (`crates/synop-framework/src/distill/depth_distillation.rs`), serving as the **24th live trainer** in `synop-framework` without mixing non-RL distillation into `rl::trainers`.

### 6.1 Schedules (`DepthDistillationMode`) & Configuration (`DepthDistillationConfig`)

`depth_ladder_schedule(max_loops, mode)` generates canonical `(student_depth, teacher_depth)` pairs for $K_{\max} \ge 2$:

- **`DepthDistillationMode::Ladder`** *(default)*: pairs `(k, k + 1)` for $k \in \{1, \dots, K_{\max} - 1\}$ so each shallower depth distills from its immediate deeper neighbor while depth $K_{\max}$ is regularized against an optional frozen reference anchor (`anchor_kl_weight`, default `0.05`).
- **`DepthDistillationMode::TopTeacher`**: pairs `(k, K_max)` for every shallower depth $k \in \{1, \dots, K_{\max} - 1\}$.

Default `DepthDistillationConfig`: `max_loops = 4`, `temperature = 1.0`, `mode = Ladder`, `divergence = OpdDivergenceKind::ForwardKl` (also supporting `ReverseKl`, `GeneralizedJsd { beta }`, and `SkewKl { alpha }`), `kl_weight = 1.0`, `ce_weight = 0.0`, `anchor_kl_weight = 0.05`.

### 6.2 Exact `f64` Objective, Gradients & `loop_draft` Acceptance Metric

For student logits $z_S$, frozen teacher logits $z_T$, optional frozen anchor logits $z_A$, optional ground-truth token $y$, and temperature $T > 0$, `depth_distillation_step` computes exact `f64` losses and analytical gradients $\partial \mathcal{L}_{\text{total}} / \partial z_S$:

$$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 \, D\!\left(p_T^{(T)},\, p_S^{(T)}\right) + w_{\text{ce}} \left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}} \, \mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$

Alongside the loss and `d_student_logits`, every `DepthDistillationStepOutput` reports the exact theoretical 1-token self-speculative acceptance probability for `loop_draft`:

$$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

`DepthDistillationTrainer::step_multi_depth` evaluates all $K_{\max} - 1$ pairs with stop-gradient on teacher depths plus anchor/CE regularization on depth $K_{\max}$, returning `DepthDistillationBatchReport` (`per_depth_grads`, `mean_self_spec_accept_prob`, `top1_match_rate`, `depth_distill/*` metrics) and updating running `per_depth_mean_kl()` and `per_depth_mean_accept_prob()` accumulators.

---

## 7. External `SynOP-Serve` Platform: NVIDIA Nemotron Dory 2.0 (`dory2`)

Consistent with SynOP's `INV-5` architecture boundary, model-specific serving engines live outside `SynOP/crates/` in standalone **`SynOP-Serve`** (`synop-llm-serve`), consuming the model-agnostic primitives above:

```mermaid
flowchart LR
    IN["14 Input Layers<br/>Embed + Hybrid Prefix<br/>H=3072 · I=12288"]:::slate
    COND["Dory2LoopConditioner<br/>Loop k=1..K (cond=256)<br/>Dory2LoopSeam + AdaLN"]:::copper

    subgraph CORE["24 Shared Recurrent Core Layers (x K Loops)"]
        GDP["Gated DeltaProduct<br/>Conv1d -> GDP (n_h=3)<br/>allow_neg_eigval=true"]:::teal
        GQA["FullAttention (NoPE GQA)<br/>Hq=24 · Hkv=8 · D=128<br/>ComposableKvCache"]:::teal
        MLP["Squared-ReLU MLP<br/>down(relu(up(x))^2)<br/>AdaLN-Modulated"]:::teal
    end

    UPD["Adaptive-Delta StateUpdate<br/>Dory2StateUpdate Seam<br/>Repeat K=4 (or ACT Halt)"]:::copper
    KV["RecurrentKvCacheMode<br/>PerLoop O(K) vs<br/>LastLoop O(1) Rewind"]:::safe
    OUT["14 Output Layers<br/>Final Norm + LM Head<br/>Vocab = 131,072"]:::slate

    IN --> COND
    COND -->|"AdaLN-RMSNorm"| GDP
    COND -->|"AdaLN-RMSNorm"| GQA
    COND -->|"AdaLN-RMSNorm"| MLP
    GDP --> UPD
    GQA --> UPD
    MLP --> UPD
    GQA <-->|"rewind_layer_seq"| KV
    UPD -->|"loop == K"| OUT
```

- **Architecture (`dory2` / `Dory2ForCausalLM`, 4B official layout)**: Three sequential sections sharing a flat layer index — **14 input layers**, **24 shared recurrent layers** (`n_recurrent_loops = 4`, conditioned via `Dory2LoopConditioner`, `Dory2AdaLn`, `Dory2LoopSeam`, and `Dory2StateUpdate` over `adaln_rmsnorm` + `adaptive_delta_state_update`), and **14 output layers** (`vocab = 131,072`, `H = 3072`, `I = 12,288`, `cond_dim = 256`).
- **Hybrid Layer Mix (`Dory2LayerKind`)**:
  - `LinearAttention`: Gated DeltaProduct (GDP) linear RNN (`causal_conv1d_silu` kernel 4 → `gated_deltaproduct_recurrence` with $n_h = 3$, `allow_neg_eigval = true`, `H_k = 8`, `H_v = 96`, `D_k = 64`, `D_v = 32` → `rmsnorm_gated`).
  - `FullAttention`: Grouped-Query Attention (NoPE default, optional RoPE, `H_q = 24`, `H_kv = 8`, `D = 128`) running across `ComposableKvCache` modes and codecs.
  - `Mlp`: Standalone Squared-ReLU MLP (`down_proj(relu(up_proj(x))^2)`).
- **Serving Acceleration**: Supports both `RecurrentKvCacheMode::PerLoop` and `RecurrentKvCacheMode::LastLoop` (rewinding intermediate recurrent KV via `ComposableKvCache::rewind_layer_sequence` and restoring pre-step GDP snapshots so only the final loop commits), single-checkpoint `loop_draft` × NAVER `DLoop` bit-for-bit lossless self-speculative decoding, and CDB / LoopFold / L2 Pinning scheduling.

---

## 8. End-to-End Execution Flow & 7-Language Polyglot Parity

```mermaid
sequenceDiagram
    autonumber
    participant HAL as L0 synop-hal
    participant CMP as L1 synop-compute
    participant NN as L3 DLoop Drafter
    participant SRV as L5 synop-serve
    participant DST as L6 DepthDistill

    HAL->>CMP: StreamL2PinGuard pins recurrent core weights
    SRV->>CMP: CDB / LoopFold wave -> GDP + AdaLN + Adaptive-Delta
    CMP-->>NN: Hidden states & DraftProposal.final_hidden
    NN->>NN: dloop_stage_confidence >= tau -> chain stage s+1
    NN-->>SRV: DLoopLoopedProposal -> verify & LastLoop rewind
    SRV-->>DST: Multi-depth logits (depths 1..K_max)
    DST-->>HAL: d_student_logits & self_spec_accept_prob
```

| Language | L1 Hybrid-Loop Compute (`GDP` / `AdaLN` / `Adaptive-Delta`) | L3/L5 `DLoop` & Recurrent KV Policy | L6 Elastic Depth Distillation |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop_nn::{DLoopSpeculativeDrafter, dloop_stage_confidence, compute_dloop_loop_aware_loss}`, `synop_serve::{RecurrentKvCacheMode, LoopedL2ResidencyPlanner, ContinuousDepthBatcher, LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator}` | `synop_framework::distill::{DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, depth_distillation_step, depth_ladder_schedule}` |
| **Python** *(zero-NumPy)* | `synop.compute.{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop.nn.dloop_stage_confidence`, `synop.serve.recurrent_kv_effective_slots` | `synop.distill.depth_distillation_step` |
| **TypeScript** *(Node-API v9)* | `compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `nn.dloopStageConfidence`, `serve.recurrentKvEffectiveSlots` | `framework.depthDistillationStep` |
| **C99** (`synop_c_*.h`) | `synop_compute_gated_deltaproduct_recurrence`, `synop_compute_adaln_rmsnorm`, `synop_compute_adaptive_delta_state_update` | `synop_nn_dloop_stage_confidence`, `synop_serve_recurrent_kv_effective_slots` | `synop_distill_depth_step` (`SynopDepthDistillationResult`) |
| **C++20** (`synop/*.hpp`) | `synop::compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop::nn::dloop_stage_confidence`, `synop::serve::recurrent_kv_effective_slots` | `synop::rl::depth_distillation_step` |
| **C# / .NET 8** | `Compute.{GatedDeltaProductRecurrence, AdaLnRmsNorm, AdaptiveDeltaStateUpdate}` | `Nn.DLoopStageConfidence`, `Serve.RecurrentKvEffectiveSlots` | `Rl.DistillDepthStep` |
| **Java 23** *(Panama FFM)* | `Compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `Nn.dloopStageConfidence`, `Serve.recurrentKvEffectiveSlots` | `Rl.distillDepthStep` |
| **Go 1.22+** *(cgo, 101 C99 symbols)* | `synop.{GatedDeltaProductRecurrence, AdalnRmsnorm, AdaptiveDeltaStateUpdate}` | `synop.DLoopStageConfidence`, `synop.RecurrentKvEffectiveSlots` | `synop.DepthDistillationStep` |

:::details C99 ABI Fixed-Layout POD, Functions & Enum Tag Constants
| Symbol / Constant | Exact Size / Value | Header | Semantics |
| :--- | :---: | :--- | :--- |
| `SynopDepthDistillationResult` | `56 B` (`align 8`) | `synop_c_rl.h` | `kl_loss`, `ce_loss`, `anchor_kl_loss`, `total_loss`, `self_spec_accept_prob`, `student_depth`, `teacher_depth`, `teacher_student_top1_match`, `_pad[7]` |
| `SYNOP_NN_DLOOP_*` | `0..2` (`SUM_LOG_PROB`, `MEAN_LOG_PROB`, `PRODUCT_PROB`) | `synop_c_nn.h` | `uint32_t` metric tag for `synop_nn_dloop_stage_confidence` |
| `SYNOP_SERVE_RECURRENT_KV_*` | `0..1` (`PER_LOOP`, `LAST_LOOP`) | `synop_c_serve.h` | `uint32_t` mode tag for `synop_serve_recurrent_kv_effective_slots` |
| `SYNOP_DISTILL_MODE_*` | `0..1` (`LADDER`, `TOP_TEACHER`) | `synop_c_rl.h` | `uint32_t` depth pairing mode for `synop_distill_depth_step` |
| `SYNOP_DISTILL_DIV_*` | `0..3` (`FORWARD_KL`, `REVERSE_KL`, `JENSEN_SHANNON`, `SKEW_KL`) | `synop_c_rl.h` | `uint32_t` divergence tag for `synop_distill_depth_step` |
| `synop_compute_gated_deltaproduct_recurrence` | C99 function | `synop_c_compute.h` | Householder GDP recurrence (`allow_neg_eigval` flag + in-place `state_inout`) |
| `synop_compute_adaln_rmsnorm` | C99 function | `synop_c_compute.h` | AdaLN-modulated RMSNorm with broadcastable `scale` / `shift` |
| `synop_compute_adaptive_delta_state_update` | C99 function | `synop_c_compute.h` | Gated adaptive-delta loop-seam state interpolation |
| `synop_nn_dloop_stage_confidence` | C99 function | `synop_c_nn.h` | Exact `f64`-accumulated DLoop stage confidence score |
| `synop_serve_recurrent_kv_effective_slots` | C99 function | `synop_c_serve.h` | Resolves `PerLoop` (`max_loops`) vs `LastLoop` (`1`) KV slots |
| `synop_distill_depth_step` | C99 function | `synop_c_rl.h` | Single `(student_depth, teacher_depth)` distillation loss, `d_student_logits`, and `self_spec_accept_prob` |
:::

---

**Related Guides**: [03 — Core Stack: HAL, Compute, NN & Domains](../guides/03-core-stack-compute-nn-domains.md) · [04 — Models & High-Throughput Serving](../guides/04-models-and-serving.md) · [05 — Universal RL & Post-Training](../guides/05-universal-rl-and-post-training.md) · [08 — Polyglot Interop & Engines](../guides/08-polyglot-interop-and-engines.md) · [Calibrated System-1 Decisions & RLCD](../concepts/calibrated-decisions-and-rlcd.md)
