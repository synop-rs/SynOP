# Rust 통합 가이드

SynOP 코어는 외부 C 라이브러리 SDK 없이 순수 Rust 워크스페이스로 빌드됩니다. **22개 비순환(acyclic) 워크스페이스 크레이트** 중 코어·FFI·코드젠 **20개 크레이트**가 외부 크레이트 의존성 `0`개(`ZERO_EXT`)로 컴파일됩니다.

---

## 1. 무종속성 원칙 검증 항목

| 검증 항목 | 계약 및 확인 근거 |
| :--- | :--- |
| **코어·FFI 크레이트 외부 의존성** | **0개 (`ZERO_EXT`)** — `synop-dtype` ~ `synop-translate`, `synop-ffi`, `synop-xtask`의 모든 `Cargo.toml`은 내부 `path` 의존성만 사용 (루트 `synop` 크레이트도 기본 피처 기준 외부 크레이트 0개; `pyo3`는 `--features python` 선택 의존성) |
| **메모리·수치 안전성** | 순수 Rust 코어 크레이트에 `#![forbid(unsafe_code)]`, 프로덕션 `.unwrap()` 금지, `DeviceAddr(NonZeroU64)`, `TypedTensor<Finite \| MaskSafe \| Unverified>` 영바이트 상태 타입 |
| **하드웨어 SDK 무의존성** | `synop-hal`이 런타임 `dlopen` OS PAL로 CUDA/ROCm/Metal/Vulkan 드라이버를 직접 로드 (빌드 시 벤더 SDK 불필요) |

---

## 2. 워크스페이스 크레이트 구성

필요한 계층만 골라 `Cargo.toml` 의존성에 추가할 수 있습니다.

| 계층 | 크레이트 | 용도 |
| :--- | :--- | :--- |
| 기초 (`no_std`) | `synop-dtype`, `synop-opschema`, `synop-xtask` | 33개 자료형, 26개 양자화 코덱, `PhiloxRng`, 63개 연산 SSOT, 6개 언어 코드젠 |
| 하드웨어 | `synop-hal` | 13행 OS PAL, 동적 드라이버 로드, CUDA L2 퍼시스턴스 피닝, CPU/CUDA/ROCm/Metal/Vulkan/TPU/NPU |
| 연산 · 그래프 · 분산 | `synop-compute`, `synop-graph`, `synop-dist` | FlashAttention 1–4, FP8/GGUF/INT4/GDP/AdaLN, `TieredJitEngine`, `DeviceMesh`, DType 가드 |
| 텐서 · 입출력 | `synop-tensor`, `synop-io` | 선형대수·희소·공간 연산, 무피클 Safetensors/GGUF v3 mmap |
| 학습 · 도메인 계층 | `synop-math`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d` | 자동미분 테이프·수학 엔진, 12종 옵티마이저, `DLoopSpeculativeDrafter`, SNN/GNN/비전/오디오/3D |
| 모델 · 서빙 · RL · 진단 · 변환 | `synop-model`, `synop-serve`, `synop-framework`, `synop-inspect`, `synop-translate` | 31+ 모델, Paged KV/`LastLoop`/보정 의사결정/멀티모달·RTC 런타임, 31개 라이브 트레이너(15 RL + 11 Distill + 4 Alignment + 1 SFT), 심층 진단, 중앙 허브 |
| 네이티브 브리지 | `synop`, `synop-ffi`, `synop-node` | 루트 파사드(+선택 PyO3), 1,857개 C99 FFI 심볼/193 POD, Node-API v9 |

---

## 3. 최신 핵심 API 요약표

| 영역 | 주요 크레이트 · API | 역할 |
| :--- | :--- | :--- |
| **텐서 · 수치 안전성** | `synop_compute::{DenseTensor, TypedTensor, Finite, MaskSafe, apply_additive_mask, softmax_mask_safe}`, `synop_math::VerifiedGrads::clip_and_verify` | 컴파일 타임 `-Inf` 마스크 격리, `Finite` 정화, 단일 패스 기울기 클리핑·검증 |
| **양자화 · FP8 · 하이브리드 루프** | `synop_compute::{quantize_weight_to_fp8_e4m3, fp8_scaled_linear, fused_residual_rmsnorm, fused_silu_mul, gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | FP8/GGUF/Group-INT4 추론 + Householder GDP, AdaLN-RMSNorm, Adaptive-Delta |
| **NAVER DLoop · `PerLoop`/`LastLoop` KV** | `synop_nn::{dloop_stage_confidence, DLoopConfidenceMetric, DLoopSpeculativeDrafter, compute_dloop_loop_aware_loss}`, `synop_serve::RecurrentKvCacheMode::{PerLoop, LastLoop}` | 신뢰도 게이트 루프 추측 디코딩, `LastLoop` 1-슬롯 KV 정책 |
| **보정 의사결정 · 에스컬레이션** | `synop_serve::{DecisionPrimitive, TemperatureScaler, evaluate_from_candidate_log_scores, compute_calibration_metrics, EscalationPolicy}` | Newton 온도 보정, ECE/MCE/Brier/NLL, System-1/2 에스컬레이션 판정 |
| **RLCD · 탄력적 깊이 증류** | `synop_framework::{calibrated_decision_loss, CalibratedDecisionObjective, ProperScoringRule, DecisionTarget, rlcd_reward_from_outcome, depth_distillation_step, DepthDistillationConfig, DepthDistillationMode, DepthDistillationTrainer}` | 엄격 적정 점수 규칙 손실·보상, Ladder/TopTeacher 탄력적 깊이 증류 |
| **6대 멀티모달 · 루프 디퓨전 · `Intern-S2-Mobius` · ASR · 비디오 · 피지컬 AI** | `synop_compute::{radial_spatiotemporal_attn, svg2_semantic_block_sparse_attn, sage_smooth_quant_attn, tdt_transducer_forward_loss, tdt_greedy_decode, fast_dct_action_encode, fast_dct_action_decode}`, `synop_nn::{LoopedDiTBlock, DualLoopStateCarry, LatentCycleShiftSchedule, SharedMemoryFfnPool, MobiusBackwardResidual, MobiusDecoupledBlock, TaylorSeerForecaster, RtcChunkStitcher}`, `synop_vision::{VisualResolutionRouter, HierarchicalVideoCompressor, Vjepa3dPredictorBlock}`, `synop_audio::{TdtTransducerHead, ErgodicSlidingWindowEncoder, DelayedStreamsCodecAdapter}`, `synop_serve::{RollingVideoKvCache, FramePackContextCompressor, DiffusionStepCacheRuntime, DecoupledVisionPrefillPipeline, UnifiedAsrStreamController, AsyncDualSystemCoordinator}`, `synop_framework::{MeanFlowTrainer, ShortcutScfmTrainer, OfflineStreamingConsistencyTrainer, CausVidWorldDistillTrainer, CascadeRlOrchestrator, GrpoGuardConfig, negative_wer_reward, ReinFlowTrainer, FlowQlearningTrainer}` | 6대 영역 모델-불가지론적 L1/L3/L5/L6 코어 프리미티브(31개 라이브 트레이너) |
| **중앙 허브 트랜스파일러** | `synop_translate::{RewriteRegistry, FrameworkDialect, ingest_hf_config_json, DialectVerifier, CodeEmitter, certify_model_hub}` | 7개 방언 Hub-and-Spoke 변환, 58개 정제 규칙, 수치 동등성 인증 |

---

## 4. 복사·실행 가능한 End-to-End 예제

저장소의 실행 예제:
- 종합 예제(양자화·루프·DLoop·보정 의사결정·RLCD·깊이 증류): [`examples/looped_quant_decision_dloop.rs`](https://github.com/synop-rs/SynOP/blob/main/examples/looped_quant_decision_dloop.rs)
- 입문 학습 예제(MNIST 2층 MLP): [`examples/mnist_train.rs`](https://github.com/synop-rs/SynOP/blob/main/examples/mnist_train.rs)

```bash
# 종합 End-to-End 예제 실행
CUDA_VISIBLE_DEVICES= cargo run -p synop --example looped_quant_decision_dloop

# 입문 MLP 학습 예제 실행
CUDA_VISIBLE_DEVICES= cargo run -p synop --example mnist_train
```

```rust
use synop_compute::{
    apply_additive_mask, fp8_scaled_linear, quantize_weight_to_fp8_e4m3, softmax_mask_safe,
    ComputeContext, DenseTensor, Finite, MaskSafe, TypedTensor,
};
use synop_framework::{
    calibrated_decision_loss, depth_distillation_step, rlcd_reward_from_outcome,
    CalibratedDecisionObjective, DecisionTarget, DepthDistillationConfig, DepthDistillationMode,
    ProperScoringRule,
};
use synop_nn::{dloop_stage_confidence, DLoopConfidenceMetric};
use synop_serve::{
    evaluate_from_candidate_log_scores, DecisionPrimitive, EscalationPolicy, RecurrentKvCacheMode,
    TemperatureScaler,
};
use synop_translate::{FrameworkDialect, RewriteRegistry};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = ComputeContext::cpu(4)?;

    // 1. 컴파일 타임 수치 안전성: Finite + MaskSafe -> MaskSafe -> SoftmaxMaskSafe -> Finite
    let scores = TypedTensor::<Finite>::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, 2)?;
    let masked = apply_additive_mask(&ctx, &scores, &mask)?;
    let probs = softmax_mask_safe(&ctx, &masked)?;
    assert_eq!(probs.as_dense().dims(), &[2, 2]);

    // 2. FP8 E4M3 양자화 및 ScaledLinear
    let w = DenseTensor::from_f32_slice(&ctx, &[2, 32], &[0.1; 64])?;
    let x = DenseTensor::from_f32_slice(&ctx, &[1, 32], &[0.25; 32])?;
    let (w_fp8, w_scale) = quantize_weight_to_fp8_e4m3(&ctx, &w, true)?;
    let y_fp8 = fp8_scaled_linear(&ctx, &x, &w_fp8, &w_scale, false, None)?;

    // 3. NAVER DLoop 신뢰도 & LastLoop KV 슬롯
    let dloop_conf = dloop_stage_confidence(&[0.92, 0.88, 0.95], DLoopConfidenceMetric::SumLogProb)?;
    let kv_slots = RecurrentKvCacheMode::LastLoop.effective_loop_slots(4);

    // 4. 보정 의사결정 & System-1/2 에스컬레이션
    let scaler = TemperatureScaler::fit_from_logits(
        &[vec![2.5, -0.5], vec![-0.2, 2.0]],
        &[0, 1],
        64,
    )?;
    let primitive = DecisionPrimitive::Binary {
        positive_label: "accept".into(),
        negative_label: "reject".into(),
        positive_tokens: vec![1],
        negative_tokens: vec![2],
    };
    let decision = evaluate_from_candidate_log_scores(&primitive, &[2.2, -0.3], scaler.temperature)?;
    let verdict = EscalationPolicy::default().evaluate(&decision);

    // 5. RLCD 손실·보상 & 탄력적 깊이 증류
    let obj = CalibratedDecisionObjective::new(ProperScoringRule::BrierScore)
        .with_temperature(scaler.temperature)
        .with_kl_coef(0.05);
    let rlcd = calibrated_decision_loss(&[2.2, -0.3], Some(&[1.9, -0.1]), DecisionTarget::Hard(0), &obj)?;
    let reward = rlcd_reward_from_outcome(&rlcd.probs, 0, ProperScoringRule::BrierScore);
    let dd_cfg = DepthDistillationConfig::default()
        .with_max_loops(4)
        .with_mode(DepthDistillationMode::Ladder);
    let dd = depth_distillation_step(&[0.6, 1.4, -0.2], &[0.5, 1.9, -0.4], None, Some(1), 1, 2, &dd_cfg)?;

    // 6. 중앙 허브 심볼 변환
    let rule = RewriteRegistry::translate_symbol(
        FrameworkDialect::PyTorch,
        "F.silu",
        FrameworkDialect::JaxFlaxLinen,
    );

    println!(
        "fp8={:?} dloop={dloop_conf:.4} kv_slots={kv_slots} fast_accept={} rlcd={:.4} reward={reward:.4} dd_accept={:.3} hub={}",
        y_fp8.to_f32_vec(&ctx)?,
        verdict.is_fast_accept(),
        rlcd.total_loss,
        dd.self_spec_accept_prob,
        rule.as_ref().map(|r| r.target_expr.as_str()).unwrap_or("n/a"),
    );
    Ok(())
}
```

---

## 5. 단위 테스트 실행

```bash
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal --lib
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib
CUDA_VISIBLE_DEVICES= cargo test -p synop-math --lib
CUDA_VISIBLE_DEVICES= cargo test -p synop-serve --lib
CUDA_VISIBLE_DEVICES= cargo test -p synop-framework --lib
```

---

## 6. Rust에서 권장하는 안전 패턴

1. 어텐션 마스크처럼 `-Inf`가 포함된 텐서는 `TypedTensor<MaskSafe>`로 구분하고, `softmax_mask_safe`를 통과시켜 `TypedTensor<Finite>`로 정화합니다.
2. 기울기 검증과 클리핑은 `VerifiedGrads::clip_and_verify`로 한 번에 수행한 뒤 `optimizer.step_verified`에 넘겨 중복 스캔을 없앱니다.
3. GPU 기종이나 CUDA/NCCL 버전이 다른 클러스터에서는 `synop_dist::DTypeCompatibilityResolver::negotiate_cluster_dtype`로 안전한 공통 정밀도를 먼저 확정합니다.

---

## 관련 문서

- [08 — 다중 언어 네이티브 연동 및 게임·모바일 엔진](../../guides/08-polyglot-interop-and-engines.html)
- [보정 의사결정과 RLCD 핵심 개념](../../concepts/calibrated-decisions-and-rlcd.html)
- [루프 모델과 DLoop 가속 핵심 개념](../../concepts/looped-models-and-dloop-acceleration.html)
- [멀티모달 · 루프 디퓨전 · Intern-S2-Mobius 및 피지컬 AI 핵심 개념](../../concepts/multimodal-looped-diffusion-and-physical-ai.html)
- [오류 코드와 문제 해결 사전](../../operations/error-codes-and-troubleshooting.html)
