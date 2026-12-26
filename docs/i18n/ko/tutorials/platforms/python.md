# Python 통합 가이드

SynOP Python 패키지는 `python/synop/` 아래에 모듈별로 구성되어 있으며, 네이티브 Rust 코어를 `PyO3 0.23`로 직접 호출합니다. **NumPy·PyTorch·SciPy 없이 순수 Python 표준 라이브러리 + SynOP 네이티브 확장만으로 100% 동작합니다.**

---

## 1. 무종속성 원칙 검증 항목

| 검증 항목 | 계약 및 확인 근거 |
| :--- | :--- |
| **런타임 패키지 의존성** | **0개** (`pyproject.toml`에 `dependencies` 항목 없음 — **0 NumPy / 0 PyTorch / 0 SciPy**) |
| **네이티브 확장** | `PyO3 0.23` + `maturin`으로 순수 Rust 코어를 직접 바인딩 (`Python.h` 수동 C 글루 없음, 무거운 커널은 GIL 해제) |
| **33개 자료형 완전 지원** | `Tensor.tolist()`가 9종 FP8·BF16·F16·F128 등 33개 SynOP `ScalarDType` 전체를 Python 기본 `list`로 직접 반환 |
| **선택적 외부 연동** | 기존 PyTorch/HF 모델과의 라이브 수치 비교(`verify_pytorch_equivalence`, `verify_huggingface_live`)를 수행할 때만 선택적으로 사용 |

---

## 2. 설치 (`uv` 권장)

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv --features python
```

*(이미 `uv`로 관리 중인 `.venv`에 `pip install`을 섞지 마십시오.)*

---

## 3. 권장 import 관례

PyTorch 사용자에게 익숙하고 읽기 쉬운 형태를 그대로 사용합니다.

```python
import synop
from synop import autograd, compute, dist, distill, dtype, framework, inspect, io, nn, rl, serve, translate
```

`import synop.nn as snn`이나 `from synop import translate as st` 같은 불필요한 축약 별칭 대신 모듈 이름을 그대로 쓰는 것을 권장합니다.

---

## 4. 최신 핵심 API 요약표

| 영역 | 모듈 · API | 용도 |
| :--- | :--- | :--- |
| **텐서 · 수치 안전성** | `synop.Tensor.from_list`, `compute.assert_finite`, `autograd.clip_and_verify_grads`, `inspect.NormChecker` | 무의존성 텐서 생성, 유한성 검증, 단일 패스 기울기 클리핑·검증 |
| **양자화 · FP8 · 하이브리드 루프** | `compute.quantize_fp8_e4m3`, `compute.fp8_scaled_linear`, `compute.fused_residual_rmsnorm`, `compute.fused_silu_mul`, `compute.pack_gguf_q4_k`, `compute.quantized_linear_gguf`, `compute.pack_group_int4_weights`, `compute.quantized_linear_group_int4`, `compute.gated_deltaproduct_recurrence`, `compute.adaln_rmsnorm`, `compute.adaptive_delta_state_update` | FP8/GGUF/INT4 추론 + Householder GDP·AdaLN-RMSNorm·Adaptive-Delta |
| **NAVER DLoop · `PerLoop`/`LastLoop` KV** | `nn.dloop_stage_confidence` (`metric="sum_log_prob" \| "mean_log_prob" \| "product_prob"`), `serve.recurrent_kv_effective_slots` (`"per_loop"` / `"last_loop"`), `serve.PagedKvPool` | 신뢰도 게이트 추측 디코딩, 1-슬롯 `LastLoop` KV 정책 |
| **보정 의사결정 · 에스컬레이션** | `serve.fit_temperature_newton`, `serve.score_decision_candidates`, `serve.compute_calibration_metrics`, `serve.evaluate_escalation_gate` | Newton-Raphson 온도 보정, ECE/MCE/Brier/NLL, System-1/2 게이트 |
| **RLCD · 탄력적 깊이 증류 · RL** | `rl.calibrated_decision_loss`, `rl.rlcd_reward`, `rl.ppo_clip_loss_masked`, `distill.depth_ladder_schedule`, `distill.depth_distillation_step` | 적정 점수 규칙 RLCD 손실·보상, Ladder/TopTeacher 탄력적 깊이 증류 |
| **6대 멀티모달 · 루프 디퓨전 · 스트리밍 ASR · 피지컬 AI (15심볼)** | `compute.{radial_spatiotemporal_attn, svg2_semantic_block_sparse_attn, sage_smooth_quant_attn, tdt_transducer_forward_loss, tdt_greedy_decode, fast_dct_action_encode, fast_dct_action_decode}`, `nn.{rtc_blend_prefix_inpaint, latent_cycle_shift_frames}`, `distill.{mean_flow_step, shortcut_scfm_step}`, `rl.{grpo_guard_regulated_ratio, negative_wer_reward, reinflow_step_loss, fql_step}` | 비디오 희소·Sage 어텐션, TDT ASR·`-WER`, FAST DCT·RTC 인페인팅, MeanFlow/SCFM/GRPO-Guard/ReinFlow/FQL (0 NumPy) |
| **저장 · 진단 · 중앙 허브** | `io.save_safetensors`, `io.load_safetensors`, `io.GgufFile`, `inspect.JacobianLens`, `framework.DiagnosticsCallback`, `translate.transpile_code`, `translate.rewrite_source`, `translate.translate_symbol_through_hub` | 무피클 입출력, 심층 진단, PyTorch/JAX/HF 양방향 변환 |

---

## 5. 복사·실행 가능한 End-to-End 예제 (무 NumPy / 무 PyTorch)

저장소의 실행 예제:
- 6대 멀티모달·루프 디퓨전·스트리밍 ASR·피지컬 AI 퀵스타트(15심볼, 0 NumPy): [`examples/python/multimodal_6domains_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/multimodal_6domains_quickstart.py)
- 종합 예제(FP8·GDP/AdaLN·DLoop·`LastLoop`·보정 의사결정·RLCD·깊이 증류): [`examples/python/05_quant_decision_looped_dloop.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/05_quant_decision_looped_dloop.py)
- 입문 학습 예제(MNIST 2층 MLP): [`examples/python/01_mnist_basics.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/01_mnist_basics.py)

```bash
# 6대 멀티모달·피지컬 AI 퀵스타트 실행 (0 NumPy)
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/multimodal_6domains_quickstart.py

# 종합 End-to-End 예제 실행
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/05_quant_decision_looped_dloop.py

# 입문 MLP 학습 예제 실행
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/01_mnist_basics.py
```

```python
import synop
from synop import compute, distill, nn, rl, serve, translate

# 1. 텐서 생성 및 유한성 검증 (0 NumPy / 0 PyTorch)
x = synop.Tensor.from_list([0.25] * 32, [1, 32])
w = synop.Tensor.from_list([((i % 11) - 5) * 0.05 for i in range(64)], [2, 32])
compute.assert_finite(x, "input_x")
compute.assert_finite(w, "weight_w")

# 2. Layer 1 FP8 E4M3 양자화 및 ScaledLinear
w_fp8, w_scale = compute.quantize_fp8_e4m3(w, per_channel=True)
y_fp8 = compute.fp8_scaled_linear(x, w_fp8, w_scale, is_e5m2=False)

# 3. NAVER DLoop 신뢰도 & LastLoop KV 슬롯
dloop_conf = nn.dloop_stage_confidence([0.92, 0.88, 0.95], metric="sum_log_prob")
kv_slots = serve.recurrent_kv_effective_slots("last_loop", 4)

# 4. Layer 5 온도 보정, 의사결정 스코어링 & 에스컬레이션 게이트
temp = serve.fit_temperature_newton([[2.5, -0.5], [-0.2, 2.0]], [0, 1], max_iters=64)
decision = serve.score_decision_candidates([2.2, -0.3], temperature=temp)
gate = serve.evaluate_escalation_gate(
    decision["probabilities"],
    min_confidence=0.70,
    min_margin=0.15,
    max_normalized_entropy=0.65,
)

# 5. Layer 6 RLCD 손실·보상 & 탄력적 깊이 증류
rlcd = rl.calibrated_decision_loss(
    [2.2, -0.3],
    target_class=0,
    rule="hybrid",
    kl_coef=0.05,
    temperature=temp,
    ref_logits=[1.9, -0.1],
)
reward = rl.rlcd_reward(rlcd["probs"], target_class=0, rule="brier")
dd = distill.depth_distillation_step(
    student_logits=[0.6, 1.4, -0.2],
    teacher_logits=[0.5, 1.9, -0.4],
    student_depth=1,
    teacher_depth=2,
    max_loops=4,
    mode="ladder",
    divergence="forward_kl",
    ce_weight=0.25,
    anchor_kl_weight=0.0,
    target_token=1,
)

# 6. 중앙 허브 심볼 변환
rule = translate.translate_symbol_through_hub("pytorch", "F.silu", "jax_flax_linen")

print(
    f"fp8={y_fp8.tolist()} dloop={dloop_conf:.4f} kv_slots={kv_slots} "
    f"fast_accept={gate['fast_accepted']} conf={decision['confidence']:.3f} "
    f"rlcd={rlcd['total_loss']:.4f} reward={reward:.4f} "
    f"dd_accept={dd['self_spec_accept_prob']:.3f} hub={rule}"
)
```

---

## 6. Jupyter 노트북 연동

[`examples/python/01_mnist_basics.ipynb`](https://github.com/synop-rs/SynOP/blob/main/examples/python/01_mnist_basics.ipynb)를 열어 셀을 순서대로 실행하면 데이터 준비 → 학습 → 평가 → `Safetensors` 저장까지 한 번에 따라갈 수 있습니다.

---

## 7. PyTorch와 병행 사용하기

- 기존 PyTorch 모델 코드의 변환 및 수치 비교는 `translate.transpile_code(..., verify_live_torch=True)`로 수행합니다.
- 학습 서버에 GPU 작업이 돌고 있을 때 CPU 단위 테스트를 실행하려면 명령 앞에 `CUDA_VISIBLE_DEVICES=`를 붙입니다.

```bash
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/
```

---

## 관련 문서

- [08 — 다중 언어 네이티브 연동 및 게임·모바일 엔진](../../guides/08-polyglot-interop-and-engines.html)
- [보정 의사결정과 RLCD 핵심 개념](../../concepts/calibrated-decisions-and-rlcd.html)
- [루프 모델과 DLoop 가속 핵심 개념](../../concepts/looped-models-and-dloop-acceleration.html)
- [멀티모달 · 루프 디퓨전 · Intern-S2-Mobius 및 피지컬 AI 핵심 개념](../../concepts/multimodal-looped-diffusion-and-physical-ai.html)
- [오류 코드와 문제 해결 사전](../../operations/error-codes-and-troubleshooting.html)
