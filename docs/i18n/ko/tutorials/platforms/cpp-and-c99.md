# C++20 및 C99 통합 가이드

네이티브 엔진·임베디드·고성능 서버 환경에서는 `crates/synop-ffi`가 제공하는 **순수 ISO C99 ABI(1,857개 심볼 · 193개 크기 고정 POD)** 헤더와 **헤더 온리 C++20 RAII 래퍼** (`cpp/include/synop/*.hpp`)를 사용합니다.

---

## 1. 무종속성 원칙 검증 항목

| 검증 항목 | 계약 및 확인 근거 |
| :--- | :--- |
| **외부 C/C++ 라이브러리** | **0개** (`cpp/CMakeLists.txt`는 `libsynop_ffi`와 표준 수학 라이브러리 `-lm`만 링크 — Boost/Eigen/Protobuf/msvcp140 불필요) |
| **엄격 표준 준수** | C99 헤더는 `gcc -std=c99 -Wall -Wextra -Werror -pedantic`, C++20 래퍼는 `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti` 통과 |
| **4계층 POD 크기 잠금** | 193개 POD 구조체가 `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)`로 컴파일 타임 고정 (예: `SynopServeCalibrationMetrics` 56B, `SynopDepthDistillationResult` 56B, `SynopMeanFlowResult` 64B, `SynopShortcutScfmResult` 48B, `SynopReinFlowResult` 64B, `SynopFqlResult` 64B) |
| **UE5 매크로 오염 내성** | `unreal/Plugins/SynOP/` 헤더가 Unreal/Windows 매크로 15종(`check`, `verify`, `min`, `max` 등) 사전 정의 상태에서 무충돌 컴파일 |

---

## 2. 빌드 산출물과 헤더 위치

```bash
# 1. Rust FFI 라이브러리 빌드
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release

# 2. C99(-pedantic) 및 C++20(-fno-exceptions -fno-rtti) CTest 검증
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DSYNOP_FFI_LIB_DIR=$PWD/target/release
cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
```

- 헤더 디렉터리: `cpp/include/synop/` + `generated/include/synop_abi.h`
  - C99 헤더: `synop_c.h`, `synop_c_compute.h`, `synop_c_nn.h`, `synop_c_serve.h`, `synop_c_rl.h`, `synop_c_translate.h` 등
  - C++20 래퍼: 통합 헤더 `synop.hpp` 및 모듈별 `tensor.hpp`, `safety.hpp`, `compute.hpp`, `nn.hpp`, `serve.hpp`, `rl.hpp`, `translate.hpp`, `expected.hpp` 등

---

## 3. `-fno-exceptions -fno-rtti` 환경 설계

C++20 래퍼는 예외나 RTTI를 사용하지 않고 `synop::Expected<T>`(`cpp/include/synop/expected.hpp`, 고정 288B `ErrorInfo` 내장)로 오류 상태를 반환합니다. 영바이트 팬텀 상태 타입 `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>`는 `sizeof == 8`(원시 포인터 크기)을 유지합니다.

---

## 4. 최신 핵심 API 요약표

| 영역 | C99 심볼 (`synop_c*.h`) | C++20 래퍼 (`cpp/include/synop/*.hpp`) |
| :--- | :--- | :--- |
| **텐서 · 수치 안전성** | `synop_tensor_from_f32_finite`, `synop_tensor_causal_mask_f32`, `synop_tensor_apply_additive_mask`, `synop_tensor_softmax_mask_safe` | `synop::TypedTensor<FiniteState>::from_f32_finite`, `TypedTensor<MaskSafeState>::causal_mask_f32`, `.apply_additive_mask(...)`, `.softmax_mask_safe()` |
| **양자화 · FP8 · 하이브리드 루프** | `synop_compute_quantize_fp8_e4m3`, `synop_compute_fp8_scaled_linear`, `synop_compute_gguf_linear`, `synop_compute_group_int4_linear`, `synop_compute_gated_deltaproduct_recurrence`, `synop_compute_adaln_rmsnorm`, `synop_compute_adaptive_delta_state_update` | `synop::compute::{quantize_fp8_e4m3, fp8_scaled_linear, gguf_linear, group_int4_linear, gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` |
| **NAVER DLoop · `PerLoop`/`LastLoop` KV** | `synop_nn_dloop_stage_confidence`, `synop_serve_recurrent_kv_effective_slots` | `synop::nn::dloop_stage_confidence` (`DLoopConfidenceMetric`), `synop::serve::recurrent_kv_effective_slots` (`RecurrentKvCacheMode`) |
| **보정 의사결정 · 에스컬레이션** | `synop_serve_fit_temperature_newton`, `synop_serve_score_decision_candidates`, `synop_serve_compute_calibration_metrics`, `synop_serve_evaluate_escalation_gate` | `synop::serve::{fit_temperature_newton, score_decision_candidates, compute_calibration_metrics, evaluate_escalation_gate}` |
| **RLCD · 탄력적 깊이 증류** | `synop_rl_calibrated_decision_loss`, `synop_rl_rlcd_reward`, `synop_rl_ppo_clip_loss_masked`, `synop_distill_depth_step` | `synop::rl::{calibrated_decision_loss, rlcd_reward, ppo_clip_loss_masked, depth_distillation_step}` |
| **6대 멀티모달 · 루프 디퓨전 · ASR · 피지컬 AI (15심볼 · 8 POD)** | `synop_radial_spatiotemporal_attn`, `synop_svg2_semantic_block_sparse_attn`, `synop_sage_smooth_quant_attn`, `synop_tdt_transducer_forward_loss`, `synop_tdt_greedy_decode`, `synop_fast_dct_action_encode`, `synop_fast_dct_action_decode`, `synop_rtc_blend_prefix_inpaint`, `synop_latent_cycle_shift_frames`, `synop_mean_flow_step`, `synop_shortcut_scfm_step`, `synop_grpo_guard_regulated_ratio`, `synop_negative_wer_reward`, `synop_reinflow_step_loss`, `synop_fql_step` | `synop::compute::{radial_spatiotemporal_attn, svg2_semantic_block_sparse_attn, sage_smooth_quant_attn, tdt_transducer_forward_loss, tdt_greedy_decode, fast_dct_action_encode, fast_dct_action_decode}`, `synop::nn::{rtc_blend_prefix_inpaint, latent_cycle_shift_frames}`, `synop::rl::{mean_flow_step, shortcut_scfm_step, grpo_guard_regulated_ratio, negative_wer_reward, reinflow_step_loss, fql_step}` |
| **중앙 허브 트랜스파일러** | `synop_translate_supported_dialects_json`, `synop_translate_symbol_through_hub_json`, `synop_translate_weave_all_json` (20개 심볼) | `synop::translate::{supported_dialects_json, symbol_through_hub_json, weave_all_json, OwnedCString}` |

---

## 5. 복사·실행 가능한 End-to-End 예제 (C++20 `-fno-exceptions -fno-rtti` & C99)

저장소의 실행 예제:
- 순수 ISO C99 퀵스타트: [`examples/cpp/c99_quickstart.c`](https://github.com/synop-rs/SynOP/blob/main/examples/cpp/c99_quickstart.c)
- C++20 종합 예제(FP8·DLoop·`LastLoop`·보정 의사결정·RLCD·깊이 증류): [`examples/cpp/cpp20_quant_decision_dloop.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/cpp/cpp20_quant_decision_dloop.cpp)

```bash
# C99 (-pedantic) 직접 컴파일 및 실행
gcc -std=c99 -Wall -Wextra -Werror -pedantic \
    -Icpp/include -Igenerated/include \
    examples/cpp/c99_quickstart.c \
    -Ltarget/release -Wl,-rpath,$PWD/target/release -lsynop_ffi -lm \
    -o /tmp/synop_c99_quickstart && CUDA_VISIBLE_DEVICES= /tmp/synop_c99_quickstart

# C++20 (-fno-exceptions -fno-rtti) 직접 컴파일 및 실행
g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti \
    -Icpp/include -Igenerated/include \
    examples/cpp/cpp20_quant_decision_dloop.cpp \
    -Ltarget/release -Wl,-rpath,$PWD/target/release -lsynop_ffi -lm \
    -o /tmp/synop_cpp20_demo && CUDA_VISIBLE_DEVICES= /tmp/synop_cpp20_demo
```

```cpp
#include <array>
#include <cstdio>
#include <optional>
#include <vector>

#include "synop/synop.hpp"

int main() {
    // 1. 영바이트 팬텀 상태 타입: Finite + MaskSafe -> MaskSafe -> SoftmaxMaskSafe -> Finite
    const std::array<int64_t, 2> dims{2, 2};
    const std::array<float, 4> raw_scores{1.0f, 2.0f, 0.5f, 1.5f};
    auto fin = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) return 1;

    auto masked = fin.value().apply_additive_mask(mask.value());
    if (!masked) return 1;
    auto probs = masked.value().softmax_mask_safe();
    if (!probs) return 1;

    // 2. Layer 1 FP8 E4M3 양자화 및 ScaledLinear
    std::vector<float> w_data(64, 0.1f);
    std::vector<float> x_data(32, 0.25f);
    const std::array<int64_t, 2> w_dims{2, 32};
    const std::array<int64_t, 2> x_dims{1, 32};
    auto w = synop::Tensor::from_f32(w_data, w_dims);
    auto x = synop::Tensor::from_f32(x_data, x_dims);
    if (!w || !x) return 1;
    auto fp8 = synop::compute::quantize_fp8_e4m3(w.value(), true);
    if (!fp8) return 1;
    auto y = synop::compute::fp8_scaled_linear(x.value(), fp8.value().w_fp8, fp8.value().scale);
    if (!y) return 1;

    // 3. NAVER DLoop 신뢰도 & LastLoop KV 슬롯
    const std::array<float, 3> draft_probs{0.92f, 0.88f, 0.95f};
    auto dloop = synop::nn::dloop_stage_confidence(draft_probs, synop::nn::DLoopConfidenceMetric::SumLogProb);
    auto kv_slots = synop::serve::recurrent_kv_effective_slots(synop::serve::RecurrentKvCacheMode::LastLoop, 4);
    if (!dloop || !kv_slots) return 1;

    // 4. Layer 5 보정 의사결정 & 에스컬레이션 게이트
    const std::array<double, 4> cal_logits{2.5, -0.5, -0.2, 2.0};
    const std::array<size_t, 2> cal_targets{0, 1};
    auto temp = synop::serve::fit_temperature_newton(cal_logits, 2, 2, cal_targets, 64);
    if (!temp) return 1;
    const std::array<double, 2> cand_scores{2.2, -0.3};
    auto dec = synop::serve::score_decision_candidates(cand_scores, temp.value());
    if (!dec) return 1;
    auto gate = synop::serve::evaluate_escalation_gate(dec.value().probs, 0.70, 0.15, 0.65);
    if (!gate) return 1;

    // 5. Layer 6 RLCD 손실 & 탄력적 깊이 증류
    const std::array<double, 2> ref_scores{1.9, -0.1};
    auto rlcd = synop::rl::calibrated_decision_loss(
        cand_scores, 0, synop::rl::ProperScoringRule::Hybrid, ref_scores, 0.05, temp.value()
    );
    const std::array<double, 3> s_logits{0.6, 1.4, -0.2};
    const std::array<double, 3> t_logits{0.5, 1.9, -0.4};
    auto dd = synop::rl::depth_distillation_step(
        s_logits, t_logits, 1, 2, 4, 1.0,
        synop::rl::DepthDistillationMode::Ladder,
        synop::rl::DepthDistillationDivergence::ForwardKl,
        1.0, 0.25, 0.0, {}, std::optional<size_t>{1}
    );
    auto hub_rule = synop::translate::symbol_through_hub_json("pytorch", "F.silu", "jax_flax_linen");
    if (!rlcd || !dd || !hub_rule) return 1;

    std::printf("dloop=%.4f kv_slots=%zu fast_accept=%u rlcd=%.4f dd_accept=%.3f hub=%s\n",
                dloop.value(), kv_slots.value(), gate.value().fast_accepted,
                rlcd.value().summary.total_loss, dd.value().summary.self_spec_accept_prob,
                hub_rule.value().c_str());
    return 0;
}
```

---

## 6. C99 직접 호출 시 체크리스트

1. 모든 생성 함수(`synop_*_new`)가 반환한 핸들은 반드시 대응하는 `synop_*_free`로 해제합니다(`NULL` 전달은 안전한 no-op입니다).
2. Rust가 할당한 UTF-8 문자열(`char** out_*`)은 호스트 `free()` 대신 반드시 `synop_string_free`로 해제합니다.
3. 반환 상태 코드(`SynopStatus`)가 `SYNOP_OK`인지 확인한 뒤 출력 포인터를 읽습니다.
4. Rust 패닉은 `ffi_guard`에서 포착되어 상태 코드와 스레드 로컬 오류 버퍼로 변환되므로 C/C++ 경계를 넘지 않습니다.

---

## 관련 문서

- [Unreal Engine 5 통합 가이드](unreal-engine.html)
- [Go 1.22+ (cgo) 통합 가이드](go.html)
- [08 — 다중 언어 네이티브 연동 및 게임·모바일 엔진](../../guides/08-polyglot-interop-and-engines.html)
- [멀티모달 · 루프 디퓨전 · Intern-S2-Mobius 및 피지컬 AI 핵심 개념](../../concepts/multimodal-looped-diffusion-and-physical-ai.html)
- [오류 코드와 문제 해결 사전](../../operations/error-codes-and-troubleshooting.html)
- [보안과 C99 ABI 경계 체크리스트](../../operations/security-and-abi-checklist.html)
