# 05 — 범용 강화학습 및 사후 학습 (`synop-framework::rl`)

Layer 6(`synop-framework::rl`)은 **LLM 사후 학습 / RLVR, 온폴리시 및 분포 매칭 증류(distillation), 디퓨전/플로 RL, 비디오 네이티브 RL, 오디오 코덱-LM RL, 고전 제어/로보틱스 RL, 그리고 모델 기반 월드 모델 RL**을 **20개의 라이브 콜백 브리지 트레이너**로 통합하며, 모든 **6개 언어**(Rust, Python, TypeScript, C99/C++20, C#/Unity IL2CPP, Java 23 Panama FFM)에서 100% 동일한 기능 정합성을 제공합니다.

---

## 1. 전체 20개 트레이너 카탈로그

### A. LLM / 멀티모달 사후 학습 및 RLVR (`rl::trainers::llm` — 5개 트레이너)

| 트레이너 | 알고리즘 / 변형 | 핵심 기능 |
| :--- | :--- | :--- |
| `GrpoTrainer` | `GRPO`, `Dr.GRPO`, `DAPO`, `RLOO` | 그룹 상대 검증 가능 보상 RL(`GrpoAdvantageKind`), clip-higher, KL 페널티, 토큰 단위 마스킹 |
| `PpoTrainer` | `PPO` (GAE + Value Head) | 클리핑된 정책 대리 목적함수, 가치 클리핑, KL 컨트롤러, 크리틱 업데이트 |
| `DpoTrainer` | `DPO`, `IPO`, `SimPO`, `KTO`, `ORPO` | `PreferenceAlgorithm`을 통한 통합 선호도 최적화 |
| `SftTrainer` | 지도 미세조정 (Supervised Fine-Tuning) | 프롬프트 마스킹 교차 엔트로피, 패킹, 그래디언트 누적 |
| `RewardTrainer` | Bradley-Terry 보상 모델링 | 쌍별 마진 랭킹 손실 및 보정(calibration) 진단 |

### B. 온폴리시 및 분포 매칭 증류 (`rl::trainers::distill` — 3개 트레이너)

| 트레이너 | 알고리즘 | 적용 도메인 |
| :--- | :--- | :--- |
| `OpdTrainer` | On-Policy Distillation (`OPD` / `GKD`) | 학생 롤아웃 + 교사 토큰 단위 reverse/forward/JS KL |
| `DmdTrainer` | Distribution Matching Distillation (`DMD` / `DMD2`) | 가짜 스코어 크리틱(fake-score critic)을 활용한 소수 스텝 / 1스텝 디퓨전 및 플로 생성기 증류 |
| `ScmTrainer` | Continuous-Time Consistency (`sCM`) | TrigFlow / 연속 시간 일관성(consistency) 증류 |

### C. 이미지 및 비디오 디퓨전 / 플로 RL (`rl::trainers::diffusion` — 3개 트레이너)

| 트레이너 | 알고리즘 | 핵심 기능 |
| :--- | :--- | :--- |
| `FlowGrpoTrainer` | Flow-GRPO / DDPO | Rectified Flow 및 디퓨전 궤적 상의 그룹 상대 SDE/ODE 궤적 RL |
| `DiffusionDpoTrainer` | Diffusion-DPO | 쌍으로 생성된 샘플에 대한 직접 선호도 최적화 |
| `ReflTrainer` | ReFL / DRaFT | 미분 가능한 보상 모델(`DifferentiableReward`)을 통한 직접 역전파 |

### D. 비디오 네이티브 RL 및 자기회귀 비디오 증류 (`rl::trainers::video` — 2개 트레이너)

| 트레이너 | 알고리즘 | 핵심 기능 |
| :--- | :--- | :--- |
| `VideoGrpoTrainer` | Video-GRPO | 시공간 그룹 롤아웃 채점(시간적 일관성 + 모션 + 미적 보상) |
| `SelfForcingVideoTrainer` | CausVid / Self-Forcing | 학생 모델 자체의 캐시된 프레임 위에서 수행하는 자기회귀 인과 비디오 생성 학습 |

### E. 오디오 언어 모델 / 음성 코덱-LM RL (`rl::trainers::audio_lm` — 3개 트레이너)

| 트레이너 | 알고리즘 | 핵심 기능 |
| :--- | :--- | :--- |
| `AudioLmGrpoTrainer` | Multi-Codebook RVQ GRPO | 음향/의미 코드북 가중 검증 가능 보상(ASR WER, 화자 유사도, MOS) |
| `AudioLmDpoTrainer` | Multi-Codebook RVQ DPO | 계층적 오디오 코덱 스트림 전반에 걸친 선호도 최적화 |
| `AudioLmOpdTrainer` | Audio-LM On-Policy Distillation | 프레임/코드북 정렬 교사-학생 KL(`AudioLmOpdMode`) |

### F. 고전 제어, 로보틱스 및 월드 모델 RL (`rl::trainers::{control, world}` — 4개 트레이너)

| 트레이너 | 알고리즘 | 핵심 기능 |
| :--- | :--- | :--- |
| `EnvPpoTrainer` | 벡터화 환경 PPO | `SyncVecEnv` 및 GAE 기반 온폴리시 연속/이산 제어 |
| `SacTrainer` | Soft Actor-Critic (`SAC`) | 자동 alpha 튜닝 및 리플레이 버퍼를 갖춘 오프폴리시 최대 엔트로피 액터-크리틱 |
| `DqnTrainer` | Double-DQN (`DDQN`) | 타깃 네트워크 및 우선순위/균등 리플레이를 갖춘 이산 행동 오프폴리시 Q-러닝 |
| `DreamerTrainer` | DreamerV3 / Dyna | 학습된 잠재 RSSM 월드 모델 + 상상(imagination) 롤아웃 + symlog two-hot 가치 학습 |

---

## 2. 라이브 다중 언어 콜백 브리지 아키텍처

단순히 설정 구조체만 노출하는 모의(toy) 바인딩과 달리, **20개 트레이너 모두 호스트 언어의 콜백(보상, 정책 로그 확률, 환경, 크리틱)을 Rust로 직접 브리지하여 모든 언어에서 실제 학습 스텝을 실행**합니다:

| 호스트 언어 | 콜백 메커니즘 | 무크래시(Zero-Crash) 보장 |
| :--- | :--- | :--- |
| **Rust** | 네이티브 트레이트 객체 (`Fn` / `Send + Sync`) | 오버헤드 없는 직접 호출 |
| **Python** | `PyO3` `Py<PyAny>` 트램펄린 (`src/python/rl_trainers.rs`) | GIL 관리 하의 Python 예외 전파 |
| **TypeScript** | Node-API v9 `JsFunction` 콜백 (`crates/synop-node`) | 구조화된 JS `Error` 전파 |
| **C99 / C++20 / UE5** | 타입 지정 C 함수 포인터 + `void* user_data` (`synop_c_rl_trainers.h`) | `PanicFirewall` + `synop::Expected<T>` (`-fno-exceptions`) |
| **C# / Unity IL2CPP** | `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]` + `[MonoPInvokeCallback]` | IL2CPP AOT 정적 델리게이트 + `GCHandle` 피닝 |
| **Java 23 / Android JNI** | `Linker.upcallStub` (Panama FFM) 및 `JavaVM` `GlobalRef` (`SyncVecEnv` JNI) | 스코프 제한 `Arena` 수명 관리 및 JNI 예외 검사 |

---

## 3. 최소 Python 예제 (`GrpoTrainer` + `DiagnosticsCallback`)

```python
import synop.rl as srl
from synop.inspect import DiagnosticsSuite

# Build GRPO config (supports GRPO, Dr.GRPO, DAPO, RLOO)
cfg = srl.GrpoConfig(
    group_size=4,
    clip_eps=0.2,
    kl_beta=0.01,
)

# Run verifiable reward scoring + policy gradient step via live callback bridge
# Attach DiagnosticsSuite / DiagnosticsCallback to monitor norms & gradient spikes each step.
suite = DiagnosticsSuite()
print("GRPO config initialized:", cfg)
```

C++, C#/Unity, TypeScript, Java 23에서의 콜백 등록 방법은 [08 — 다중 언어 네이티브 상호운용 및 게임/모바일 엔진](08-polyglot-interop-and-engines.md)을 참고하시기 바랍니다.
