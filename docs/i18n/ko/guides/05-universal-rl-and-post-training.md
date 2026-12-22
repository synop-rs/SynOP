# 05 — 범용 RL 및 사후 학습 (`synop-framework::rl`)

:::tldr
- **목표** | 6개 언어 전반에서 단일 Rust 수치 코어 위의 20종 라이브 RL, 선호도, 증류, 확산/비디오/오디오, 제어 트레이너를 실행합니다.
- **순서** | SPI 콜백 구현 -> 롤아웃 샘플링 및 보상 채점 -> 어드밴티지 및 KL 가드 계산 -> `VerifiedGrads` 갱신 및 가중치 동기화.
- **보장** | 모든 트레이너에 `LogProbF32` 경계 검증, `[-20, 20]` 로그 비율 클램핑, `NumericFirewall`, 컴파일 타임 `VerifiedGrads` 증거가 적용됩니다.
:::

> **먼저 알아둘 용어**: **SPI(Service Provider Interface)**는 학습 알고리즘(트레이너)과 실제 모델·환경 실행기를 떼어 놓는 교체 가능한 연결 규격입니다. **RLVR**은 정답 검증기(수학·코드 테스트 등)의 이진/스칼라 보상으로 모델을 사후 학습하는 강화학습이며, **`LogProbF32`**는 `NaN`이나 양수(`p > 1`)를 거부하는 로그 확률 전용 타입입니다. *(관련 개념 입문서: [텐서 상태 구분과 `NaN`/`Inf` 전이 차단](../concepts/compile-time-typestates-and-numeric-safety.html) · [분산 병렬화와 `DeviceMesh` · `FSDP2`](../concepts/distributed-parallelism-and-fsdp2.html))*

## 1. 통합 RL 아키텍처

Layer 6(`synop-framework::rl`)은 좁은 서비스 제공자 인터페이스(`crates/synop-framework/src/rl/spi.rs`)를 통해 수치 RL 커널을 모델 런타임·시뮬레이터와 분리합니다. 트레이너가 어드밴티지 정규화, 손실 수식, `NumericFirewall`, `CallbackChain`을 담당하며 Rust, Python, TypeScript, C++20/UE5, C#/Unity, Java 23의 호스트 코드가 롤아웃, 보상, 정책 순전파/역전파, 가중치 동기화를 공급합니다.

```mermaid
flowchart TD
    subgraph Rollout["1. 롤아웃 및 검증기 (6개 호스트 언어)"]
        RB["RolloutBackend / Env<br/>프롬프트 그룹 &amp; VecEnv 스텝"]
        RF["RewardFn / CompositeReward<br/>검증기 &amp; DifferentiableReward"]
        PB["PolicyBackend / Generator<br/>log_probs, 가치, 잠재 변수"]
        RP["ReferencePolicy / Teacher<br/>고정 참조 &amp; ScoreCriticBackend"]
    end

    subgraph Guard["2. 어드밴티지 및 KL 가드 (Rust 코어)"]
        FW["NumericFirewall<br/>LogProbF32 &amp; [-20, 20] 클램프"]
        ADV["어드밴티지 추정기<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda"]
        LOSS["순수 손실 커널<br/>Surrogate / DPO / OPD / DMD2 / SAC"]
    end

    subgraph Update["3. 검증된 갱신 및 텔레메트리"]
        VG["VerifiedGrads::clip_and_verify<br/>단일 패스 NaN/Inf + L2 클립"]
        OPT["Optimizer::step_verified<br/>WeightSyncPort 핫스왑"]
        CB["DiagnosticsCallback<br/>Welford 스파이크 &amp; HTML/JSON"]
    end

    RB & PB -->|"RolloutSample / log_probs"| FW
    RF -->|"RewardOutcome"| ADV
    RP -->|"ref / teacher / real_score"| LOSS
    FW --> ADV --> LOSS
    LOSS -->|"검증된 그래디언트 신호"| VG --> OPT
    LOSS -->|"TrainEvent::StepEnd"| CB
```

:::cards
@card [RLVR] 추론 및 정책 그래디언트
`GrpoTrainer`(GRPO, Dr.GRPO, DAPO, RLOO), `PpoTrainer`(GAE 액터-크리틱), `SftTrainer`, `RewardTrainer`를 제공합니다. 크리틱 네트워크 없이 검증 가능한 수학/코드/도구 보상으로 학습할 때 `GrpoTrainer`를 선택합니다.

@card [OFFLINE] 오프라인 선호도 최적화
`DpoTrainer`는 6개 목적 함수를 구동합니다: `Sigmoid` DPO, `Ipo`, `Cdpo`, `SimPo`, `Kto`(비쌍형), `Orpo`. GPU 메모리에 고정 참조 모델을 올릴 수 없을 때 `SimPO` 또는 `ORPO`를 선택합니다.

@card [DISTILL] 온폴리시 및 스코어 증류
`OpdTrainer`(OPD / GKD / 하이브리드 OPD+RLVR), `DmdTrainer`(DMD / DMD2), `ScmTrainer`(`sCM` / TrigFlow)를 제공합니다. 노출 편향을 제거하고 50스텝 생성기를 1–4스텝으로 압축합니다.

@card [MULTIMODAL] 확산, 비디오 및 오디오-LM
`FlowGrpoTrainer`, `DiffusionDpoTrainer`, `ReflTrainer`, `VideoGrpoTrainer`, `SelfForcingVideoTrainer`, `AudioLmGrpoTrainer`, `AudioLmDpoTrainer`, `AudioLmOpdTrainer`를 지원합니다. 5D `[B, T, C, H, W]` 잠재 텐서, KV 캐시 인과 청크, 계층적 RVQ 코드북을 다룹니다.

@card [CONTROL] 로보틱스 및 월드 모델
`EnvPpoTrainer`(`SyncVecEnv`), `SacTrainer`(트윈-Q + 자동 $\alpha$), `DqnTrainer`(Double-DQN + Huber), `DreamerTrainer`(`symlog`/`symexp` 가치 헤드 기반 RSSM 잠재 상상)를 제공합니다.
:::

## 2. RLVR 사후 학습 스텝 순서

단일 `GrpoTrainer::step`은 롤아웃 생성, 호스트 보상 채점, Rust 어드밴티지/KL 계산, 검증된 파라미터 갱신을 엄격한 순서대로 실행합니다.

```mermaid
sequenceDiagram
    autonumber
    participant Policy as PolicyBackend
    participant Sampler as RolloutBackend
    participant Reward as RewardCallback
    participant Core as 어드밴티지 및 KL 코어
    participant Grads as VerifiedGrads
    participant Opt as 옵티마이저 및 동기화

    Policy->>Sampler: generate(prompts, group_size=K)
    Sampler-->>Core: RolloutSample[K] (old_log_probs, token_ids)
    Sampler->>Reward: 6개 언어 SPI로 score(samples) 호출
    Reward-->>Core: RewardOutcome[K]
    Policy->>Core: compute_log_probs + ref_log_probs
    Core->>Grads: 클립 대리 손실 + K3 KL grad_signals
    Grads->>Opt: clip_and_verify -> step_verified
    Opt-->>Sampler: WeightSyncPort::sync_weights(gen)
```

:::steps
#### 1. 롤아웃 그룹 샘플링
`RolloutBackend::generate(prompts, group_size)`가 프롬프트당 $K$개의 궤적(`RolloutSample`)을 행동 정책 `old_log_probs` 및 선택적 캐시 `ref_log_probs`와 함께 반환합니다. DAPO 동적 샘플링에서는 롤아웃 백엔드 내부에서 분산이 0인 그룹($\sigma_g \approx 0$)을 걸러내고 재샘플링합니다.

#### 2. 6개 언어 보상 콜백으로 채점
`RewardFn` 또는 가중 `CompositeReward`가 Rust, Python, TypeScript, C++20, C#, Java 전반의 수학/코드 검증기, 신경망 RM, CLIP/PickScore, ASR WER로 각 궤적을 채점하고 `RewardOutcome` 스칼라와 항목별 내역을 반환합니다.

#### 3. 정규화 어드밴티지 및 KL 가드 계산
`NumericFirewall`이 `LogProbF32`($v \le 0.0$ 및 유한성)를 검증하고 지수화 전에 로그 비율을 `[-20.0, 20.0]`으로 클램핑합니다. 그룹 어드밴티지(`StandardGrpo`, `DrGrpo`, `Rloo`)는 비대칭 클리핑(`clip_low`, `clip_high`) 및 Schulman `KlEstimator::K3`와 결합됩니다.

#### 4. 검증된 그래디언트 스텝 적용 및 가중치 동기화
`PolicyBackend::apply_step` 내부에서 `VerifiedGrads::clip_and_verify`가 단일 패스로 `NaN`/`Inf` 검사와 전역 $L_2$ 노름 클리핑을 수행해 `Optimizer::step_verified`용 컴파일 타임 증거를 발급합니다. `weight_sync_every` 스텝마다 `snapshot_params`가 갱신된 가중치를 `WeightSyncPort`로 푸시합니다.
:::

## 3. 알고리즘 비교 및 핵심 목적 함수

:::compare
@col a GRPO / Dr.GRPO / RLOO (온라인 RLVR)
- 프롬프트당 최신 온폴리시 그룹($K = 4\text{–}16$)을 생성해 크리틱 네트워크를 제거합니다.
- DAPO **Clip-Higher**(`clip_low=0.2`, `clip_high=0.28`), `kl_beta=0.0..0.04`, `KlEstimator::K3`를 지원합니다.
- 긴 추론 체인에서 $1/\sigma_g$ 난이도 편향과 길이 편향을 없애려면 `DrGrpo`를 사용합니다.

@col b DPO / SimPO / ORPO (오프라인 선호도)
- 롤아웃 엔진 없이 정적 `(chosen, rejected)` 쌍 또는 비쌍형 `KTO` 이진 로그(`step_kto`)로 직접 학습합니다.
- `IPO`와 `cDPO`는 노이즈가 섞인 인간 선호도 라벨의 과적합을 억제합니다.
- `SimPO`(`beta=2.0..2.5`, `gamma=0.5..1.5`, `length_normalize=true`)와 `ORPO`는 참조 모델이 필요 없습니다.
:::

### GRPO / Dr.GRPO / RLOO 클립 대리 목적 함수

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

여기서 $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$이며 비음수 Schulman `KlEstimator::K3`는 $e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$입니다.

- **`StandardGrpo` (기본값)**: $A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$ ($\epsilon = 10^{-6}$), 프롬프트별 스케일 불변.
- **`DrGrpo`** (`GrpoGroupNormalizer::dr_grpo()`): $A_i = r_i - \mu_g$, $1/\sigma_g$ 이상치 가중과 길이 편향 제거.
- **`Rloo`** (`RlooEstimator`): $A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$, 비편향 leave-one-out 베이스라인.

### DPO 및 무참조 SimPO

$$\mathcal{L}_{\text{DPO}}(\theta) = -\log\sigma\!\big(\beta(\Delta_\theta - \Delta_{\text{ref}})\big), \qquad \Delta = \log\pi(y^+) - \log\pi(y^-)$$

$$\mathcal{L}_{\text{SimPO}}(\theta) = -\log\sigma\!\left(\beta\!\left(\frac{1}{|y^+|}\log\pi_\theta(y^+) - \frac{1}{|y^-|}\log\pi_\theta(y^-)\right) - \gamma\right)$$

### 온폴리시 증류 (`OpdTrainer` / 하이브리드 OPD+RLVR)

`OpdTrainer`는 학생 모델에서 롤아웃을 생성하고 고정 `TeacherPolicy`에 샘플링된 토큰의 스칼라 로그확률 $\ell_t$만 질의합니다(RPC로 전체 어휘 로짓을 전송하지 않음). 기본 `ReverseKl`은 K3 $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$을 사용하며, `with_reward_fn`과 `rl_weight > 0.0`을 결합하면 클립 PPO 대리 손실 내부에서 하이브리드 토큰별 어드밴티지를 구성합니다.

$$A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$$

## 4. 실행 예제 (6개 언어 전체)

모든 바인딩은 동일한 Rust 학습 스텝을 실행하면서 호스트별 메모리 안전성과 오류 변환 규칙을 지킵니다(`PyO3` GIL + `PyErr`, Node-API v9 `EnvScope` + `using`, C99 `PanicFirewall` + C++20 `Expected<T>`, Unity IL2CPP `GCHandle` + `[AOT.MonoPInvokeCallback]`, Java 23 `Arena.ofShared()` + `Linker.upcallStub`, Android JNI `NewGlobalRef`).

:::tabs group=lang
@tab [rs] Rust
```rust
use std::sync::Arc;
use synop_autograd::{Optimizer, VerifiedGrads};
use synop_dtype::{LogProbF32, PositiveF32};
use synop_framework::{
    DiagnosticsCallback, DiagnosticsCallbackConfig,
    rl::{CompositeReward, GrpoAdvantageKind, GrpoConfig, GrpoTrainer, KlEstimator},
};

// 1. Validate policy log-probs at the boundary (rejects > 0.0 or NaN/Inf).
let lp = LogProbF32::try_new(-0.42)?;
let _raw: f32 = lp.get();

// 2. Inside PolicyBackend::apply_step, issue a compile-time VerifiedGrads witness:
let max_norm = PositiveF32::try_new(1.0)?;
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)?;
optimizer.step_verified(&mut params, verified)?;

// 3. Compose verifiable + style rewards and wire DiagnosticsCallback onto GrpoTrainer:
let mut reward = CompositeReward::new();
reward.add(1.0, accuracy_verifier)?.add(0.1, format_verifier)?;

let diag_cb = DiagnosticsCallback::new(DiagnosticsCallbackConfig {
    model_name: "qwen_math_grpo".into(),
    every_n_steps: 1,
    max_history: 256,
    spike_z_threshold: 4.5,
    stop_on_critical: true,
});

let mut trainer = GrpoTrainer::new(
    GrpoConfig {
        group_size: 8,
        clip_low: 0.2,
        clip_high: 0.28, // DAPO Clip-Higher
        kl_beta: 0.01,
        kl_estimator: KlEstimator::K3,
        advantage_kind: GrpoAdvantageKind::DrGrpo,
        ..GrpoConfig::default()
    },
    policy,
    rollout_backend,
    Arc::new(reward),
)?
.with_ref_policy(ref_policy)
.with_weight_sync(weight_sync_port)
.with_callback(diag_cb.clone());

if let Some(html) = diag_cb.export_latest_html() {
    std::fs::write("grpo_diagnostics.html", html)?;
}
```

@tab [py] Python
```python
from synop import rl

class MyPolicy:
    def __init__(self) -> None:
        self.bias, self.gen = -0.3, 0
    def compute_log_probs(self, samples):
        return [[self.bias - 0.05 * ((t % 5) + 1) for t in s["response_ids"]] for s in samples]
    def apply_step(self, samples, grad_signals, learning_rate, max_grad_norm=None):
        flat = [g for row in grad_signals for g in row]
        gn = sum(g * g for g in flat) ** 0.5
        self.bias -= learning_rate * (sum(flat) / max(len(flat), 1))
        self.gen += 1
        return gn
    def weight_generation(self) -> int: return self.gen
    def snapshot_params(self): return {"bias": [self.bias]}

policy = MyPolicy()
trainer = rl.GrpoTrainer(
    policy, rollout_backend,
    reward_fn=lambda samples: [1.0 if sum(s["response_ids"]) % 2 == 0 else 0.0 for s in samples],
    use_cached_ref=True, group_size=4, clip_low=0.2, clip_high=0.28, kl_beta=0.01,
    advantage_kind="dr_grpo", learning_rate=1e-4,
)
summary = trainer.step([{"prompt_id": 1, "token_ids": [1, 2, 3]}])
print(summary["step"], summary["metrics"]["grpo/reward_mean"])
```

@tab [ts] TypeScript
```ts
import { GrpoTrainer } from "@synop/core";

let theta = -0.8;
using trainer = new GrpoTrainer(
  {
    generate: (prompt, idx) => ({
      promptIds: prompt.tokenIds ?? [1, 2],
      responseIds: [10 + idx, 11 + idx, 12 + idx],
      oldLogProbs: [theta, theta - 0.02, theta - 0.04],
      refLogProbs: [-0.9, -0.85, -0.8],
    }),
    score: (sample) => (sample.responseIds[0] ?? 10) * 0.25,
    computeLogProbs: (sample) => sample.responseIds.map((_, i) => theta - 0.02 * i),
    applyStep: (_samples, grads, lr) => {
      const gn = Math.hypot(...grads.flatMap((g) => Array.from(g)));
      theta -= lr * gn * 0.1;
      return gn;
    },
  },
  { groupSize: 4, ppoEpochs: 2, klBeta: 0.04, klKind: "k3", useCachedRef: true },
);
const s1 = trainer.step([{ promptId: 1, tokenIds: [1, 2, 3] }]);
```

@tab [cpp] C++20
```cpp
#include "synop/rl_trainers.hpp"

auto cfg = synop::rl::default_env_ppo_config();
cfg.num_envs = 4; cfg.obs_dim = 8; cfg.action_dim = 2; cfg.rollout_steps = 32;
// EnvPpoTrainer binds C++ lambdas via static noexcept trampolines + void* user_data
// and an optional SynopRlDropFn destructor, returning synop::Expected<EnvPpoTrainer>
// so -fno-exceptions engines (UE5) handle errors without C++ exceptions across C99 ABI.
```

@tab [cs] C# / Unity
```csharp
// Managed callbacks are pinned via GCHandle and dispatched through IL2CPP AOT-safe static stubs;
// the native Drop trampoline frees the GCHandle deterministically on disposal.
[AOT.MonoPInvokeCallback(typeof(SynopRlRewardSampleFn))]
private static SynopStatus RewardTrampoline(
    ref SynopRlSampleViewNative sample, IntPtr userData, out float outScore)
{
    var cb = (Func<RlSampleView, float>)GCHandle.FromIntPtr(userData).Target!;
    outScore = cb(RlSampleView.FromNative(ref sample));
    return SynopStatus.Ok;
}
```

@tab [java] Java 23 / Android
```java
// Java 23 Panama FFM: pins Linker.upcallStub pointers in Arena.ofShared(),
// closed only after synop_rl_grpo_trainer_free finishes in try-with-resources.
try (GrpoTrainer trainer = GrpoTrainer.create(
        cfg, policyLogProbsFn, policyApplyStepFn, rolloutFn, rewardFn, refLogProbsFn, null).unwrap()) {
    RlStepSummary s = trainer.step(List.of(new RolloutPrompt(1L, new int[]{1, 2, 3}))).unwrap();
}

// Android JNI: caches JavaVM* + NewGlobalRef(callback), checking ExceptionCheck after every upcall.
long[] outHandle = new long[1];
int st = SynopJniBridge.rlSyncVecEnvCreate(numEnvs, obsDim, actionDim, envCallback, outHandle);
```
:::

## 5. 상세 참조

:::details 전체 20종 라이브 RL 트레이너 매트릭스 (7개 모달리티 패밀리)
모든 트레이너는 `TrainConfig`(`learning_rate`, `max_grad_norm`, `weight_sync_every`, `seed`)를 감싸며 `TrainEvent::StepEnd`를 `CallbackChain`으로 발행합니다.

| # | 패밀리 | 트레이너 | 설정 구조체 | 주요 기본값 및 모드 | 메트릭 접두어 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | LLM / RLVR | `GrpoTrainer` | `GrpoConfig` | `group_size=4`, `ppo_epochs=1`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `kl_estimator=K3`, `StandardGrpo`/`DrGrpo`/`Rloo` | `grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 2 | LLM / RLVR | `PpoTrainer` | `PpoConfig` | `GaeEstimator`: `ppo_epochs=2`, `gamma=1.0`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`, `kl_coef=0.05` | `ppo/*` (`loss`, `policy_loss`, `value_loss`, `approx_kl`) |
| 3 | LLM / RLVR | `DpoTrainer` | `DpoConfig` | `beta=0.1`, `length_normalize=false`; 6종 변형: `Sigmoid`, `Ipo`, `Cdpo`, `SimPo`, `Kto` (`step_kto`), `Orpo` | `dpo/*`, `orpo/*`, `kto/*` (`loss`, `margin`, `accuracy`) |
| 4 | LLM / RLVR | `SftTrainer` | `SftConfig` | `completion_only=true` (`sft_masked_ce_loss`, `loss_mask=false`는 프롬프트 그래디언트 0 처리) | `sft/*` (`loss`, `perplexity`) |
| 5 | LLM / RLVR | `RewardTrainer` | `RewardConfig` | `margin=0.0`, Bradley-Terry $-\log\sigma(r(y^+) - r(y^-) - m)$ | `rm/*` (`loss`, `accuracy`, `margin`) |
| 6 | 증류 | `OpdTrainer` | `OpdConfig` | `group_size=2`, `distill_weight=1.0`, `rl_weight=0.0`, `clip_range=0.2`; `ReverseKl`, `ForwardKl`, `GeneralizedJsd{beta}`, `SkewKl{alpha}` | `opd/*` (`loss`, `distill_loss`, `mean_log_ratio`) |
| 7 | 증류 | `DmdTrainer` | `DmdConfig` | `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `normalize_dmd_grad=true`, `gan_weight=0.0`, `regression_anchor_weight=0.0` | `dmd/*` (`loss`, `fake_score_loss`, `gan_loss`) |
| 8 | 증류 | `ScmTrainer` | `ScmConfig` | TrigFlow $x_t = \cos(\frac{\pi}{2}t)x_0 + \sin(\frac{\pi}{2}t)\epsilon$, Pseudo-Huber `huber_c=0.05`, `tangent_warmup_steps=10` | `scm/*` (`loss`, `warmup_scale`) |
| 9 | 확산 / 플로우 | `FlowGrpoTrainer` | `FlowGrpoConfig` | 5D `[B,T,C,H,W]` SDE 로그확률(`ddpo_flow_grpo_loss`): `group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `video_early_step_boost=1.0` | `flow_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 10 | 확산 / 플로우 | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | 참조 대비 노이즈 제거 오차 마진; `beta=100.0` (픽셀/잠재 MSE `500..5000`; 속도 타깃 `1..10`) | `diffusion_dpo/*` (`loss`, `margin`, `accuracy`) |
| 11 | 확산 / 플로우 | `ReflTrainer` | `ReflConfig` | `DRaFT-K` 경유 직접 $-\text{reward\_scale}\cdot\nabla_x R(x_0)$: `reward_scale=1.0`, `anchor_weight=0.1`, `trunc_backprop_steps=1` | `refl/*` (`loss`, `reward_mean`, `anchor_loss`) |
| 12 | 비디오 네이티브 | `VideoGrpoTrainer` | `VideoGrpoConfig` | `group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `temporal_smoothness_penalty=0.1`, `flicker_penalty=0.2`, `early_chunk_weight=1.25` | `video_grpo/*` (`loss`, `reward_mean`, `temporal_penalty`) |
| 13 | 비디오 네이티브 | `SelfForcingVideoTrainer` | `SelfForcingConfig` | 학생 KV 캐시 청크(`SelfForcingVideoItem`) + DMD2: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `boundary_continuity_weight=0.1`, `grad_horizon_chunks=None` | `self_forcing/*` (`loss`, `fake_score_loss`, `continuity_loss`) |
| 14 | 오디오-LM | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `rvq_multi_codebook_grpo_loss` + `audio_text_alignment_loss`: `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `alignment_penalty_weight=0.05`, `[1.0, 8.0]` frames/tok | `audio_grpo/*` (`loss`, `reward_mean`, `alignment_penalty`) |
| 15 | 오디오-LM | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `beta=0.1`, `loss_kind=Sigmoid`/`Ipo`/`Cdpo`/`SimPo`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `length_normalize=true` | `audio_dpo/*` (`loss`, `margin`, `accuracy`) |
| 16 | 오디오-LM | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `group_size=2`, `mode=SpeechToSpeech` 또는 `TextTeacherToAudioStudent`, `divergence=ReverseKl`, `acoustic_anchor_weight=0.2` | `audio_opd/*` (`loss`, `distill_loss`, `acoustic_anchor_kl`) |
| 17 | 제어 / 로보틱스 | `EnvPpoTrainer` | `EnvPpoConfig` | `SyncVecEnv` + `ControlActorCritic`: `rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01` | `env_ppo/*` (`loss`, `policy_loss`, `value_loss`, `entropy`) |
| 18 | 제어 / 로보틱스 | `SacTrainer` | `SacConfig` | 트윈-Q + Polyak + `ReplayBuffer`: `gamma=0.99`, `tau=0.005`, `batch_size=32`, `learning_starts=32`, `initial_alpha=0.2`, `auto_alpha=true`, `target_entropy=-1.0`, `alpha_lr=3e-4` | `sac/*` (`critic_loss`, `actor_loss`, `alpha`, `alpha_loss`) |
| 19 | 제어 / 로보틱스 | `DqnTrainer` | `DqnConfig` | Double-DQN (`double_dqn_huber_loss`): `gamma=0.99`, `batch_size=32`, `learning_starts=32`, `target_update_every=10`, `target_tau=1.0`, `huber_delta=1.0`, `500`스텝 동안 `eps=1.0->0.05` | `dqn/*` (`loss`, `epsilon`, `mean_q`) |
| 20 | 월드 모델 | `DreamerTrainer` | `DreamerConfig` | RSSM(`world_dynamics_kl_loss` free-bits) + `dreamer_lambda_returns` + `symlog`/`symexp`: `world_model_lr=3e-4`, `batch_size=16`, `learning_starts=16`, `imagination_horizon=8`, `gamma=0.99`, `lambda=0.95` | `dreamer/*` (`total_loss`, `world_model_loss`, `dynamics_kl`, `actor_loss`, `critic_loss`) |

#### `DpoTrainer` 6가지 선호도 목적 함수 (`PreferenceAlgorithm` / `DpoLossKind`)

| 알고리즘 | 설정 변형 | 수식 목적 함수 | 참조 모델 필요 |
| :--- | :--- | :--- | :--- |
| **DPO** | `Dpo(DpoLossKind::Sigmoid)` | $-\log\sigma(\beta(\Delta_\theta - \Delta_{\text{ref}}))$ | 필요 |
| **IPO** | `Dpo(DpoLossKind::Ipo)` | $((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta})^2$ | 필요 |
| **cDPO** | `Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$ | 필요 |
| **SimPO** | `Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma(\beta(\frac{1}{\lvert y^+ \rvert}\log\pi(y^+) - \frac{1}{\lvert y^- \rvert}\log\pi(y^-)) - \gamma)$ | **불필요** |
| **KTO** | `Kto { desirable_weight, undesirable_weight }` | 비쌍형 이진 피드백 기반 전망 이론 손실 (`step_kto`) | 필요 |
| **ORPO** | `Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda\log\sigma(\log(\text{odds}_\theta(y^+) / \text{odds}_\theta(y^-)))$ | **불필요** |

#### 모달리티별 핵심 수식

- **DMD / DMD2 스코어 매칭 (`DmdTrainer`)**:
  $$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$
- **Diffusion-DPO (`DiffusionDpoTrainer`)**:
  $$\mathcal{L} = -\log\sigma\!\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$$
- **비디오 시간 일관성 (`VideoGrpoTrainer`)**:
  $$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$
- **DreamerV3 상상 $\lambda$-리턴 (`DreamerTrainer`)**:
  $$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big), \qquad \mathrm{symlog}(x) = \mathrm{sign}(x)\ln(|x| + 1)$$

#### SPI 트레이트 계약 (`crates/synop-framework/src/rl/spi.rs`)

| SPI 트레이트 | 핵심 메서드 | 프로덕션 구현 예시 |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params` | SynOP 네이티브 모델, PyTorch/FSDP 브리지, LoRA 어댑터 |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`, 원격 vLLM/SGLang 클러스터, 확산/플로우 샘플러 |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>` | 수학/코드 검증기, 신경망 RM, CLIP/PickScore, ASR WER, RPC |
| `ReferencePolicy` / `TeacherPolicy` | 고정 `ref_log_probs` 또는 `teacher_log_probs` (`CachedRefPolicy`) | 기본 가중치, LoRA 비활성 패스, 대형 교사 서버 |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`, NCCL 브로드캐스트, HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | 소수 스텝 잠재 생성기 + 고정 실제 스코어 및 온라인 가짜 스코어 크리틱 | DMD2, sCM, Self-Forcing용 DiT / UNet / 인과 비디오 DiT |
| `DifferentiableReward` | 잠재/픽셀 공간의 스칼라 보상 + $\nabla_x R(x)$ | 미분 가능 미학, PickScore, 물리 헤드 (`ReflTrainer`) |
| `Env` / `VecEnv` / `SyncVecEnv` | 종료/절단 시 자동 리셋을 포함한 `reset` / `step` | Gymnasium, MuJoCo, IsaacLab, Unity ML-Agents, UE5, Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | 액터-크리틱, 트윈-Q, Q-네트워크, RSSM 상상 백엔드 | 연속/이산 로보틱스 정책 및 잠재 월드 모델 |

#### 시나리오별 트레이너 선택 매트릭스

| 시나리오 / 모달리티 | 트레이너 | 우선 튜닝 파라미터 |
| :--- | :--- | :--- |
| 검증 가능한 보상의 LLM 수학 / 코드 / 도구 사용 | `GrpoTrainer` (`DrGrpo` + Clip-Higher) | `group_size=8..16`, `clip_high=0.28`, `kl_beta=0.0..0.01` |
| 학습된 신경망 RM과 밀집 보상의 LLM RLHF | `PpoTrainer` | `gamma=1.0`, `kl_coef=0.05`, 크리틱 웜업(`vf_coef=0.5..1.0`) |
| 오프라인 선호도 쌍 (노이즈 라벨 vs 저VRAM) | `DpoTrainer` (`IPO` / `SimPO`) | 노이즈 쌍은 `IPO`, 참조 모델 제거는 `SimPO`(`length_normalize=true`) |
| 비쌍형 좋아요 / 싫어요 로그 | `DpoTrainer` (`Kto`, `step_kto`) | `desirable_weight` / `undesirable_weight` 조정 |
| 70B 교사 모델을 7B 학생 모델로 증류 | `OpdTrainer` (`ReverseKl` / `GeneralizedJsd`) | 하이브리드 OPD+RLVR 시 `rl_weight > 0` 추가 |
| 50스텝 DiT/Flow를 1–4스텝으로 압축 | `DmdTrainer` 또는 `ScmTrainer` | 1–4스텝 선명도는 `DmdTrainer`(`fake_score_steps_per_gen_step=3..5`) |
| 비미분 보상의 이미지/비디오 플로우 RL | `FlowGrpoTrainer` / `VideoGrpoTrainer` | `video_early_step_boost=1.2..1.5`, `flicker_penalty` 조정 |
| 미분 가능한 미학/물리 보상의 확산 학습 | `ReflTrainer` | `trunc_backprop_steps=1..4`, `anchor_weight=0.1` |
| 노출 편향 드리프트 없는 스트리밍 인과 비디오 | `SelfForcingVideoTrainer` | 분 단위 비디오에는 `grad_horizon_chunks` 설정 |
| 음성 코덱-LM RL 또는 교차 모달 텍스트 증류 | `AudioLmGrpoTrainer` / `AudioLmOpdTrainer` | `codebook_weights` 및 `TextTeacherToAudioStudent`(`acoustic_anchor_weight=0.2`) 조정 |
| 고속 병렬 물리 vs 고비용 연속 로보틱스 | `EnvPpoTrainer` / `SacTrainer` / `DreamerTrainer` | 1000+ 환경은 `EnvPpoTrainer`, `SacTrainer`(`target_entropy=-dim(A)`), `DreamerTrainer`(`imagination_horizon=8..15`) |
:::

:::details 안정성 가드 및 문제 해결
#### 3계층 수치 방어
1. **도메인 타입 입력 및 `NumericFirewall`**: `LogProbF32::try_new(v)`가 진입 시점에 양수·비유한 로그확률을 거부합니다. 모든 손실 커널은 입력·출력·`MetricMap` 스칼라에 `ensure_finite_f32`/`ensure_finite_f64`를 적용하고 로그 비율을 `[-20.0, 20.0]`으로 클램핑합니다.
2. **컴파일 타임 `VerifiedGrads` 증거**: `VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)`가 단일 패스로 유한성 검증과 전역 $L_2$ 노름 클리핑을 수행합니다. `Optimizer::step_verified`는 미검증 그래디언트 버퍼를 받지 않습니다.
3. **실시간 `DiagnosticsCallback`**: `loss`와 `grad_norm`에 대해 4차 `OnlineWelfordState`를 추적하며 비유한 메트릭을 즉시 탐지하고 `stop_on_critical=true`일 때 `CallbackAction::StopTraining`으로 학습을 안전하게 중단합니다.

#### 다중 언어 콜백 브리지 아키텍처
- **Rust**: `synop-framework::rl::spi`의 제로 오버헤드 `Arc<dyn Trait>`(`Send + Sync`).
- **Python (`src/python/rl_trainers.rs`)**: `Py<PyAny>` 어댑터가 `Python::with_gil`로 GIL을 획득하고 형상을 검증하며 `PyErr`를 `FrameworkError::ExternalServiceError`로 왕복 전달.
- **TypeScript (`crates/synop-node/src/rl_trainers.rs`)**: `napi_create_reference` + `owner_thread: ThreadId` + RAII `EnvScope` + `Symbol.dispose`(`using`).
- **C99 / C++20 (`crates/synop-ffi/src/rl_trainers.rs`, `cpp/include/synop/rl_trainers.hpp`)**: `extern "C"` 함수 포인터 + `void* user_data` + `SynopRlDropFn`을 `PanicFirewall`로 감싸 `synop::Expected<T>` 반환.
- **C# / Unity IL2CPP (`csharp/src/SynOP/Rl/RlTrainers.cs`)**: `GCHandle.Alloc`으로 고정한 `IntPtr userData`를 `static` `[AOT.MonoPInvokeCallback]` 스텁으로 디스패치하고 네이티브 `Drop` 트램펄린에서 해제.
- **Java 23 Panama FFM 및 Android JNI (`jvm/synop-java`, `jvm/synop-jni/native/synop_jni.c`)**: 해제 이후에 닫히는 `Arena.ofShared()` 내 `Linker.upcallStub`, 또는 `JavaVM*` + `NewGlobalRef` + `ExceptionCheck` + `DeleteGlobalRef`.

#### 장애 유형 및 구체적 조치

| 장애 유형 | 징후 메트릭 | 근본 원인 | SynOP 구체 조치 |
| :--- | :--- | :--- | :--- |
| **보상 해킹** | `reward_mean` 급등 대비 평가 붕괴; `approx_kl > 0.2` | 정책이 대리 보상의 허점을 악용 | `KlEstimator::K3`로 `kl_beta` 상향(`0.02 -> 0.08`); `CompositeReward`에서 검증 규칙과 RM 결합 |
| **KL 폭발** | `kl_loss` 스파이크; `clip_fraction > 0.3`; `grad_norm` z-점수 `> 4.5` | 과도한 학습률, 오래된 롤아웃, 과다한 `ppo_epochs` | 학습률 1/3 축소, `ppo_epochs=1`, `weight_sync_every=1`, `stop_on_critical=true` 설정 |
| **무분산 그룹** | `grpo/loss ≈ 0`, `grad_norm ≈ 0`, `reward_mean`이 `0` 또는 `1`에 고착 | $K$개 롤아웃 점수가 모두 동일 ($A_i = 0$) | `group_size` 확대(`4 -> 16`), 온도 상향(`0.7 -> 1.0`), 퇴화 그룹 재샘플링(DAPO) |
| **엔트로피 붕괴** | `entropy_bonus -> 0`; 반복적 템플릿 출력 | `clip_high`가 저확률 토큰을 억제하거나 `entropy_coef=0` | DAPO Clip-Higher(`clip_low=0.2`, `clip_high=0.28`), `DrGrpo` 전환, `entropy_coef=0.01` / `auto_alpha=true` 활성화 |
| **길이 / 난이도 편향** | 오답이 `max_tokens`까지 길어지거나 극단적으로 짧아짐 | 표준 GRPO의 $1/\sigma_g$가 극단 그룹을 과가중; 비정규화 DPO | `StandardGrpo -> DrGrpo` 전환; `DpoConfig` / `AudioLmDpoConfig`에서 `length_normalize=true` 설정 |
| **크리틱 / 가짜 스코어 지연** | `ppo/value_loss` 상승; `dmd/loss` 진동 또는 흐림 | 빠르게 이동하는 정책/생성기를 크리틱이 못 따라감 | `DmdConfig`/`SelfForcingConfig`의 `fake_score_steps_per_gen_step`(`2 -> 4`) 및 `fake_score_lr` 상향; `vf_coef` 상향 |
:::

C99 ABI 레이아웃, UE5/Unity 스레딩, 모바일 패키징은 [08 — 다중 언어 상호운용 및 게임/모바일 엔진](08-polyglot-interop-and-engines.md)을 참조합니다. 레이어별 Jacobian, 그래디언트, 노름 포렌식은 [06 — 심층 진단 스위트](06-deep-diagnostics-suite.md)에서 이어집니다.
