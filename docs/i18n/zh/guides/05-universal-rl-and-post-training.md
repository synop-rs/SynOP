# 05 — 通用强化学习与后训练（`synop-framework::rl`）

:::tldr
- **目标** | 在 6 种宿主语言下，基于同一套 Rust 数值核心运行全部 20 个 RL、偏好优化、蒸馏、扩散/视频/音频与控制训练器。
- **路径** | 实现 SPI 回调 -> 采样轨迹与奖励打分 -> 计算优势与 KL 守卫 -> 执行 `VerifiedGrads` 更新并同步权重。
- **保证** | 每个训练器均强制 `LogProbF32` 边界校验、`[-20, 20]` 对数比率裁剪、`NumericFirewall` 与编译期 `VerifiedGrads` 见证。
:::

## 1. 统一 RL 架构

Layer 6（`synop-framework::rl`）通过精简的服务提供者接口（SPI，`crates/synop-framework/src/rl/spi.rs`）将数值 RL 内核与模型运行时、仿真环境解耦。训练器统一掌管优势归一化、损失计算、`NumericFirewall` 与 `CallbackChain`；Rust、Python、TypeScript、C++20/UE5、C#/Unity 或 Java 23 宿主代码仅负责提供采样、奖励、策略前向/反向与权重同步。

```mermaid
flowchart TD
    subgraph Rollout["1. 采样与验证器 (6 种宿主语言)"]
        RB["RolloutBackend / Env<br/>提示分组与 VecEnv 步进"]
        RF["RewardFn / CompositeReward<br/>验证器与 DifferentiableReward"]
        PB["PolicyBackend / Generator<br/>log_probs、价值、潜变量"]
        RP["ReferencePolicy / Teacher<br/>冻结参考与 ScoreCriticBackend"]
    end

    subgraph Guard["2. 优势与 KL 守卫 (Rust 核心)"]
        FW["NumericFirewall<br/>LogProbF32 与 [-20, 20] 裁剪"]
        ADV["优势估计器<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda"]
        LOSS["纯损失内核<br/>Surrogate / DPO / OPD / DMD2 / SAC"]
    end

    subgraph Update["3. 经验证更新与遥测"]
        VG["VerifiedGrads::clip_and_verify<br/>单遍 NaN/Inf + L2 裁剪"]
        OPT["Optimizer::step_verified<br/>WeightSyncPort 热替换"]
        CB["DiagnosticsCallback<br/>Welford 尖峰与 HTML/JSON"]
    end

    RB & PB -->|"RolloutSample / log_probs"| FW
    RF -->|"RewardOutcome"| ADV
    RP -->|"ref / teacher / real_score"| LOSS
    FW --> ADV --> LOSS
    LOSS -->|"经验证梯度信号"| VG --> OPT
    LOSS -->|"TrainEvent::StepEnd"| CB
```

:::cards
@card [RLVR] 推理与策略梯度
`GrpoTrainer`（GRPO、Dr.GRPO、DAPO、RLOO）、`PpoTrainer`（GAE 演员-评论家）、`SftTrainer` 与 `RewardTrainer`。可验证数学/代码/工具奖励且无需 Critic 网络时首选 `GrpoTrainer`。

@card [OFFLINE] 偏好优化
`DpoTrainer` 驱动 6 种目标：`Sigmoid` DPO、`Ipo`、`Cdpo`、`SimPo`、`Kto`（非成对）与 `Orpo`。当显存无法容纳冻结参考模型时选用 `SimPO` 或 `ORPO`。

@card [DISTILL] 同策略与分数蒸馏
`OpdTrainer`（OPD / GKD / 混合 OPD+RLVR）、`DmdTrainer`（DMD / DMD2）与 `ScmTrainer`（`sCM` / TrigFlow）。消除暴露偏差，并将 50 步生成器压缩为 1–4 步。

@card [MULTIMODAL] 扩散、视频与音频 LM
`FlowGrpoTrainer`、`DiffusionDpoTrainer`、`ReflTrainer`、`VideoGrpoTrainer`、`SelfForcingVideoTrainer`、`AudioLmGrpoTrainer`、`AudioLmDpoTrainer` 与 `AudioLmOpdTrainer`。支持 5D `[B, T, C, H, W]` 潜变量、KV 缓存因果块与分层 RVQ 码本。

@card [CONTROL] 机器人与世界模型
`EnvPpoTrainer`（`SyncVecEnv`）、`SacTrainer`（双 Q + 自动 $\alpha$）、`DqnTrainer`（Double-DQN + Huber）与 `DreamerTrainer`（带 `symlog`/`symexp` 价值头的 RSSM 潜空间想象）。
:::

## 2. RLVR 后训练步执行顺序

单次 `GrpoTrainer::step` 严格按序执行轨迹生成、宿主奖励打分、Rust 优势/KL 计算以及经验证参数更新。

```mermaid
sequenceDiagram
    autonumber
    participant Policy as PolicyBackend
    participant Sampler as RolloutBackend
    participant Reward as RewardCallback
    participant Core as 优势与 KL 核心
    participant Grads as VerifiedGrads
    participant Opt as 优化器与同步

    Policy->>Sampler: generate(prompts, group_size=K)
    Sampler-->>Core: RolloutSample[K] (old_log_probs, token_ids)
    Sampler->>Reward: 经 6 语言 SPI 调用 score(samples)
    Reward-->>Core: RewardOutcome[K]
    Policy->>Core: compute_log_probs + ref_log_probs
    Core->>Grads: 裁剪代理目标 + K3 KL grad_signals
    Grads->>Opt: clip_and_verify -> step_verified
    Opt-->>Sampler: WeightSyncPort::sync_weights(gen)
```

:::steps
#### 1. 采样一组轨迹
`RolloutBackend::generate(prompts, group_size)` 为每条提示生成 $K$ 条轨迹（`RolloutSample`），附带行为策略 `old_log_probs` 与可选缓存的 `ref_log_probs`。如需 DAPO 动态采样，可在采样后端内过滤并重采零方差组（$\sigma_g \approx 0$）。

#### 2. 通过 6 语言奖励回调打分
`RewardFn` 或加权 `CompositeReward` 跨 Rust、Python、TypeScript、C++20、C# 或 Java 使用数学/代码验证器、神经奖励模型、CLIP/PickScore 或 ASR WER 对每条轨迹打分，返回 `RewardOutcome` 标量与分项明细。

#### 3. 计算归一化优势与 KL 守卫
`NumericFirewall` 在入口校验 `LogProbF32`（有限且 $v \le 0.0$），并在求指数前将对数比率裁剪至 `[-20.0, 20.0]`。组内优势（`StandardGrpo`、`DrGrpo` 或 `Rloo`）与非对称裁剪（`clip_low`、`clip_high`）及 Schulman `KlEstimator::K3` 组合。

#### 4. 执行经验证梯度步并同步权重
在 `PolicyBackend::apply_step` 内部，`VerifiedGrads::clip_and_verify` 单遍完成 `NaN`/`Inf` 校验与全局 $L_2$ 范数裁剪，签发供 `Optimizer::step_verified` 消费的编译期见证。每隔 `weight_sync_every` 步，`snapshot_params` 将新权重推送至 `WeightSyncPort`。
:::

## 3. 算法对比与核心目标

:::compare
@col a GRPO / Dr.GRPO / RLOO（在线 RLVR）
- 每条提示实时生成同策略轨迹组（$K = 4\text{–}16$），省去 Critic 网络。
- 支持 DAPO **Clip-Higher**（`clip_low=0.2`、`clip_high=0.28`）、`kl_beta=0.0..0.04` 与 `KlEstimator::K3`。
- 长推理链场景使用 `DrGrpo`，消除 $1/\sigma_g$ 难度偏差与长度偏差。

@col b DPO / SimPO / ORPO（离线偏好优化）
- 直接在静态 `(chosen, rejected)` 成对数据或非成对 `KTO` 二元日志（`step_kto`）上训练，无需采样引擎。
- `IPO` 与 `cDPO` 对含噪人工偏好标签更具抗过拟合能力。
- `SimPO`（`beta=2.0..2.5`、`gamma=0.5..1.5`、`length_normalize=true`）与 `ORPO` 无需参考模型。
:::

### GRPO / Dr.GRPO / RLOO 裁剪代理目标

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

其中 $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$，非负 Schulman `KlEstimator::K3` 为 $e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$。

- **`StandardGrpo`（默认）**：$A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$（$\epsilon = 10^{-6}$），按提示尺度不变。
- **`DrGrpo`**（`GrpoGroupNormalizer::dr_grpo()`）：$A_i = r_i - \mu_g$，消除 $1/\sigma_g$ 离群放权与长度偏差。
- **`Rloo`**（`RlooEstimator`）：$A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$，无偏留一基线。

### DPO 与无参考模型 SimPO

$$\mathcal{L}_{\text{DPO}}(\theta) = -\log\sigma\!\big(\beta(\Delta_\theta - \Delta_{\text{ref}})\big), \qquad \Delta = \log\pi(y^+) - \log\pi(y^-)$$

$$\mathcal{L}_{\text{SimPO}}(\theta) = -\log\sigma\!\left(\beta\!\left(\frac{1}{|y^+|}\log\pi_\theta(y^+) - \frac{1}{|y^-|}\log\pi_\theta(y^-)\right) - \gamma\right)$$

### 同策略蒸馏（`OpdTrainer` / 混合 OPD+RLVR）

`OpdTrainer` 由学生模型生成轨迹，仅向冻结 `TeacherPolicy` 查询采样 token 的标量对数概率 $\ell_t$（跨 RPC 零全词表 logits 传输）。默认 `ReverseKl` 采用 K3 估计 $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$；挂载 `with_reward_fn` 且 `rl_weight > 0.0` 时，在裁剪 PPO 代理目标内构造混合逐 token 优势：

$$A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$$

## 4. 可运行示例（全部 6 种语言）

每种绑定均执行相同的 Rust 训练步，同时强制宿主侧内存安全与错误转换（`PyO3` GIL + `PyErr`、Node-API v9 `EnvScope` + `using`、C99 `PanicFirewall` + C++20 `Expected<T>`、Unity IL2CPP `GCHandle` + `[AOT.MonoPInvokeCallback]`、Java 23 `Arena.ofShared()` + `Linker.upcallStub`，以及 Android JNI `NewGlobalRef`）。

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

## 5. 深度参考

:::details 完整 20 个实时 RL 训练器矩阵（7 大模态家族）
每个训练器均包装 `TrainConfig`（`learning_rate`、`max_grad_norm`、`weight_sync_every`、`seed`），并向 `CallbackChain` 发送 `TrainEvent::StepEnd`。

| # | 家族 | 训练器 | 配置结构体 | 关键默认值与模式 | 指标前缀 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | LLM / RLVR | `GrpoTrainer` | `GrpoConfig` | `group_size=4`, `ppo_epochs=1`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `kl_estimator=K3`, `StandardGrpo`/`DrGrpo`/`Rloo` | `grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 2 | LLM / RLVR | `PpoTrainer` | `PpoConfig` | `GaeEstimator`: `ppo_epochs=2`, `gamma=1.0`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`, `kl_coef=0.05` | `ppo/*` (`loss`, `policy_loss`, `value_loss`, `approx_kl`) |
| 3 | LLM / RLVR | `DpoTrainer` | `DpoConfig` | `beta=0.1`, `length_normalize=false`; 6 种变体：`Sigmoid`, `Ipo`, `Cdpo`, `SimPo`, `Kto` (`step_kto`), `Orpo` | `dpo/*`, `orpo/*`, `kto/*` (`loss`, `margin`, `accuracy`) |
| 4 | LLM / RLVR | `SftTrainer` | `SftConfig` | `completion_only=true`（`sft_masked_ce_loss`，`loss_mask=false` 将提示词梯度清零） | `sft/*` (`loss`, `perplexity`) |
| 5 | LLM / RLVR | `RewardTrainer` | `RewardConfig` | `margin=0.0`，Bradley-Terry $-\log\sigma(r(y^+) - r(y^-) - m)$ | `rm/*` (`loss`, `accuracy`, `margin`) |
| 6 | 蒸馏 | `OpdTrainer` | `OpdConfig` | `group_size=2`, `distill_weight=1.0`, `rl_weight=0.0`, `clip_range=0.2`; `ReverseKl`, `ForwardKl`, `GeneralizedJsd{beta}`, `SkewKl{alpha}` | `opd/*` (`loss`, `distill_loss`, `mean_log_ratio`) |
| 7 | 蒸馏 | `DmdTrainer` | `DmdConfig` | `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `normalize_dmd_grad=true`, `gan_weight=0.0`, `regression_anchor_weight=0.0` | `dmd/*` (`loss`, `fake_score_loss`, `gan_loss`) |
| 8 | 蒸馏 | `ScmTrainer` | `ScmConfig` | TrigFlow $x_t = \cos(\frac{\pi}{2}t)x_0 + \sin(\frac{\pi}{2}t)\epsilon$，Pseudo-Huber `huber_c=0.05`，`tangent_warmup_steps=10` | `scm/*` (`loss`, `warmup_scale`) |
| 9 | 扩散 / 流 | `FlowGrpoTrainer` | `FlowGrpoConfig` | 5D `[B,T,C,H,W]` SDE 对数概率（`ddpo_flow_grpo_loss`）：`group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `video_early_step_boost=1.0` | `flow_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 10 | 扩散 / 流 | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | 去噪误差相对参考模型间隔；`beta=100.0`（像素/潜空间 MSE 取 `500..5000`；速度目标取 `1..10`） | `diffusion_dpo/*` (`loss`, `margin`, `accuracy`) |
| 11 | 扩散 / 流 | `ReflTrainer` | `ReflConfig` | 经 `DRaFT-K` 直接传播 $-\text{reward\_scale}\cdot\nabla_x R(x_0)$：`reward_scale=1.0`, `anchor_weight=0.1`, `trunc_backprop_steps=1` | `refl/*` (`loss`, `reward_mean`, `anchor_loss`) |
| 12 | 原生视频 | `VideoGrpoTrainer` | `VideoGrpoConfig` | `group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `temporal_smoothness_penalty=0.1`, `flicker_penalty=0.2`, `early_chunk_weight=1.25` | `video_grpo/*` (`loss`, `reward_mean`, `temporal_penalty`) |
| 13 | 原生视频 | `SelfForcingVideoTrainer` | `SelfForcingConfig` | 学生 KV 缓存因果块（`SelfForcingVideoItem`）+ DMD2：`fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `boundary_continuity_weight=0.1`, `grad_horizon_chunks=None` | `self_forcing/*` (`loss`, `fake_score_loss`, `continuity_loss`) |
| 14 | 音频 LM | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `rvq_multi_codebook_grpo_loss` + `audio_text_alignment_loss`：`text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `alignment_penalty_weight=0.05`, `[1.0, 8.0]` 帧/token | `audio_grpo/*` (`loss`, `reward_mean`, `alignment_penalty`) |
| 15 | 音频 LM | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `beta=0.1`, `loss_kind=Sigmoid`/`Ipo`/`Cdpo`/`SimPo`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `length_normalize=true` | `audio_dpo/*` (`loss`, `margin`, `accuracy`) |
| 16 | 音频 LM | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `group_size=2`, `mode=SpeechToSpeech` 或 `TextTeacherToAudioStudent`, `divergence=ReverseKl`, `acoustic_anchor_weight=0.2` | `audio_opd/*` (`loss`, `distill_loss`, `acoustic_anchor_kl`) |
| 17 | 控制 / 机器人 | `EnvPpoTrainer` | `EnvPpoConfig` | `SyncVecEnv` + `ControlActorCritic`：`rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01` | `env_ppo/*` (`loss`, `policy_loss`, `value_loss`, `entropy`) |
| 18 | 控制 / 机器人 | `SacTrainer` | `SacConfig` | 双 Q + Polyak + `ReplayBuffer`：`gamma=0.99`, `tau=0.005`, `batch_size=32`, `learning_starts=32`, `initial_alpha=0.2`, `auto_alpha=true`, `target_entropy=-1.0`, `alpha_lr=3e-4` | `sac/*` (`critic_loss`, `actor_loss`, `alpha`, `alpha_loss`) |
| 19 | 控制 / 机器人 | `DqnTrainer` | `DqnConfig` | Double-DQN（`double_dqn_huber_loss`）：`gamma=0.99`, `batch_size=32`, `learning_starts=32`, `target_update_every=10`, `target_tau=1.0`, `huber_delta=1.0`, `eps=1.0->0.05`（500 步） | `dqn/*` (`loss`, `epsilon`, `mean_q`) |
| 20 | 世界模型 | `DreamerTrainer` | `DreamerConfig` | RSSM（`world_dynamics_kl_loss` 自由比特）+ `dreamer_lambda_returns` + `symlog`/`symexp`：`world_model_lr=3e-4`, `batch_size=16`, `learning_starts=16`, `imagination_horizon=8`, `gamma=0.99`, `lambda=0.95` | `dreamer/*` (`total_loss`, `world_model_loss`, `dynamics_kl`, `actor_loss`, `critic_loss`) |

#### `DpoTrainer` 六种偏好目标（`PreferenceAlgorithm` / `DpoLossKind`）

| 算法 | 配置变体 | 数学目标 | 需要参考模型？ |
| :--- | :--- | :--- | :--- |
| **DPO** | `Dpo(DpoLossKind::Sigmoid)` | $-\log\sigma(\beta(\Delta_\theta - \Delta_{\text{ref}}))$ | 是 |
| **IPO** | `Dpo(DpoLossKind::Ipo)` | $((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta})^2$ | 是 |
| **cDPO** | `Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$ | 是 |
| **SimPO** | `Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma(\beta(\frac{1}{\lvert y^+ \rvert}\log\pi(y^+) - \frac{1}{\lvert y^- \rvert}\log\pi(y^-)) - \gamma)$ | **否** |
| **KTO** | `Kto { desirable_weight, undesirable_weight }` | 基于非成对二元反馈的前景理论损失（`step_kto`） | 是 |
| **ORPO** | `Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda\log\sigma(\log(\text{odds}_\theta(y^+) / \text{odds}_\theta(y^-)))$ | **否** |

#### 特定模态核心方程

- **DMD / DMD2 分数匹配（`DmdTrainer`）**：
  $$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$
- **Diffusion-DPO（`DiffusionDpoTrainer`）**：
  $$\mathcal{L} = -\log\sigma\!\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$$
- **视频时序一致性（`VideoGrpoTrainer`）**：
  $$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$
- **DreamerV3 想象 $\lambda$-回报（`DreamerTrainer`）**：
  $$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big), \qquad \mathrm{symlog}(x) = \mathrm{sign}(x)\ln(|x| + 1)$$

#### SPI Trait 契约（`crates/synop-framework/src/rl/spi.rs`）

| SPI Trait | 核心方法 | 生产实现 |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`、`compute_values`、`apply_step`、`weight_generation`、`snapshot_params` | SynOP 原生模型、PyTorch/FSDP 桥接、LoRA 适配器 |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`、远端 vLLM/SGLang 集群、扩散/流采样器 |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>` | 数学/代码验证器、神经 RM、CLIP/PickScore、ASR WER、RPC |
| `ReferencePolicy` / `TeacherPolicy` | 冻结 `ref_log_probs` 或 `teacher_log_probs`（`CachedRefPolicy`） | 基座权重、禁用 LoRA 前向、更大教师服务 |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`、NCCL 广播、HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | 少步潜变量生成器 + 冻结真实分数与在线伪分数 Critic | 面向 DMD2、sCM、Self-Forcing 的 DiT / UNet / 因果视频 DiT |
| `DifferentiableReward` | 潜空间/像素空间的标量奖励与 $\nabla_x R(x)$ | 可微美学、PickScore 或物理奖励头（`ReflTrainer`） |
| `Env` / `VecEnv` / `SyncVecEnv` | 终止/截断时自动重置的 `reset` / `step` | Gymnasium、MuJoCo、IsaacLab、Unity ML-Agents、UE5、Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | 演员-评论家、双 Q、Q 网络与 RSSM 想象后端 | 连续/离散机器人策略与潜空间世界模型 |

#### 场景到训练器选型矩阵

| 场景 / 模态 | 训练器 | 首要调优旋钮 |
| :--- | :--- | :--- |
| 带可验证奖励的 LLM 数学 / 代码 / 工具调用 | `GrpoTrainer`（`DrGrpo` + Clip-Higher） | `group_size=8..16`、`clip_high=0.28`、`kl_beta=0.0..0.01` |
| 带学习型神经 RM 与稠密信用分配的 LLM RLHF | `PpoTrainer` | `gamma=1.0`、`kl_coef=0.05`、先预热 Critic（`vf_coef=0.5..1.0`） |
| 离线偏好对（含噪 vs 低显存） | `DpoTrainer`（`IPO` / `SimPO`） | 含噪对选 `IPO`；省参考模型选 `SimPO`（`length_normalize=true`） |
| 非成对点赞 / 点踩日志 | `DpoTrainer`（`Kto`、`step_kto`） | 调节 `desirable_weight` / `undesirable_weight` |
| 将 70B 教师蒸馏至 7B 学生 | `OpdTrainer`（`ReverseKl` / `GeneralizedJsd`） | 设 `rl_weight > 0` 启用混合 OPD+RLVR |
| 将 50 步 DiT/Flow 压缩至 1–4 步 | `DmdTrainer` 或 `ScmTrainer` | 追求最锐利 1–4 步保真度选 `DmdTrainer`（`fake_score_steps_per_gen_step=3..5`） |
| 不可微奖励的图像/视频流 RL | `FlowGrpoTrainer` / `VideoGrpoTrainer` | `video_early_step_boost=1.2..1.5`；调优 `flicker_penalty` |
| 可微美学/物理奖励的扩散微调 | `ReflTrainer` | `trunc_backprop_steps=1..4`、`anchor_weight=0.1` |
| 无暴露偏差漂移的流式因果视频 | `SelfForcingVideoTrainer` | 为分钟级视频设置 `grad_horizon_chunks` |
| 语音 Codec-LM RL 或跨模态文本蒸馏 | `AudioLmGrpoTrainer` / `AudioLmOpdTrainer` | 调优 `codebook_weights` 与 `TextTeacherToAudioStudent`（`acoustic_anchor_weight=0.2`） |
| 高速并行物理 vs 高成本连续机器人控制 | `EnvPpoTrainer` / `SacTrainer` / `DreamerTrainer` | 千级并行环境用 `EnvPpoTrainer`；连续控制用 `SacTrainer`（`target_entropy=-dim(A)`）；高样本效率用 `DreamerTrainer`（`imagination_horizon=8..15`） |
:::

:::details 稳定性守卫与故障排查
#### 三层数值防线
1. **领域类型化输入与 `NumericFirewall`**：`LogProbF32::try_new(v)` 在入口拒绝正值或非有限对数概率。每个损失内核均对输入、输出与 `MetricMap` 标量执行 `ensure_finite_f32`/`ensure_finite_f64`，并将对数比率裁剪在 `[-20.0, 20.0]`。
2. **编译期 `VerifiedGrads` 见证**：`VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)` 单遍完成有限性校验与全局 $L_2$ 裁剪；`Optimizer::step_verified` 拒绝任何未经校验的梯度缓冲区。
3. **实时 `DiagnosticsCallback`**：对 `loss` 与 `grad_norm` 维护 4 阶 `OnlineWelfordState`，立即标记非有限指标，并在 `stop_on_critical=true` 时优雅停机（`CallbackAction::StopTraining`）。

#### 多语言回调桥接架构
- **Rust**：`synop-framework::rl::spi` 中零开销 `Arc<dyn Trait>`（`Send + Sync`）。
- **Python（`src/python/rl_trainers.rs`）**：`Py<PyAny>` 适配器经 `Python::with_gil` 获取 GIL、校验形状，并将 `PyErr` 经 `FrameworkError::ExternalServiceError` 透传回传。
- **TypeScript（`crates/synop-node/src/rl_trainers.rs`）**：`napi_create_reference` + `owner_thread: ThreadId` + RAII `EnvScope` + `Symbol.dispose`（`using`）。
- **C99 / C++20（`crates/synop-ffi/src/rl_trainers.rs`、`cpp/include/synop/rl_trainers.hpp`）**：`extern "C"` 函数指针 + `void* user_data` + `SynopRlDropFn`，由 `PanicFirewall` 包裹并返回 `synop::Expected<T>`。
- **C# / Unity IL2CPP（`csharp/src/SynOP/Rl/RlTrainers.cs`）**：将 `GCHandle.Alloc` 固定为 `IntPtr userData`，经 `static` `[AOT.MonoPInvokeCallback]` 桩函数分发，并在原生 `Drop` 跳板中释放。
- **Java 23 Panama FFM 与 Android JNI（`jvm/synop-java`、`jvm/synop-jni/native/synop_jni.c`）**：在 `Arena.ofShared()` 中固定 `Linker.upcallStub`（仅在释放后关闭），或使用 `JavaVM*` + `NewGlobalRef` + `ExceptionCheck` + `DeleteGlobalRef`。

#### 故障模式与具体修复

| 故障模式 | 典型指标信号 | 根因 | SynOP 对应修复 |
| :--- | :--- | :--- | :--- |
| **奖励黑客（Reward Hacking）** | `reward_mean` 飙升而评测崩塌；`approx_kl > 0.2` | 策略钻代理奖励漏洞 | 使用 `KlEstimator::K3` 调高 `kl_beta`（`0.02 -> 0.08`）；在 `CompositeReward` 中组合可验证规则与 RM |
| **KL 爆炸** | `kl_loss` 骤升；`clip_fraction > 0.3`；`grad_norm` z-score `> 4.5` | 学习率过高、旧采样过期或 `ppo_epochs` 过多 | 学习率降至 1/3，设 `ppo_epochs=1`、`weight_sync_every=1`、`stop_on_critical=true` |
| **零方差组** | `grpo/loss ≈ 0`、`grad_norm ≈ 0`、`reward_mean` 卡死在 `0` 或 `1` | 同组 $K$ 条轨迹得分完全相同（$A_i = 0$） | 增大 `group_size`（`4 -> 16`）、提高温度（`0.7 -> 1.0`）、重采退化组（DAPO） |
| **熵坍塌** | `entropy_bonus -> 0`；输出陷入重复模板 | `clip_high` 压制低概率 token 或 `entropy_coef=0` | 启用 DAPO Clip-Higher（`clip_low=0.2`、`clip_high=0.28`）、切换 `DrGrpo`、开启 `entropy_coef=0.01` / `auto_alpha=true` |
| **长度 / 难度偏差** | 错误回答撞满 `max_tokens` 或缩水成极短残句 | 标准 GRPO 的 $1/\sigma_g$ 放大极端组；DPO 未做长度归一化 | 从 `StandardGrpo` 切换至 `DrGrpo`；在 `DpoConfig` / `AudioLmDpoConfig` 中开启 `length_normalize=true` |
| **Critic / 伪分数滞后** | `ppo/value_loss` 持续攀升；`dmd/loss` 震荡或画面模糊 | Critic 落后于快速变化的策略/生成器 | 在 `DmdConfig`/`SelfForcingConfig` 中提高 `fake_score_steps_per_gen_step`（`2 -> 4`）与 `fake_score_lr`；调高 `vf_coef` |
:::

如需了解 C99 ABI 内存布局、UE5/Unity 线程模型与移动端打包，请查阅 [08 — 多语言互操作与游戏/移动端引擎](08-polyglot-interop-and-engines.md)。如需层级 Jacobian、梯度与范数取证，请继续阅读 [06 — 深度诊断套件](06-deep-diagnostics-suite.md)。
