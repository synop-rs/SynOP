# 05 — 通用强化学习与后训练（`synop-framework::rl`）

第 6 层（`synop-framework::rl`）将 **LLM 后训练与 RLVR、在线策略与分布匹配蒸馏、图像/视频扩散与流匹配 RL、视频原生自回归 RL、多码本音频语言模型 RL、经典控制/机器人 RL 以及基于模型的世界模型 RL** 统一整合为 **7 大训练器家族与 20 个实时回调桥接训练器**，并在全部 **6 种语言**（Rust、Python、TypeScript、C99/C++20/UE5、C#/Unity IL2CPP 以及 Java 23 Panama FFM / Android JNI）间实现 100% 能力对等。

---

## 1. 架构总览：为什么解耦的 SPI 回调可以处处运行

大多数强化学习框架都将损失数学强耦合到单一模型运行时、采样引擎或仿真器上。一旦你需要从文本 LLM 转向修正流（Rectified Flow）视频模型、多码本语音编解码模型，或是 Unity/UE5 物理循环，就不得不重写整套训练栈。

SynOP 通过一套精炼的**服务提供者接口（SPI，`crates/synop-framework/src/rl/spi.rs`）**将第 6 层清晰解耦：

```mermaid
flowchart LR
    subgraph Host["宿主运行时 (Rust / Python / TS / C++ / C# / Java)"]
        RB["RolloutBackend / Env / VecEnv"]
        PB["PolicyBackend / GeneratorBackend / WorldModelBackend"]
        RF["RewardFn / CompositeReward / DifferentiableReward"]
        RP["ReferencePolicy / TeacherPolicy / ScoreCriticBackend"]
        WS["WeightSyncPort"]
    end

    subgraph Core["SynOP Layer 6 Rust 核心 (NumericFirewall + 损失内核)"]
        ADV["优势估计器<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda-Returns"]
        LOSS["纯函数式损失内核<br/>Clipped Surrogate / DPO 家族 / OPD / DMD2 / sCM / SAC / DDQN"]
        CB["CallbackChain<br/>DiagnosticsCallback / CheckpointPort"]
    end

    RB -->|"RolloutSample / EnvStep"| Core
    RF -->|"RewardOutcome"| ADV
    PB -->|"log_probs / values / latents"| LOSS
    RP -->|"ref_log_probs / teacher / real_score"| LOSS
    LOSS -->|"经校验梯度信号"| PB
    PB -->|"snapshot_params"| WS
    Core --> CB
```

每个训练器都全权负责**流程编排、优势归一化、数值护栏（`NumericFirewall`）、KL/偏好/蒸馏数学计算、指标聚合与生命周期回调**，而将模型专属的前向/反向传播与环境步进委托给可插拔的 trait：

| SPI Trait | 核心职责 | 典型生产实现 |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`、`compute_values`、`apply_step`、`weight_generation`、`snapshot_params` | SynOP 原生模型、PyTorch/FSDP 桥接、LoRA 适配器 |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`、远端 vLLM/SGLang 集群、扩散/流采样器 |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>`（加权组合 + 分项明细） | 数学/代码验证器、神经奖励模型、CLIP/PickScore、ASR WER、远端 RPC |
| `ReferencePolicy` / `TeacherPolicy` | 冻结的 `ref_log_probs` 或 `teacher_log_probs`（支持 `CachedRefPolicy`） | 基础权重、关闭 LoRA 的前向传播、更大规模的教师服务 |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`、NCCL 广播、HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | 少步潜空间生成器 + 冻结真实分数网络与在线伪分数评论家 | 用于 DMD2、sCM、Self-Forcing 的 DiT / UNet / 因果视频 DiT |
| `DifferentiableReward` | 直接在潜空间/像素空间返回标量奖励**及** $\nabla_x R(x)$ | 可微美学评分、PickScore 或物理奖励头（ReFL） |
| `Env` / `VecEnv` / `SyncVecEnv` | `reset` / `step`，在回合终止或截断时自动重置 | Gymnasium、MuJoCo、IsaacLab、Unity ML-Agents、UE5、Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | 专用 Actor-Critic、Q 网络与 RSSM 潜空间想象后端 | 连续/离散机器人策略与潜空间世界模型 |

由于每个损失内核均在经校验的 `f32`/`f64` 对数概率、潜变量与标量信号上运行，**无论你的策略驻留在 PyTorch、C++20/UE5、Unity IL2CPP、Node.js 还是 Java 23 中，底层执行的都是完全一致的 Rust 数值引擎**。

---

## 2. 全景导览：全部 7 大训练器家族与 20 个实时训练器

每个训练器都封装了共享的 `TrainConfig`（`learning_rate`、`max_grad_norm`、`weight_sync_every`、`seed`），并向其 `CallbackChain` 发送 `TrainEvent::StepEnd` 事件。

### 速查目录（全部 20 个训练器）

| 编号 | 家族 | 训练器 | 配置结构体 | 主要指标前缀 |
| :-: | :--- | :--- | :--- | :--- |
| 1 | LLM / RLVR | `GrpoTrainer` | `GrpoConfig` | `grpo/*`（`loss`、`reward_mean`、`kl`、`clip_fraction`） |
| 2 | LLM / RLVR | `PpoTrainer` | `PpoConfig` | `ppo/*`（`loss`、`policy_loss`、`value_loss`、`approx_kl`） |
| 3 | LLM / RLVR | `DpoTrainer` | `DpoConfig` | `dpo/*`、`orpo/*`、`kto/*`（`loss`、`margin`、`accuracy`） |
| 4 | LLM / RLVR | `SftTrainer` | `SftConfig` | `sft/*`（`loss`、`perplexity`） |
| 5 | LLM / RLVR | `RewardTrainer` | `RewardConfig` | `rm/*`（`loss`、`accuracy`、`margin`） |
| 6 | 蒸馏 | `OpdTrainer` | `OpdConfig` | `opd/*`（`loss`、`distill_loss`、`mean_log_ratio`） |
| 7 | 蒸馏 | `DmdTrainer` | `DmdConfig` | `dmd/*`（`loss`、`fake_score_loss`、`gan_loss`） |
| 8 | 蒸馏 | `ScmTrainer` | `ScmConfig` | `scm/*`（`loss`、`warmup_scale`） |
| 9 | 扩散 / 流匹配 | `FlowGrpoTrainer` | `FlowGrpoConfig` | `flow_grpo/*`（`loss`、`reward_mean`、`kl`、`clip_fraction`） |
| 10 | 扩散 / 流匹配 | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | `diffusion_dpo/*`（`loss`、`margin`、`accuracy`） |
| 11 | 扩散 / 流匹配 | `ReflTrainer` | `ReflConfig` | `refl/*`（`loss`、`reward_mean`、`anchor_loss`） |
| 12 | 视频原生 | `VideoGrpoTrainer` | `VideoGrpoConfig` | `video_grpo/*`（`loss`、`reward_mean`、`temporal_penalty`） |
| 13 | 视频原生 | `SelfForcingVideoTrainer` | `SelfForcingConfig` | `self_forcing/*`（`loss`、`fake_score_loss`、`continuity_loss`） |
| 14 | 音频语言模型 | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `audio_grpo/*`（`loss`、`reward_mean`、`alignment_penalty`） |
| 15 | 音频语言模型 | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `audio_dpo/*`（`loss`、`margin`、`accuracy`） |
| 16 | 音频语言模型 | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `audio_opd/*`（`loss`、`distill_loss`、`acoustic_anchor_kl`） |
| 17 | 控制 / 机器人 | `EnvPpoTrainer` | `EnvPpoConfig` | `env_ppo/*`（`loss`、`policy_loss`、`value_loss`、`entropy`） |
| 18 | 控制 / 机器人 | `SacTrainer` | `SacConfig` | `sac/*`（`critic_loss`、`actor_loss`、`alpha`、`alpha_loss`） |
| 19 | 控制 / 机器人 | `DqnTrainer` | `DqnConfig` | `dqn/*`（`loss`、`epsilon`、`mean_q`） |
| 20 | 世界模型 | `DreamerTrainer` | `DreamerConfig` | `dreamer/*`（`total_loss`、`world_model_loss`、`dynamics_kl`、`actor_loss`、`critic_loss`） |

### 家族 A — LLM 与多模态后训练 / RLVR（`rl::trainers::llm` — 5 个训练器）

#### 1. `GrpoTrainer` — GRPO、Dr.GRPO、DAPO 与 RLOO
组相对可验证奖励强化学习（GRPO）通过对每条提示词 $x$ 采样 $K = \text{group\_size}$ 条回答 $\{y_1, \dots, y_K\}$ 并经由 `GrpoAdvantageKind` 计算组内优势，彻底省去了显存开销庞大的评论家网络：

- **`StandardGrpo`（默认）**：$A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$，其中 $\epsilon = 10^{-6}$。按提示词归一化奖励尺度，使训练对奖励幅值不敏感。
- **`DrGrpo`**：$A_i = r_i - \mu_g$（`GrpoGroupNormalizer::dr_grpo()`）。消除了过度放大极易/极难样本权重的 $1/\sigma_g$ 难度偏差，并抑制长推理链上的长度偏差。
- **`Rloo`**：$A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$（`RlooEstimator`）。无偏留一法 REINFORCE 基线，方差低于单样本基线。
- **DAPO 配方**：配置非对称 **Clip-Higher**（`clip_low = 0.2`，`clip_high = 0.28`），关闭或降低 KL（`kl_beta = 0.0`），并在 `RolloutBackend` 中过滤零方差组（$\sigma_g \approx 0$，即动态采样），使稀有探索 token 得以增长而不被过早裁剪。

带 Schulman KL（`KlEstimator::K1`、`K2`，或非负低方差 `K3` $= e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$）的逐 token 裁剪代理目标为：

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

其中 $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$。

- **默认值（`GrpoConfig`）**：`group_size=4`、`ppo_epochs=1`、`clip_low=0.2`、`clip_high=0.2`、`kl_beta=0.04`、`kl_estimator=KlEstimator::K3`、`advantage_kind=StandardGrpo`。
- **调优建议**：可验证数学/代码任务建议从 `group_size=8..16` 起步；若推理轨迹长度坍缩或过早停滞，切换至 `DrGrpo` + `clip_high=0.28` + `kl_beta=0.0..0.01`。

#### 2. `PpoTrainer` — 带 GAE 的 Token 级 Actor-Critic PPO
利用学习型价值头（`PolicyBackend::compute_values`）与 `GaeEstimator`（$\delta_t = r_t + \gamma V(s_{t+1})(1 - d_t) - V(s_t)$，$A_t^{\text{GAE}} = \sum_{l \ge 0}(\gamma\lambda)^l \delta_{t+l}$）提供稠密的 token 级信用分配。

- **默认值（`PpoConfig`）**：`ppo_epochs=2`、`gamma=1.0`、`gae_lambda=0.95`、`clip_range=0.2`、`vf_coef=0.5`、`entropy_coef=0.01`、`kl_coef=0.05`、`kl_estimator=K3`。
- **调优建议**：对于回合制 LLM 生成使用 `gamma=1.0`；若奖励尺度发生突变，先以 `vf_coef=0.5..1.0` 预热评论家 10–20 步后再提高策略学习率。

#### 3. `DpoTrainer` — 统一偏好优化（DPO、IPO、cDPO、SimPO、KTO、ORPO）
单个训练器通过 `PreferenceAlgorithm` 与 `DpoLossKind` 驱动六种偏好优化目标：

| 算法 | 配置变体 | 数学目标 | 是否需要参考模型？ |
| :--- | :--- | :--- | :--- |
| **DPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Sigmoid)` | $-\log \sigma(\beta (\Delta_\theta - \Delta_{\text{ref}}))$，其中 $\Delta = \log\pi(y^+) - \log\pi(y^-)$ | 是 |
| **IPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Ipo)` | $\big((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta}\big)^2$（防止对确定性样本对过拟合） | 是 |
| **cDPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$（抗噪声标签） | 是 |
| **SimPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma\big(\beta(\frac{1}{|y^+|}\log\pi(y^+) - \frac{1}{|y^-|}\log\pi(y^-)) - \gamma\big)$ | **否** |
| **KTO** | `PreferenceAlgorithm::Kto { desirable_weight, undesirable_weight }` | 面向**非成对**二元反馈的 Kahneman-Tversky 前景理论损失（`step_kto`） | 是 |
| **ORPO** | `PreferenceAlgorithm::Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda \log\sigma\big(\log\frac{\text{odds}_\theta(y^+)}{\text{odds}_\theta(y^-)}\big)$ | **否** |

- **默认值（`DpoConfig`）**：`beta=0.1`、`algorithm=Dpo(Sigmoid)`、`length_normalize=false`（SimPO 与 ORPO 请设为 `length_normalize=true`）。
- **调优建议**：在含噪人工偏好标签上优先选用 `IPO` 或 `cDPO(0.1)`；当显存无法容纳参考模型时，选用 `SimPO`（`beta=2.0..2.5`、`gamma=0.5..1.5`、`length_normalize=true`）。

#### 4. `SftTrainer` 与 5. `RewardTrainer`
- **`SftTrainer`**：带提示词掩码的交叉熵（`sft_masked_ce_loss`），`loss_mask=false` 会将提示词部分的梯度置零（`SftConfig { completion_only: true }`）。记录 `sft/loss` 与 `sft/perplexity`。
- **`RewardTrainer`**：成对 Bradley-Terry 边际排序损失（`bradley_terry_reward_loss`），$\mathcal{L}_{\text{RM}} = -\log\sigma(r(y^+) - r(y^-) - m)$，配置为 `RewardConfig { margin: 0.0 }`。记录 `rm/loss` 与 `rm/accuracy`。

---

### 家族 B — 在线策略与分布匹配蒸馏（`rl::trainers::distill` — 3 个训练器）

#### 6. `OpdTrainer` — 在线策略蒸馏（OPD / GKD / 混合 OPD+RLVR）
传统离线蒸馏存在训练/推理分布失配（曝光偏差，exposure bias）。`OpdTrainer` **由学生模型自行生成轨迹**，再用冻结的 `TeacherPolicy` 对这些轨迹打分，并仅凭采样 token 的标量对数概率最小化 token 级散度（`OpdDivergenceKind`），无需跨 RPC 传输全词表 logits：

- **`ReverseKl`（默认）**：寻峰型（mode-seeking）K3 估计器 $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$，最适合学生容量小于教师的场景。
- **`ForwardKl`**：覆盖型（mode-covering）重要性加权代理目标 $\frac{1}{2} w_{\text{is}}(\ell_s - \ell_t)^2$，其中 $w_{\text{is}} = \mathrm{clamp}(e^{\ell_t - \ell_s}, 0.1, 10)$。
- **`GeneralizedJsd { beta }`**：混合覆盖型与寻峰型的对称广义 Jensen-Shannon 散度 $D_{\text{JSD}_\beta}(\pi_t \,\|\, \pi_s)$。
- **`SkewKl { alpha }`**：相对混合分布 $\alpha \pi_s + (1-\alpha)\pi_t$ 的偏斜反向 KL，在 $\pi_t \ll \pi_s$ 时保持梯度稳定。
- **混合 OPD + RLVR**：挂载 `with_reward_fn` 并将 `rl_weight > 0.0`，即可在裁剪 PPO 代理目标中构造逐 token 混合优势 $A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$！
- **默认值（`OpdConfig`）**：`group_size=2`、`divergence=ReverseKl`、`distill_weight=1.0`、`rl_weight=0.0`、`clip_range=0.2`。

#### 7. `DmdTrainer` — 分布匹配蒸馏（DMD / DMD2）
通过将重加噪后的学生分布 $p_{\text{fake},t}$ 与真实教师分布 $p_{\text{real},t}$ 对齐，将多步扩散或流匹配教师模型蒸馏为 **1 步或 4 步生成器**：

$$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$

`DmdTrainer` 运行**双时间尺度循环**：生成器每更新一次，在线 `ScoreCriticBackend`（伪分数网络）更新 `fake_score_steps_per_gen_step` 次，从而避免评论家滞后。
- **默认值（`DmdConfig`）**：`fake_score_lr=1e-4`、`fake_score_steps_per_gen_step=2`（纯 DMD2 建议使用 `3..5`）、`normalize_dmd_grad=true`、`gan_weight=0.0`（开启 `> 0` 并提供 `real_sample` 以启用 DMD2 GAN 判别头）、`regression_anchor_weight=0.0`（配合 `ode_anchor` 开启原始 DMD 回归锚定）。

#### 8. `ScmTrainer` — 连续时间一致性模型（`sCM` / TrigFlow）
利用 **TrigFlow 球面插值** $x_t = \cos(\theta) x_0 + \sin(\theta)\epsilon$（其中 $\theta = \frac{\pi}{2} t$）将含噪状态在 1–2 步内直接映射回干净潜变量，在经线性切线预热缩放的 Pseudo-Huber 损失 $\sqrt{\|\Delta\|_2^2 + c^2} - c$ 下强制满足自洽性 $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \mathrm{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$（当 $t_{\text{lo}} \le 10^{-4}$ 时对齐精确边界 $x_0$）。
- **默认值（`ScmConfig`）**：`huber_c=0.05`、`tangent_warmup_steps=10`。

---

### 家族 C — 图像与视频扩散 / 流匹配 RL（`rl::trainers::diffusion` — 3 个训练器）

#### 9. `FlowGrpoTrainer` — Flow-GRPO、DDPO 与 DanceGRPO
将逆向 SDE/ODE 去噪轨迹建模为 5D `[B, T, C, H, W]` 潜张量上的 MDP（`T == 1` 为图像，`T > 1` 为视频）。每次去噪转移 $x_{t_k} \to x_{t_{k-1}}$ 贡献解析的高斯 SDE 对数概率 $\log p_\theta(x_{t_{k-1}} \mid x_{t_k}, c)$，结合组相对优势（`StandardGrpo`、`DrGrpo` 或 `Rloo`）与逐去噪步裁剪代理目标 + K3 KL（`ddpo_flow_grpo_loss`）进行优化。
- **默认值（`FlowGrpoConfig`）**：`group_size=4`、`ppo_epochs=1`、`clip_low=0.1`、`clip_high=0.1`、`kl_beta=0.02`、`kl_estimator=K3`、`video_early_step_boost=1.0`（在视频轨迹上建议提升至 `1.2..1.5` 以强化决定全局运动的早期去噪步）。

#### 10. `DiffusionDpoTrainer` — Diffusion-DPO / Flow-DPO
直接基于相对冻结参考模型的去噪 MSE/速度误差边际来优化成对胜/负样本：$\mathcal{L} = -\log\sigma\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$。
- **默认值（`DiffusionDpoConfig`）**：`beta=100.0`（原始像素/潜空间扩散 MSE 可调至 `500..5000`；单位归一化修正流速度目标可调至 `1.0..10.0`）。

#### 11. `ReflTrainer` — ReFL 与 DRaFT-K 可微奖励反向传播
当奖励模型本身可微（例如 PickScore、HPSv2、可微物理引擎）时，`ReflTrainer` 跳过高方差策略梯度估计器，直接将 $-\text{reward\_scale} \cdot \nabla_x R(x_0)$ 通过最后 `trunc_backprop_steps` 个去噪步反向传播（`DRaFT-K`），并辅以相对预训练速度预测的锚定 MSE 项（`anchor_weight`）稳定训练。
- **默认值（`ReflConfig`）**：`reward_scale=1.0`、`anchor_weight=0.1`、`trunc_backprop_steps=1`。

---

### 家族 D — 视频原生 RL 与自回归视频蒸馏（`rl::trainers::video` — 2 个训练器）

#### 12. `VideoGrpoTrainer` — 时空因果分块 GRPO
将组相对强化学习扩展至长时程因果视频生成器，将外部美学/对齐奖励与内置物理时间正则项（`video_temporal_consistency_loss`）结合：

$$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$

同时将早期因果块的梯度乘以 `early_chunk_weight`，优先锁定场景布局与全局运动轨迹。
- **默认值（`VideoGrpoConfig`）**：`group_size=4`、`ppo_epochs=1`、`clip_low=0.1`、`clip_high=0.1`、`kl_beta=0.02`、`temporal_smoothness_penalty=0.1`、`flicker_penalty=0.2`、`early_chunk_weight=1.25`。

#### 13. `SelfForcingVideoTrainer` — CausVid / Self-Forcing 蒸馏
彻底消除流式自回归视频模型中的教师强制（teacher-forcing）曝光偏差：第 $k$ 块在去噪时**以学生自己先前生成并缓存于 KV 中的视频块为条件**（而非真实视频帧！），结合独立的 Diffusion Forcing 逐块时间步（`SelfForcingVideoItem`）、针对冻结双向教师的 DMD2 分数匹配、跨块接缝连续性正则（`boundary_continuity_weight`），以及面向分钟级长视频的可选梯度截断视界（`grad_horizon_chunks`）。
- **默认值（`SelfForcingConfig`）**：`fake_score_lr=1e-4`、`fake_score_steps_per_gen_step=2`、`normalize_dmd_grad=true`、`boundary_continuity_weight=0.1`、`grad_horizon_chunks=None`。

---

### 家族 E — 音频语言模型 / 语音编解码 LM 强化学习（`rl::trainers::audio_lm` — 3 个训练器）

全双工语音到语音 / Codec-LM 同时输出交错的**文本转录通道**与 **$Q$ 层分层残差矢量量化（RVQ）声学码本**（码本 0 承载粗粒度语义 token → 码本 $1 \dots Q-1$ 承载细腻音色与韵律）。

#### 14. `AudioLmGrpoTrainer` — 多码本 RVQ GRPO
结合可验证语音奖励（ASR WER、说话人余弦相似度、MOS）计算码本加权裁剪策略梯度（`rvq_multi_codebook_grpo_loss`），并附带双工语速对齐惩罚（`audio_text_alignment_loss`），惩罚每文本 token 对应声学帧数偏离 `[min_frames_per_tok, max_frames_per_tok]` 的漂移。
- **默认值（`AudioLmGrpoConfig`）**：`group_size=4`、`clip_low=0.2`、`clip_high=0.2`、`kl_beta=0.04`、`text_weight=1.0`、`codebook_weights=[1.0, 0.5, 0.25, 0.25]`、`alignment_penalty_weight=0.05`、`min_frames_per_tok=1.0`、`max_frames_per_tok=8.0`。

#### 15. `AudioLmDpoTrainer` — 多码本 RVQ DPO
在分层文本 + RVQ 码本对数概率上应用 `DpoLossKind`（`Sigmoid`、`Ipo`、`Cdpo`、`SimPo`），默认开启长度归一化，防止长语音扭曲偏好边际。
- **默认值（`AudioLmDpoConfig`）**：`beta=0.1`、`loss_kind=Sigmoid`、`text_weight=1.0`、`codebook_weights=[1.0, 0.5, 0.25, 0.25]`、`length_normalize=true`。

#### 16. `AudioLmOpdTrainer` — 语音到语音与跨模态音频 OPD
支持两种 `AudioLmOpdMode` 模式：
- **`SpeechToSpeech`（默认）**：完整音频语言模型教师同时提供文本与 RVQ 对数概率。
- **`TextTeacherToAudioStudent`**：跨模态蒸馏！由强大的**纯文本 LLM 教师**监督学生的文本转录通道，同时由冻结的声学 `ReferencePolicy` 锚定学生的 RVQ 码本（`acoustic_anchor_weight=0.2`），在提升推理能力的同时确保音质丝毫不退化。
- **默认值（`AudioLmOpdConfig`）**：`group_size=2`、`mode=SpeechToSpeech`、`divergence=ReverseKl`、`text_weight=1.0`、`codebook_weights=[1.0, 0.5, 0.25, 0.25]`、`acoustic_anchor_weight=0.2`。

---

### 家族 F — 经典控制与机器人强化学习（`rl::trainers::control` — 3 个训练器）

#### 17. `EnvPpoTrainer` — 向量化在线策略控制 PPO
驱动 `SyncVecEnv` 在 `num_envs` 个并行实例上步进 `rollout_steps` 步（回合结束自动重置），计算 GAE($\gamma, \lambda$)，并通过 `ControlActorCritic` 执行 `ppo_epochs` 轮裁剪策略 + 价值 + 熵正则更新。
- **默认值（`EnvPpoConfig`）**：`rollout_steps=32`、`ppo_epochs=4`、`gamma=0.99`、`gae_lambda=0.95`、`clip_range=0.2`、`vf_coef=0.5`、`entropy_coef=0.01`。

#### 18. `SacTrainer` — 软演员-评论家（连续控制）
离线策略最大熵强化学习，采用双 Q 评论家（$y = r + \gamma(1-d)(\min(Q'_1, Q'_2) - \alpha \log\pi(a'|s'))$）、Polyak 软目标更新（$\theta' \leftarrow \tau\theta + (1-\tau)\theta'$）、均匀或优先级经验回放（`ReplayBuffer`），以及最小化 $J(\alpha) = \mathbb{E}[-\alpha(\log\pi(a|s) + \mathcal{H}_{\text{target}})]$ 的自动熵温度调节。
- **默认值（`SacConfig`）**：`gamma=0.99`、`tau=0.005`、`batch_size=32`、`learning_starts=32`、`initial_alpha=0.2`、`auto_alpha=true`、`target_entropy=-1.0`（经验法则：$-\dim(\mathcal{A})$）、`alpha_lr=3e-4`。

#### 19. `DqnTrainer` — Double-DQN（离散控制）
将动作选择（$a^* = \arg\max_a Q_\theta(s', a)$）与价值评估（$Q_{\theta'}(s', a^*)$）解耦以消除 Q 值高估，采用 Huber 损失（`double_dqn_huber_loss`）、线性 $\epsilon$-贪婪退火以及周期性或 Polyak 目标网络同步。
- **默认值（`DqnConfig`）**：`gamma=0.99`、`batch_size=32`、`learning_starts=32`、`target_update_every=10`、`target_tau=1.0`、`huber_delta=1.0`、`eps_start=1.0`、`eps_end=0.05`、`eps_decay_steps=500`。

---

### 家族 G — 基于模型的世界模型强化学习（`rl::trainers::world` — 1 个训练器）

#### 20. `DreamerTrainer` — DreamerV3 / Dyna 潜空间想象
从真实 `Env` 转移中学习紧凑的潜空间动力学世界模型（RSSM，包含带 free-bits 的 `world_dynamics_kl_loss` $\max(b_{\text{free}}, D_{\text{KL}}(q \,\|\, p))$ 以及重建、奖励与继续标志预测头），随后**完全在长度为 `imagination_horizon` 的想象潜空间轨迹中**利用 `dreamer_lambda_returns` 训练 Actor-Critic：

$$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big)$$

搭配 SynOP 内置的尺度不变 `symlog(x) = \mathrm{sign}(x)\ln(|x| + 1)` 与 `symexp(x) = \mathrm{sign}(x)(\exp(|x|) - 1)` two-hot 价值头，同一组超参数预设即可覆盖从 $10^{-3}$ 到 $10^{6}$ 的奖励量级。
- **默认值（`DreamerConfig`）**：`world_model_lr=3e-4`、`batch_size=16`、`learning_starts=16`、`imagination_horizon=8`、`gamma=0.99`、`lambda=0.95`。

---

## 3. 选型决策矩阵：应该选用哪个训练器？

| 场景 / 模态 | 推荐训练器 | 首选理由与优先调优旋钮 |
| :--- | :--- | :--- |
| 带可验证通过/失败奖励的 LLM 数学 / 代码 / 工具调用 | `GrpoTrainer`（`DrGrpo` + Clip-Higher） | 无评论家、显存高效；设置 `group_size=8..16`、`clip_high=0.28`、`kl_beta=0.0..0.01` |
| 带神经奖励模型与稠密信用分配的 LLM RLHF | `PpoTrainer` | 价值头 + GAE 显著降低连续 RM 分数的方差；`gamma=1.0`、`kl_coef=0.05` |
| 离线人工偏好样本对（高显存 vs 低显存） | `DpoTrainer`（`IPO` / `SimPO`） | `IPO` 抵抗噪声标签过拟合；`SimPO`（`length_normalize=true`）无需参考模型 |
| 生产日志中的非成对点赞 / 点踩反馈 | `DpoTrainer`（`Kto`、`step_kto`） | 无需为同一提示词成对构造 `(chosen, rejected)` 回答 |
| 将 70B 推理教师蒸馏至 7B 学生模型 | `OpdTrainer`（`ReverseKl` 或 `JSD`） | 学生在线策略采样消除曝光偏差；设置 `rl_weight > 0` 即可实现混合 OPD+RLVR |
| 将 50 步 DiT / 流匹配模型压缩为 1–4 步 | `DmdTrainer` 或 `ScmTrainer` | `DmdTrainer`（DMD2）在 1–4 步保真度最高；`ScmTrainer` 无需伪分数评论家 |
| 使用不可微奖励对齐图像/视频流匹配模型 | `FlowGrpoTrainer` / `VideoGrpoTrainer` | 组相对 SDE 对数概率 RL；若关注闪烁/时间平滑度则选 `VideoGrpoTrainer` |
| 使用可微美学/物理奖励对齐扩散模型 | `ReflTrainer` | 直接反向传播 $\nabla_x R(x)$，收敛比策略梯度快 5–10×（`trunc_backprop_steps=1..4`） |
| 无漂移的流式实时因果视频生成 | `SelfForcingVideoTrainer` | 学生基于自身 KV 缓存块训练；长视频可配置 `grad_horizon_chunks` |
| 带 WER/说话人奖励或文本 LLM 蒸馏的语音 Codec-LM | `AudioLmGrpoTrainer` / `AudioLmOpdTrainer` | 通过 `codebook_weights` 与 `TextTeacherToAudioStudent` 保持 RVQ 声学保真度 |
| 高速并行物理仿真（Gymnasium、IsaacLab、Unity、UE5） | `EnvPpoTrainer`（在线）/ `SacTrainer`（高样本效率） | `EnvPpoTrainer` 可扩展至 1000+ 并行环境；`SacTrainer` 适合昂贵的连续机器人控制 |
| 追求极致样本效率的真机或慢速仿真机器人 | `DreamerTrainer` | 学习潜空间世界模型并在想象中训练 Actor-Critic（`imagination_horizon=8..15`） |

---

## 4. 实时多语言回调桥接架构（全部 6 种语言）

全部 20 个训练器均由宿主语言编写的回调驱动，执行**真实的 Rust 训练步**。每种语言的桥接都严格保障内存安全、生命周期固定与跨边界异常翻译：

1. **Rust（原生）**：零开销 `Arc<dyn Trait>`（`Send + Sync`）。所有 trait 直接位于 `synop-framework::rl::spi`。
2. **Python（`PyO3` — `src/python/rl_trainers.rs`）**：将宿主可调用对象以 `Py<PyAny>` 存入 Rust SPI 适配器。每次回调均通过 `Python::with_gil` 获取 GIL，调用 Python 方法/lambda、校验输出形状，并将任意 `PyErr`（`ValueError`、`TypeError`、`RuntimeError`）转换为 `FrameworkError::ExternalServiceError`，返回 Python 时再还原为原始异常类型。
3. **TypeScript（Node-API v9 — `crates/synop-node/src/rl_trainers.rs`）**：将 `JsFunction` 句柄封装在由 `napi_create_reference` 支撑的 `JsCallback` 中，并记录 `owner_thread: ThreadId`。每次训练器 `step()` 进入 RAII `EnvScope` 将活跃 `napi_env` 绑定到线程局部存储，干净暂存 JS 异常，并支持通过 `using trainer = new GrpoTrainer(...)`（`Symbol.dispose`）实现确定性资源释放。
4. **C99 / C++20 / UE5（`crates/synop-ffi/src/rl_trainers.rs`、`cpp/include/synop/rl_trainers.hpp`）**：暴露强类型 `extern "C"` 函数指针，配对 `void* user_data` 与可选 `SynopRlDropFn` 析构器。每个 FFI 入口均由 `PanicFirewall` 包裹（零跨 C ABI 栈展开），C++20 头文件返回 `synop::Expected<T>`，确保开启 `-fno-exceptions` 编译的引擎（如 Unreal Engine 5）无需 C++ 异常即可处理错误。
5. **C# / Unity IL2CPP（`csharp/src/SynOP/Rl/Rl.cs`、`RlTrainers.cs`）**：由于 IL2CPP AOT 禁止对实例闭包进行运行时 JIT 委托封送，SynOP 分配 `GCHandle.Alloc(bundle)` 作为 `IntPtr userData` 传入，并通过带有 `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]` 和 `[AOT.MonoPInvokeCallback(typeof(...))]` 标注的 `static` 方法分发每个原生回调，最后在原生 `Drop` 跳板中确定性释放 `GCHandle`。
6. **Java 23 Panama FFM 与 Android JNI（`jvm/synop-java`、`jvm/synop-jni/native/synop_jni.c`）**：
   - **桌面/服务端 Java 23**：在训练器独占的 `Arena.ofShared()` 中通过 `Linker.nativeLinker().upcallStub(...)` 分配原生上调函数指针，并在 `AutoCloseable.close()` 中等待 `synop_rl_*_trainer_free` 完成后再关闭该 arena。
   - **Android JNI（`SyncVecEnv`）**：缓存 `JavaVM*`，通过 `(*env)->NewGlobalRef(env, callback)` 固定 Kotlin/Java `SynopEnvCallback` 对象，在每次 `onReset`/`onStep` 上调后调用 `(*env)->ExceptionCheck(env)`，并在 `rlSyncVecEnvFree` 时执行 `DeleteGlobalRef`。

### 多语言回调实战示例

#### Python（`synop.rl.GrpoTrainer`）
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

#### TypeScript（Node-API v9 + `using` 显式资源管理）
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

#### C++20（`-fno-exceptions` + `void* user_data` 跳板）
```cpp
#include "synop/rl_trainers.hpp"

auto cfg = synop::rl::default_env_ppo_config();
cfg.num_envs = 4; cfg.obs_dim = 8; cfg.action_dim = 2; cfg.rollout_steps = 32;
// EnvPpoTrainer binds C++ lambdas via static noexcept trampolines + void* user_data,
// returning synop::Expected<EnvPpoTrainer> with zero C++ exceptions across the C99 ABI.
```

#### C# / Unity IL2CPP（`[MonoPInvokeCallback]` + `GCHandle`）
```csharp
// Inside SynOP.Rl: managed callbacks are pinned via GCHandle and dispatched through AOT-safe static stubs.
[AOT.MonoPInvokeCallback(typeof(SynopRlRewardSampleFn))]
private static SynopStatus RewardTrampoline(
    ref SynopRlSampleViewNative sample, IntPtr userData, out float outScore)
{
    var cb = (Func<RlSampleView, float>)GCHandle.FromIntPtr(userData).Target!;
    outScore = cb(RlSampleView.FromNative(ref sample));
    return SynopStatus.Ok;
}
```

#### Java 23 Panama FFM（`Arena.ofShared` + `Linker.upcallStub`）与 Android JNI（`SyncVecEnv`）
```java
// Java 23 Panama FFM: GrpoTrainer pins all Linker.upcallStub pointers in an Arena.ofShared()
// freed deterministically after synop_rl_grpo_trainer_free inside try-with-resources.
try (GrpoTrainer trainer = GrpoTrainer.create(
        cfg, policyLogProbsFn, policyApplyStepFn, rolloutFn, rewardFn, refLogProbsFn, null).unwrap()) {
    RlStepSummary s = trainer.step(List.of(new RolloutPrompt(1L, new int[]{1, 2, 3}))).unwrap();
}

// Android JNI: JavaVM caches a NewGlobalRef(callback) for zero-overhead vectorized stepping.
long[] outHandle = new long[1];
int st = SynopJniBridge.rlSyncVecEnvCreate(numEnvs, obsDim, actionDim, envCallback, outHandle);
```

---

## 5. 强化学习数值稳定性与调试手册

强化学习比监督学习更容易静默崩坏：单个正对数概率、未裁剪的重要性比率或零方差 GRPO 组，往往会在损失变成 `NaN` 之前就毁掉一场耗时 10,000 GPU 小时的训练。SynOP 为此强制部署了**三层防线**：

1. **领域类型输入与 `NumericFirewall`**：
   - 在边界处用 `LogProbF32::try_new(v)`（`v <= 0.0 && v.is_finite()`）校验策略对数概率。一旦出现正对数概率，就立刻暴露出损坏的 log-softmax 或精度溢出。
   - 每个损失内核都对输入、输出与 `MetricMap` 标量执行 `ensure_finite_f32`/`ensure_finite_f64`，并在求指数前将重要性采样对数比率钳位至 `[-20.0, 20.0]`。
2. **零额外遍历的 `VerifiedGrads` 仿射令牌**：
   - 在执行优化器步前调用 `VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)`（在单次融合遍历中完成 `NaN`/`Inf` 检查 + 全局 $L_2$ 范数计算 + 梯度裁剪）。只有有效的 `VerifiedGrads` 凭证才能传入 `Optimizer::step_verified`，在编译期彻底杜绝未校验的参数毒化。
3. **实时 `DiagnosticsCallback`**：
   - 将 `DiagnosticsCallback::new(DiagnosticsCallbackConfig { every_n_steps: 1, spike_z_threshold: 4.5, stop_on_critical: true, ..Default::default() })` 挂载到任意 Layer 6 训练器上。它在 `loss` 与 `grad_norm` 上维护四阶 `OnlineWelfordState`，瞬时捕获非有限指标，并可在损毁最新检查点前主动终止训练（`CallbackAction::StopTraining`）。

#### 组合三层安全网（Rust 完整示例）
```rust
use std::sync::Arc;
use synop_autograd::{Optimizer, VerifiedGrads};
use synop_dtype::{LogProbF32, PositiveF32};
use synop_framework::{
    DiagnosticsCallback, DiagnosticsCallbackConfig,
    rl::{CompositeReward, GrpoAdvantageKind, GrpoConfig, GrpoTrainer, KlEstimator},
};

// 1. Guard policy log-probs at the model boundary (rejects positive or NaN/Inf log-probs).
let lp = LogProbF32::try_new(-0.42)?;
let _raw: f32 = lp.get();

// 2. Inside your PolicyBackend::apply_step, issue a compile-time VerifiedGrads witness:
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

// Export live HTML / JSON telemetry after any step:
if let Some(html) = diag_cb.export_latest_html() {
    std::fs::write("grpo_diagnostics.html", html)?;
}
```

### 常见强化学习失效模式与即时修复方案

| 失效模式 | 典型指标征兆 | 根本原因 | SynOP 中的具体修复方式 |
| :--- | :--- | :--- | :--- |
| **奖励黑客（Reward Hacking）** | `reward_mean` 飙升但评测准确率崩塌；`approx_kl > 0.2` | 策略钻了代理奖励的漏洞，或大幅偏离基础模型 | 结合 `KlEstimator::K3` 提高 `kl_beta`（`0.02 -> 0.08`）；通过 `CompositeReward` 融合可验证规则与 RM；人工抽检样本 |
| **KL 爆炸** | `kl_loss` 呈指数级飙升；`clip_fraction > 0.3`；`grad_norm` Welford z-score `> 4.5` | 学习率过高、采样陈旧（`weight_sync_every` 过大）或离策略 `ppo_epochs` 过多 | 将学习率降低 3×，将 `ppo_epochs` 降至 `1`，每步同步权重（`weight_sync_every=1`），开启 `stop_on_critical=true` |
| **零方差 GRPO 组** | `grpo/loss ≈ 0`，`grad_norm ≈ 0`，`reward_mean` 卡死在 `0.0` 或 `1.0` | 同一提示词组内全部 $K$ 条采样得分完全相同，导致每个 token 的 $A_i = 0$ | 增大 `group_size`（`4 -> 16`），提高采样温度（`0.7 -> 1.0`），实现 DAPO 动态采样重采退化组 |
| **熵坍缩（Entropy Collapse）** | `entropy_bonus` 趋近于 `0`；生成内容退化为重复模板 | `clip_high` 压制了低概率探索 token，或 `entropy_coef = 0` 且 `ppo_epochs` 过激 | 启用 DAPO Clip-Higher（`clip_low=0.2, clip_high=0.28`），切换为 `DrGrpo`，增加 `entropy_coef=0.01`（PPO/EnvPPO）或开启 `auto_alpha=true`（SAC） |
| **长度 / 难度偏差** | 错误回答无限拉长至 `max_tokens`，或回答萎缩成极短残句 | 标准 GRPO 的 $1/\sigma_g$ 放大了极端组权重；未归一化的 DPO 偏爱过长/过短序列 | 将 `GrpoAdvantageKind::StandardGrpo` 切换为 `DrGrpo`；在 `DpoConfig` / `AudioLmDpoConfig` 中开启 `length_normalize=true` |
| **评论家 / 伪分数网络滞后** | `ppo/value_loss` 攀升；`dmd/loss` 震荡或产出模糊伪影 | 价值头或 DMD2 伪分数评论家跟不上快速变化的策略/生成器 | 在 `DmdConfig`/`SelfForcingConfig` 中提高 `fake_score_steps_per_gen_step`（`2 -> 4`）与 `fake_score_lr`；在 `PpoConfig` 中提高 `vf_coef` |

关于详细的 FFI ABI 布局、游戏引擎线程模型与移动端打包流程，请参阅 [08 — 多语言互操作与游戏/移动端引擎](08-polyglot-interop-and-engines.md)。关于逐层雅可比谱、有限差分梯度与范数健康度深度取证，请继续阅读 [06 — 深度诊断套件](06-deep-diagnostics-suite.md)。
