# 05 — 通用强化学习与后训练（`synop-framework::rl`）

Layer 6（`synop-framework::rl`）将 **LLM 后训练 / RLVR、同策略与分布匹配蒸馏、扩散/流模型强化学习、视频原生强化学习、音频编解码语言模型（Audio Codec-LM）强化学习、经典控制/机器人强化学习以及基于模型的世界模型强化学习**统一整合为 **20 个实时回调桥接训练器**，并在全部 **6 种语言**（Rust、Python、TypeScript、C99/C++20、C#/Unity IL2CPP、Java 23 Panama FFM）上实现 100% 能力对等。

---

## 1. 完整 20 训练器目录

### A. LLM / 多模态后训练与 RLVR（`rl::trainers::llm` — 5 个训练器）

| 训练器 | 算法 / 变体 | 核心能力 |
| :--- | :--- | :--- |
| `GrpoTrainer` | `GRPO`、`Dr.GRPO`、`DAPO`、`RLOO` | 组相对可验证奖励强化学习（`GrpoAdvantageKind`）、高界裁剪（clip-higher）、KL 惩罚与 token 级掩码 |
| `PpoTrainer` | `PPO`（GAE + 价值头） | 裁剪策略代理目标、价值裁剪、KL 控制器与 Critic 更新 |
| `DpoTrainer` | `DPO`、`IPO`、`SimPO`、`KTO`、`ORPO` | 基于 `PreferenceAlgorithm` 的统一偏好优化 |
| `SftTrainer` | 监督微调（Supervised Fine-Tuning） | 提示词掩码交叉熵、序列打包（packing）与梯度累积 |
| `RewardTrainer` | Bradley-Terry 奖励建模 | 成对间隔排序损失（pairwise margin ranking loss）与校准诊断 |

### B. 同策略与分布匹配蒸馏（`rl::trainers::distill` — 3 个训练器）

| 训练器 | 算法 | 目标领域 |
| :--- | :--- | :--- |
| `OpdTrainer` | 同策略蒸馏（`OPD` / `GKD`） | 学生采样轨迹 + 教师 token 级反向/前向/JS KL 散度 |
| `DmdTrainer` | 分布匹配蒸馏（`DMD` / `DMD2`） | 结合伪分数 Critic 的少步 / 单步扩散与流生成器蒸馏 |
| `ScmTrainer` | 连续时间一致性蒸馏（`sCM`） | TrigFlow / 连续一致性蒸馏 |

### C. 图像与视频扩散 / 流强化学习（`rl::trainers::diffusion` — 3 个训练器）

| 训练器 | 算法 | 核心能力 |
| :--- | :--- | :--- |
| `FlowGrpoTrainer` | Flow-GRPO / DDPO | 面向 Rectified Flow 与扩散采样轨迹的组相对 SDE/ODE 轨迹强化学习 |
| `DiffusionDpoTrainer` | Diffusion-DPO | 基于成对生成样本的直接偏好优化 |
| `ReflTrainer` | ReFL / DRaFT | 通过可微奖励模型（`DifferentiableReward`）直接反向传播优化 |

### D. 视频原生强化学习与自回归视频蒸馏（`rl::trainers::video` — 2 个训练器）

| 训练器 | 算法 | 核心能力 |
| :--- | :--- | :--- |
| `VideoGrpoTrainer` | Video-GRPO | 时空组展开评分（时序一致性 + 运动流畅度 + 美学奖励） |
| `SelfForcingVideoTrainer` | CausVid / Self-Forcing | 基于学生模型自身缓存帧的自回归因果视频生成训练 |

### E. 音频语言模型 / 语音编解码语言模型强化学习（`rl::trainers::audio_lm` — 3 个训练器）

| 训练器 | 算法 | 核心能力 |
| :--- | :--- | :--- |
| `AudioLmGrpoTrainer` | 多码本 RVQ GRPO | 声学/语义码本加权可验证奖励（ASR WER、说话人相似度、MOS） |
| `AudioLmDpoTrainer` | 多码本 RVQ DPO | 跨层级音频编解码流的偏好优化 |
| `AudioLmOpdTrainer` | Audio-LM 同策略蒸馏 | 帧级/码本级对齐的师生 KL 蒸馏（`AudioLmOpdMode`） |

### F. 经典控制、机器人与世界模型强化学习（`rl::trainers::{control, world}` — 4 个训练器）

| 训练器 | 算法 | 核心能力 |
| :--- | :--- | :--- |
| `EnvPpoTrainer` | 向量化环境 PPO | 基于 `SyncVecEnv` 与 GAE 的同策略连续/离散控制 |
| `SacTrainer` | Soft Actor-Critic（`SAC`） | 带自动温度系数 alpha 调节与经验回放池的异策略最大熵 Actor-Critic |
| `DqnTrainer` | Double-DQN（`DDQN`） | 配备目标网络与优先/均匀经验回放的离散动作异策略 Q 学习 |
| `DreamerTrainer` | DreamerV3 / Dyna | 隐空间 RSSM 世界模型学习 + 想象轨迹展开 + symlog two-hot 价值学习 |

---

## 2. 实时多语言回调桥接架构

与仅暴露配置结构体的玩具级绑定不同，SynOP 的**全部 20 个训练器均能在每种语言中执行真实训练步**，通过将宿主语言回调（奖励函数、策略对数概率、环境交互、Critic 评估）直接桥接至 Rust 内核：

| 宿主语言 | 回调机制 | 零崩溃保障 |
| :--- | :--- | :--- |
| **Rust** | 原生 trait 对象（`Fn` / `Send + Sync`） | 零开销直接调用 |
| **Python** | `PyO3` `Py<PyAny>` 跳板函数（`src/python/rl_trainers.rs`） | GIL 托管的 Python 异常传播 |
| **TypeScript** | Node-API v9 `JsFunction` 回调（`crates/synop-node`） | 结构化 JS `Error` 传播 |
| **C99 / C++20 / UE5** | 类型化 C 函数指针 + `void* user_data`（`synop_c_rl_trainers.h`） | `PanicFirewall` + `synop::Expected<T>`（`-fno-exceptions`） |
| **C# / Unity IL2CPP** | `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]` + `[MonoPInvokeCallback]` | IL2CPP AOT 静态委托 + `GCHandle` 内存固定 |
| **Java 23 / Android JNI** | `Linker.upcallStub`（Panama FFM）与 `JavaVM` `GlobalRef`（`SyncVecEnv` JNI） | 作用域 `Arena` 生命周期管理与 JNI 异常检查 |

---

## 3. 最小 Python 示例（`GrpoTrainer` + `DiagnosticsCallback`）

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

如需查阅 C++、C#/Unity、TypeScript 与 Java 23 中的回调注册方式，请参阅 [08 — 多语言原生互操作与游戏/移动端引擎](08-polyglot-interop-and-engines.md)。
