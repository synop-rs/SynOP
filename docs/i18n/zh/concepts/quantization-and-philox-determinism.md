# 分块量化与 `Philox` 确定性随机数

:::tldr
- **解决的问题** | `f32` 权重与 KV 向量带来过高的显存与带宽开销、离群值（outlier）造成分块缩放浪费，以及共享全局随机状态导致实验不可复现、取模偏差与 `ln(0)` 错误。
- **执行路径** | 固定布局分块量化（`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`）+ 基于 `Philox` 正交旋转的在线 **TurboQuant**（`RHT` + `Lloyd-Max` + `1-bit QJL`）+ `(key, counter)` 无状态 `Philox4x32-10` · `13` 个 `RngDomain` 隔离
- **运行时开销** | `4` 字块缓存将 `Philox` 调用次数降低 4 倍；每个权重压缩至 `2.06`~`8.50` 比特，并支持 `TurboQuant` 3~4 比特在线 KV 压缩（相对 FP16 最高 `4.7×`）。
:::

---

## 1. 需先了解的核心术语

首先明确本文涉及的量化与随机数术语的确切含义。

- **分块量化（Block Quantization）**：将连续 `N` 个实数（如 `32`、`64`、`256`）划为一个块（block），不为每个元素单独保存指数位，而是每个块仅保存**一个共享缩放因子（scale）**的压缩方式。它能保留块内的相对大小差异，同时大幅降低总容量与内存带宽。
- **半字节（Nibble）与 LUT（Lookup Table，查找表）**：**半字节**是 `1 字节（8 比特）` 的一半，即 `4 比特` 单位（`1 字节` 可打包存储 2 个数字）。**LUT** 是预先记录常用实数值的数组，权重中只需存放该数组的短编号（索引）。
- **`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`**：
  - **`FP8`**：`1 字节（8 比特）` 浮点规范（`E4M3` 为 4 位指数 + 3 位尾数，侧重精度；`E5M2` 侧重动态范围）。
  - **`GGUF` K-quant**：以 `32` 或 `256` 个元素为固定字节块，同时存储权重与缩放因子的压缩格式（`Q4_0`、`Q8_0`、`Q4_K`~`Q6_K`、`IQ2_XXS`）。
  - **`NF4`（NormalFloat 4-bit）**：采用适配正态分布权重的 `16` 项 `LUT`，并对缩放因子本身再做一次压缩（双重量化）的 `QLoRA` 方案。
  - **`MXFP4`**：`OCP` 标准微缩放规范，将 `32` 个 `4 比特` 实数与 `1 字节` 的 `2` 的幂次共享缩放因子（`F8E8M0FNU`）配对存储。
  - **`NVFP4`**：面向 NVIDIA Blackwell 架构的两级缩放 `4 比特` 规范（`QuantScheme::Nvfp4E2M1`）。每 `16` 个 `FP4 E2M1` 元素（`8 B`）配一个 `1 B` 块缩放因子（`F8E4M3FN`），再在其上叠加一层张量级 `f32` 全局缩放因子（块大小是 `MXFP4` 的一半，更利于处理离群值，且包含在 `s_eff == 0.0` 时返回 `0.0` 而非 `NaN` 的零块防护）。
- **TurboQuant（`TurboQuant_mse` · `TurboQuant_prod`）**：由 Google Research 提出的**数据无关（data-oblivious）在线向量与 KV 缓存量化**方法。无需预校准，且零分块 min/max 元数据：① 利用 `Philox4x32` 生成确定性符号并施加 `O(d log d)` **随机快速 Walsh-Hadamard 正交旋转（RHT）**，将集中在少数坐标上的离群值能量均匀分散到全部维度；② 采用针对正态分布 $\mathcal{N}(0, 1)$ 信息论最优的 **Lloyd-Max `2`/`3`/`4`-bit 最优标量码本**完成压缩（`TurboQuant_mse`）；③ 在注意力内积（$\langle q, k \rangle$）等对偏差极为敏感的运算中，对 `(b-1)`-bit MSE 残差 $r = x - \hat{x}_{\text{mse}}$ 附加 **1-bit QJL（Quantized Johnson-Lindenstrauss）符号草图**，构造数学上**无偏（unbiased）的内积估计量**（`TurboQuant_prod`）。
- **`PRNG`（Pseudo-Random Number Generator，伪随机数生成器）**：从种子（初始编号）出发，通过确定性公式生成近似随机序列的算法。
- **全局状态 RNG vs 基于计数器的 RNG**：**全局状态 RNG**（如 `torch.manual_seed`）让整个进程共享一个游标（内部状态），只要任意位置多抽取一次，后续全部序列都会改变。**基于计数器的 RNG**（`Philox4x32-10`）没有内部游标，而是将 `(key, counter)` 输入纯函数，因此无论调用顺序与线程调度如何，同一坐标永远产出相同的值。
- **取模偏差（Modulo Bias）**：将随机数裁剪到目标范围 `bound` 时，若直接使用取余（`r % bound`），且 `bound` 不是 `2^32` 或 `2^64` 的约数，则较小的余数会比更大的余数出现得更频繁。
- **开区间 `(0, 1)` 与 `ln(0)`**：不包含 `0` 和 `1` 的数值区间。Gumbel-Max 采样与 Box-Muller 变换需要计算 `ln(u)`，一旦出现 `u == 0.0` 就会产生 `-Inf`。

---

## 2. 面临的问题与 SynOP 的解决思路

若以 `f32`（每元素 `4 字节`）存储数十亿至数千亿参数模型，限制推理速度的往往不是显存容量，而是**从显存读取权重到计算单元的带宽**。另一方面，若多个子系统共享全局随机数生成器，dropout、数据洗牌、扩散噪声与 token 采样会互相耦合，甚至为了记日志多抽一次随机数都会改变整个实验结果。

SynOP 在 `synop-dtype` 中遵循以下两项原则来解决上述问题：

1. **固定布局分块量化 + 正交旋转在线量化（TurboQuant）**：用于权重存储的 `FP8`、`GGUF`、`NF4`、`MXFP4`、`NVFP4` 系列以编译期固定块大小实现（`FP8` 的 `NaN` 检测采用 8 通道 `SWAR`）；实时 KV 缓存与嵌入向量则通过基于 `Philox4x32` 正交旋转 + Lloyd-Max + 1-bit QJL 的 `#![no_std]` **TurboQuant**（`synop-dtype/src/turboquant.rs`）以零分块 min/max 元数据完成压缩。
2. **域隔离计数器随机数**：不使用单一全局种子，而是结合 `16 字节` 的 `PhiloxKey`、`u64` 计数器与 `13` 个独立的 `RngDomain` 标签，切断子系统间的随机干扰。TurboQuant 的正交旋转符号与 QJL 投影矩阵也直接由该 `Philox4x32` 派生，确保跨设备、跨语言的比特级一致。

---

## 3. 核心结构

:::cards
@card [FP8 系列] 9 种 `1 B` 封装
提供 `F8E4M3FN`、`F8E5M2`、`F8E3M4`、`F8E4M3`、`F8E4M3FNUZ`、`F8E5M2FNUZ`、`F8E4M3B11FNUZ`、`F8E8M0FNU`、`F8E5M3FNU`。内置 `DECODE_LUT[256]` 与无分支 8 通道 `swar_has_nan_u64` 检测。

@card [GGUF] K-quant 与基础块
固定字节块：`Q4_0`（`18 B/32`）、`Q8_0`（`34 B/32`）、`IQ4_NL`（`18 B/32`）、`Q4_K`（`144 B/256`）、`Q5_K`（`176 B/256`）、`Q6_K`（`210 B/256`）、`IQ2_XXS`（`66 B/256`）。

@card [NF4 · MXFP4 · NVFP4] 4 比特专用编解码器
`Nf4DoubleQuantCodec`（`8 B`）使用 `block_size: 64`、`dq_group_size: 256` 与 `16` 项 `NF4_LUT`。`Mxfp4Codec`（`0 B`）打包 `32` 个 `FP4_E2M1FN`（`16 B`）+ `F8E8M0FNU`（`1 B`）；`Nvfp4TwoLevelCodec`（`0 B`）打包 `16` 个 `FP4 E2M1`（`8 B`）+ `F8E4M3FN`（`1 B`）+ `f32` 全局缩放因子。

@card [TurboQuant] 正交旋转 + Lloyd-Max + 1-bit QJL
`synop-dtype/src/turboquant.rs`（`#![no_std]`、`#![forbid(unsafe_code)]`、零 `libm` 依赖）。提供基于 `Philox4x32` 的 2 轮 FWHT 随机正交旋转（`rht_forward_inplace`）、Lloyd-Max `2`/`3`/`4`-bit 最优标量码本（`TurboQuant_mse`）以及 1-bit QJL 残差无偏内积估计（`TurboQuant_prod`），并在 6 种编程语言（`Rust` · `Python` · `TypeScript` · `C99/C++20` · `C#` · `Java 23`）中对等暴露。

@card [确定性随机数] `PhiloxRng` · `13` 个 `RngDomain`
使用 `Philox4x32-10` 从 `(key, counter)` 计算并缓存 4 字随机块。通过 Lemire 拒绝采样消除取模偏差，并以 `53` 位 `f64` 开区间 `(0, 1)` 规避 `ln(0)` 风险。
:::

```mermaid
flowchart TD
    subgraph SEED["根种子与域隔离"]
        ROOT["用户种子 (u64)"]:::copper
        DOM["13 个 RngDomain 64 位标签<br/>初始化 · Dropout · 洗牌 · 采样 · 诊断"]:::teal
        FOLD["PhiloxKey::from_seed_domain_stream()<br/>10 轮 fold_in 隔离域与流"]:::teal
    end

    subgraph ENGINE["Philox4x32-10 计数器引擎"]
        BLK["PhiloxRng（4 字块缓存）<br/>调用次数减少 4 倍"]:::teal
        OUT1["53 位 f64 开区间 (0, 1)<br/>防止 ln(0)（Box-Muller / Gumbel-Max）"]
        OUT2["Lemire 拒绝范围采样<br/>无取模偏差 u32/u64 · Fisher-Yates 洗牌"]
        OUT3["Rademacher {-1.0, +1.0}<br/>随机舍入 · TurboQuant RHT/QJL"]
    end

    ROOT --> FOLD
    DOM --> FOLD
    FOLD --> BLK
    BLK --> OUT1 & OUT2 & OUT3
```

---

## 4. 与传统方案的差异

:::compare
@col bad 全局状态随机数 (`torch.manual_seed`)
- Dropout、数据洗牌、扩散噪声、token 采样共享同一个可变游标。
- 只要为遥测多抽 1 次随机数或改变 worker 数量，后续所有张量结果都会偏移。
- `r % bound` 在非 2 的幂次词表或数据集大小上会产生取模偏差。
- `24` 位 `f32` 随机数会抹平极小概率，且残留 Gumbel-Max 的 `ln(0)` 风险。

@col good SynOP `PhiloxRng` + `13` 个 `RngDomain` 标签
- `16 B` 的 `PhiloxKey` 与 `u64` 计数器组合可跨设备、跨线程顺序稳定复现同一结果。
- `13` 个独立的 64 位 `RngDomain` 标签经 10 轮 `fold_in` 隔离，阻断子系统间干扰。
- 通过 Lemire 乘法高位拒绝法（`sample_bounded_u32` / `u64`）彻底消除取模偏差。
- 严格开区间 `53` 位 `f64`（`sample_open01_f64`）同时防止精度损失与 `ln(0)`。
:::

---

## 5. 随机数派生与抽取流程

:::steps
#### 1. 生成域隔离的 `PhiloxKey`
调用 `PhiloxRng::from_seed(seed, RngDomain::DLM_SAMPLE)` 或 `PhiloxKey::from_seed_domain_stream(seed, domain, stream_id)` 生成密钥。即便不同子系统使用相同的 `(seed, counter)`，序列也绝不重叠。

#### 2. 通过 `fork(sub_tag)` 派生独立子流
`PhiloxRng::fork` 使用 10 轮 `fold_in(sub_tag)` 构造不相关的子生成器。按层或按分布式 rank 划分的 worker 无论执行顺序如何，都能比特级一致地复现序列。

#### 3. 通过 4 字块缓存摊销计算开销
`PhiloxRng` 在内部缓存 `[u32; 4]` 输出块，每抽取 4 次 `u32` 才执行一次加密轮函数。

#### 4. 按用途调用安全的分布函数
涉及 `ln(u)` 变换时使用 `next_open01_f64()`，无偏索引选择使用 `next_bounded_u64(bound)`，原地排列使用 `shuffle(slice)`。
:::

---

## 6. 当前限制与注意事项

- **分块量化属于有损压缩**：将 `f32` 压缩至 `2`~`8` 比特必然引入舍入误差；对于敏感层，建议先使用 `synop-inspect::QuantSensitivityForensics`（SQNR 度量）确认容许误差。
- **FP8 变体兼容性**：`FNUZ` 变体（AMD CDNA/MI300 等）与 `FN` 变体（NVIDIA Ada/Hopper 等）在 `NaN` 位编码与缩放偏置上不同，需按目标硬件选用对应封装。
- **`NVFP4` 硬件执行范围**：`Nvfp4TwoLevelCodec` 与 `quant_matmul` 的 CPU/通用路径已通过单元测试验证；`cuda_nvfp4_tensorcore_gemm_raw` 的真实 TensorCore 加速路径需要 Blackwell（SM100/SM120）硬件。
- **TurboQuant 维度约束与 QJL 方差**：快速 Walsh-Hadamard 变换（`FWHT`）仅在向量维度 `d` 为 2 的幂次（`32`、`64`、`128`、`256` 等）时精确成立，其他维度会返回 `TurboQuantError::DimNotPowerOfTwo`。此外，`TurboQuant_prod` 的 1-bit QJL 校正虽在期望意义上无偏（`bias ≈ 0`），但单次种子采样存在 $O(\|q\|_2 \|r\|_2 / \sqrt{d})$ 方差，因此对精度要求更高的注意力头建议使用 `4`-bit（`3b MSE + 1b QJL`）。

---

:::details 实现规范（块布局 · `Philox` 常量 · 13 个 `RngDomain` 标签）
`Philox4x32-10` 常量：`M0 = 0xD251_1F53`，`M1 = 0xCD9E_8D57`，`W0 = 0x9E37_79B9`，`W1 = 0xBB67_AE85`。`SWAR`（`SIMD Within A Register`）：在一个 `64` 位整数中打包 `8` 个 `FP8`，无分支地同时检测 `NaN` 的技术（`swar_has_nan_u64`）。

| 格式 / 结构体 | 块元素数 | 打包字节 | 每权重比特（近似） | 核心特性 |
| :--- | :---: | :---: | :---: | :--- |
| FP8 (`F8E4M3FN` .. `F8E5M3FNU`) | `1` | `1 B` | `8.00` | `9` 个封装；`DECODE_LUT[256]`；8 通道 SWAR `NaN` 检测 |
| `GgufQ8_0Block` | `32` | `34 B` | `8.50` | `32 × i8` + `2 B` 缩放 |
| `GgufQ4_0Block` / `GgufIq4NlBlock` | `32` | `18 B` | `4.50` | `16 B` 打包半字节 + `2 B` 缩放 |
| `GgufQ4KBlock` | `256` | `144 B` | `4.50` | 含子块缩放的 K-quant 超级块 |
| `GgufQ5KBlock` | `256` | `176 B` | `5.50` | 5 比特 K-quant 超级块 |
| `GgufQ6KBlock` | `256` | `210 B` | `6.56` | 6 比特 K-quant 超级块 |
| `GgufIq2XxsBlock` | `256` | `66 B` | `2.06` | 超低比特重要性量化块 |
| `Mxfp4Codec` (`0 B` ZST) | `32` | `16 B` + `1 B` 缩放 | `4.25` | `FP4_E2M1FN` + 共享 `F8E8M0FNU`（`2^-127..=2^127`，`0xFF`=`NaN`） |
| `Nvfp4TwoLevelCodec` (`0 B` ZST) | `16` | `8 B` + `1 B` + 全局 `f32` | `~4.50`（+全局 `4 B`） | `FP4 E2M1` + `F8E4M3FN` 块缩放 + `f32` 全局缩放；零块防护；GPU 融合 GEMM 入口（`cuda_nvfp4_tensorcore_gemm_raw`） |
| `Nf4DoubleQuantCodec` (`8 B`) | `64` (`dq=256`) | `32 B` 半字节 + dq 缩放 | `~4.13` | `[-1.0, +1.0]` `16` 项 `NF4_LUT`，MSB 优先半字节 |
| `TurboQuantCodec` (`MSE` 2/3/4b) | `d`（`2^k`，如 `128`） | `d·b/8` + `4 B` 范数 | `2.25` / `3.25` / `4.25` | 基于 `Philox4x32` 的 2 轮 FWHT 随机正交旋转 + $\mathcal{N}(0,1)$ Lloyd-Max 码本中心点，零分块 min/max 元数据（0B） |
| `TurboQuantCodec` (`Prod` 3/4b) | `d`（`2^k`，如 `128`） | `d·(b-1)/8` + `d/8` QJL + `8 B` | `3.50` / `4.50` | `(b-1)`-bit MSE + 1-bit QJL 残差符号草图；无偏内积估计 $\widehat{\langle q, k\rangle}$；6 种编程语言 FFI/绑定对等暴露 |

| `RngDomain` 常量 | 十六进制标签 | 隔离的子系统 |
| :--- | :--- | :--- |
| `WEIGHT_INIT` | `0x5749_4E49_5400_0001` | 参数初始化 |
| `DROPOUT` | `0x4452_4F50_4F55_5402` | Dropout 掩码 |
| `DIFFUSION_INIT` | `0x4449_4646_494E_4903` | 扩散初始潜变量噪声 |
| `DIFFUSION_STEP` | `0x4449_4646_5354_4504` | 去噪步噪声注入 |
| `DIFFUSION_TIMESTEP` | `0x4449_4646_5449_4D05` | 训练时间步采样 |
| `DLM_CORRUPT` | `0x444C_4D43_4F52_5206` | 扩散 LM token 掩码 / 加噪 |
| `DLM_SAMPLE` | `0x444C_4D53_414D_5007` | 扩散 LM 逆向采样 |
| `DLM_REMASK` | `0x444C_4D52_454D_4108` | 扩散 LM 置信度重掩码 |
| `TOKEN_SAMPLE` | `0x544F_4B53_414D_5009` | 自回归 token 采样 |
| `SPEC_VERIFY` | `0x5350_4543_5645_520A` | 投机解码校验 |
| `DATA_SHUFFLE` | `0x4441_5441_5348_550B` | 数据集 / 批次 Fisher-Yates 洗牌 |
| `SKETCH_LINALG` | `0x534B_4554_4348_4C0C` | 随机线性代数草图（sketching） |
| `TELEMETRY` | `0x5445_4C45_4D45_540D` | 采样 / 诊断遥测 |
:::
