# 什么是分块量化与 Philox 确定性？

:::tldr
- **目标** | 理解 SynOP 的分块量化格式（FP8、GGUF K-quant、NF4、MXFP4）与基于计数器的 `PhiloxRng` 确定性机制。
- **核心思路** | 通过块内共享缩放因子将权重压缩至 2–8 位，并以纯 `(key, counter)` 数学函数替代全局 RNG 状态。
- **保证** | FP8 无分支 8 通道 SWAR NaN 检查、无偏 Lemire 有界采样，以及 13 个相互隔离的 `RngDomain` 随机流。
:::

---

## 1. 什么是分块量化？

**分块量化（Block Quantization）**将连续 `N` 个浮点数（例如 32、64 或 256）分为一组，每块仅存储一个共享缩放因子，而非为每个权重保存完整的 FP32 指数。这在削减显存带宽的同时保留了局部动态范围。

`synop-dtype` 在 `#![no_std]` Rust 中实现了四大家族，并拥有编译期精确的块大小。每个 FP8 包装器均验证为 `1 byte`，每种编解码器均暴露确定性的编解码路径。

:::cards
@card [1 字节] FP8 家族（9 个包装器）
`F8E4M3FN`、`F8E5M2`、`F8E3M4`、`F8E4M3`、`F8E4M3FNUZ`、`F8E5M2FNUZ`、`F8E4M3B11FNUZ`、`F8E8M0FNU` 与 `F8E5M3FNU`。内置无分支 8 通道 `swar_has_nan_u64` 检查。

@card [GGUF] K-Quants 与传统块
固定字节布局：`Q4_0`（18B/32）、`Q8_0`（34B/32）、`IQ4_NL`（18B/32）、`Q4_K`（144B/256）、`Q5_K`（176B/256）、`Q6_K`（210B/256）与 `IQ2_XXS`（66B/256）。

@card [QLORA] NF4 双重量化
`Nf4DoubleQuantCodec`（8B）采用 `block_size: 64`、`dq_group_size: 256` 与 `msb_first_nibbles: true`。通过 `[-1.0, +1.0]` 内的 16 项 `NF4_LUT` 映射 4 位索引。

@card [OCP] MXFP4 微缩放（`0 B` ZST）
`Mxfp4Codec` 将 32 个 `FP4_E2M1FN` 元素打包为 16 个数据字节，外加 1 个 `F8E8M0FNU` 共享 2 的幂次缩放因子（`2^-127..=2^127`，`0xFF` = `NaN`）。
:::

---

## 2. 什么是 `Philox4x32-10`？为何全局 RNG 会失效？

**基于计数器的伪随机数生成器（PRNG）** 将随机比特计算为 `(key, counter)` 的无状态数学函数。`Philox4x32` 使用固定常量（`M0 = 0xD251_1F53`、`M1 = 0xCD9E_8D57`、`W0 = 0x9E37_79B9`、`W1 = 0xBB67_AE85`）执行 10 轮高位乘法混合。

相比之下，全局 `torch.manual_seed` 在所有内核与层之间共享并修改同一个游标。线程调度、批拆分，甚至多一次日志采样，都会静默偏移后续所有随机数。

:::compare
@col bad 全局有状态种子（`torch.manual_seed`）
- Dropout、数据洗牌、扩散加噪与 Token 采样共用同一个可变生成器。
- 只要增加一次遥测采样或调整 worker 数量，后续所有张量都会改变。
- 在非 2 的幂次词表或数据集大小上使用 `% bound` 会引入模偏差。
- 24 位 `f32` 均匀分布会量化小概率，并在 Gumbel-Max 中面临 `ln(0)` 风险。

@col good SynOP `PhiloxRng` + 13 个 `RngDomain` 标签
- 纯 16 字节 `#[repr(C)] PhiloxKey` + `u64` 计数器在任意设备或线程顺序下产出完全一致的结果。
- `PhiloxKey::from_seed_domain` 通过 10 轮 `fold_in` 折入 13 个唯一的 64 位 `RngDomain` 标签之一。
- Lemire 高位乘法拒绝采样（`sample_bounded_u32` / `u64`）彻底消除模偏差。
- 严格开区间 53 位 `f64`（`sample_open01_f64`）消除 24 位精度偏差并杜绝 `ln(0)`。
:::

```mermaid
flowchart TD
    subgraph SEED["根种子与域隔离"]
        ROOT["用户种子（u64）"]:::copper
        DOM["13 个 64 位 RngDomain 标签<br/>WEIGHT_INIT .. TELEMETRY"]:::teal
        FOLD["PhiloxKey::from_seed_domain_stream()<br/>10 轮 fold_in(domain).fold_in(stream_id)"]:::teal
    end

    subgraph ENGINE["Philox4x32-10 计数器引擎"]
        BLK["PhiloxRng（4 字块缓存）<br/>密码学调用较无状态索引减少 4 倍"]:::teal
        OUT1["53 位 f64 开区间 (0, 1)<br/>Box-Muller / Gumbel-Max"]
        OUT2["Lemire 拒绝采样边界<br/>无偏 u32/u64 + Fisher-Yates 洗牌"]
        OUT3["Rademacher {-1.0, +1.0}<br/>随机舍入（PhiloxKey）"]
    end

    ROOT --> FOLD
    DOM --> FOLD
    FOLD --> BLK
    BLK --> OUT1 & OUT2 & OUT3
```

---

## 3. 缓存、派生与无偏采样步骤

:::steps
#### 1. 派生域隔离的 `PhiloxKey`
调用 `PhiloxRng::from_seed(seed, RngDomain::DLM_SAMPLE)` 或 `PhiloxKey::from_seed_domain_stream(seed, domain, stream_id)`。不同子系统中的相同 `(seed, counter)` 组合绝不会共享密钥流。

#### 2. 用 `fork(sub_tag)` 派生独立子流
`PhiloxRng::fork` 执行完整的 10 轮 `fold_in(sub_tag)` 以派生不相关的子生成器。逐层或逐 rank 的工作线程无论启动顺序如何，都能复现逐位一致的随机流。

#### 3. 用 4 字块缓存摊销密码学计算
`PhiloxRng` 会缓冲每个 `[u32; 4]` 输出块（`block_idx`、`buf`、`lane`），每消费四次 `u32` 才重新填充一次。这使得 `Philox4x32` 求值次数相比逐元素无状态索引减少 4 倍。

#### 4. 生成精确均匀分布、有界整数或洗牌
使用 `next_open01_f64()` 进行 `ln(u)` 变换，使用 `next_bounded_u64(bound)` 实现零偏差索引，并使用 `shuffle(slice)` 执行无偏原地 Fisher-Yates 置换。
:::

---

## 4. 参考表：量化布局与全部 13 个 `RngDomain` 标签

:::details 量化块布局与有效精度
| 格式 / 结构体 | 块元素数 | 打包字节数 | 位/权重（约） | 关键细节 |
| :--- | :---: | :---: | :---: | :--- |
| FP8（`F8E4M3FN` .. `F8E5M3FNU`） | 1 | `1 B` | 8.00 | 9 个包装器；`DECODE_LUT[256]`；8 通道 SWAR NaN 检查 |
| `GgufQ8_0Block` | 32 | `34 B` | 8.50 | 32×`i8` + 2B 缩放因子 |
| `GgufQ4_0Block` / `GgufIq4NlBlock` | 32 | `18 B` | 4.50 | 16B 打包半字节 + 2B 缩放因子 |
| `GgufQ4KBlock` | 256 | `144 B` | 4.50 | K-quant 超级块，含打包子块缩放因子 |
| `GgufQ5KBlock` | 256 | `176 B` | 5.50 | 5 位 K-quant 超级块 |
| `GgufQ6KBlock` | 256 | `210 B` | 6.56 | 6 位 K-quant 超级块 |
| `GgufIq2XxsBlock` | 256 | `66 B` | 2.06 | 超低比特重要性量化块 |
| `Mxfp4Codec`（`0 B` ZST） | 32 | `16 B` + `1 B` 缩放 | 4.25 | `FP4_E2M1FN` 数据 + 共享 `F8E8M0FNU` 2 的幂缩放 |
| `Nf4DoubleQuantCodec`（`8 B`） | 64（`dq=256`） | `32 B` 半字节 + dq 缩放 | ~4.13 | `[-1.0, +1.0]` 内 16 项 `NF4_LUT`，高位优先半字节 |
:::

:::details 全部 13 个规范 `RngDomain` 64 位隔离标签
| 常量 | 十六进制标签 | 隔离子系统 |
| :--- | :--- | :--- |
| `WEIGHT_INIT` | `0x5749_4E49_5400_0001` | 参数初始化 |
| `DROPOUT` | `0x4452_4F50_4F55_5402` | Dropout 掩码 |
| `DIFFUSION_INIT` | `0x4449_4646_494E_4903` | 扩散初始潜变量噪声 |
| `DIFFUSION_STEP` | `0x4449_4646_5354_4504` | 去噪步噪声注入 |
| `DIFFUSION_TIMESTEP` | `0x4449_4646_5449_4D05` | 训练时间步采样 |
| `DLM_CORRUPT` | `0x444C_4D43_4F52_5206` | 扩散语言模型 Token 掩码 / 破坏 |
| `DLM_SAMPLE` | `0x444C_4D53_414D_5007` | 扩散语言模型反向采样 |
| `DLM_REMASK` | `0x444C_4D52_454D_4108` | 扩散语言模型置信度重掩码 |
| `TOKEN_SAMPLE` | `0x544F_4B53_414D_5009` | 自回归 Token 采样 |
| `SPEC_VERIFY` | `0x5350_4543_5645_520A` | 投机解码校验 |
| `DATA_SHUFFLE` | `0x4441_5441_5348_550B` | 数据集 / 批次 Fisher-Yates 洗牌 |
| `SKETCH_LINALG` | `0x534B_4554_4348_4C0C` | 随机线性代数草图 |
| `TELEMETRY` | `0x5445_4C45_4D45_540D` | 采样 / 诊断遥测 |
:::
