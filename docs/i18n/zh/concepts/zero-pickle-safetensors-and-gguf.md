# 零 Pickle 检查点：Safetensors v1 与 GGUF v3

:::tldr
- **目标** | 理解为何 Python `pickle`/`torch.load` 会在加载时执行任意代码，以及 `synop-io` 如何以纯 Rust 在严格边界与对齐校验下解析 Safetensors v1 与 GGUF v3 文件头。
- **路径** | `MmapFile::open`（`MAP_PRIVATE | PROT_READ`）-> 头部长度 / 魔数 / 版本校验 -> 边界与对齐验证 -> 零拷贝切片或 `DenseTensor` 上传
- **保证** | `synop-io` 零外部依赖、零可执行反序列化操作码、只读 `mmap` 解析，以及格式边界检查与数值有限性检查的显式分离。
:::

---

## 1. 为何 `pickle` 与 `torch.load` 构成安全隐患

标准 PyTorch `.pt`/`.bin` 检查点使用 `pickle` 虚拟机序列化 Python 对象。加载不可信文件时，`REDUCE` 与 `GLOBAL` 等操作码会在任何权重张量进入模型前就执行任意 Python 字节码。

安全格式将静态元数据与原始数值字节分离。`synop-io` 在零外部 crate 且零脚本解释器的前提下，以纯 Rust 直接实现了官方 **Safetensors v1** 与 **GGUF v3** 解析器。

:::cards
@card [MMAP] `MmapFile`（`synop-io/src/mmap.rs`）
零外部 crate 使用 POSIX `mmap(PROT_READ, MAP_PRIVATE)` 以只读方式打开检查点文件。直接从 OS 页缓存暴露不可变 `&[u8]` 切片，避免在堆上复制数 GB 权重。

@card [SAFETENSORS] `safetensors.rs`（v1）
读取 8 字节小端 `header_len`，校验 UTF-8 与边界，并用精简的递归下降 `JsonCursor` 解析 JSON 文件头。检查偏移顺序与数据类型字节整除性（`F32` 为 `% 4`，`BF16`/`F16` 为 `% 2`）。

@card [GGUF] `gguf.rs`（v3）
解析 `llama.cpp` GGUF 魔数（`b"GGUF"`）、版本 `2`–`3`、带类型的 KV 元数据、张量描述符及 `general.alignment`（默认 `GGUF_DEFAULT_ALIGNMENT = 32`）。通过 `GgufFile::tensor_bytes()` 返回零拷贝 `&[u8]` 视图。

@card [数值] 有限性边界
`synop-io` 在保留原始张量比特位的同时严格校验二进制格式边界、UTF-8 与对齐。显式 `is_finite()` 校验运行在 `synop-translate` 配置/权重检查阶段，运行时 `NaN`/`Inf` 检测则锁存至 `DeviceNumericStatus`（`synop-compute`）。
:::

```mermaid
flowchart TD
    subgraph FILE["磁盘上的检查点文件"]
        ST["Safetensors v1 (.safetensors)<br/>8B u64 小端长度 + UTF-8 JSON + 原始载荷"]:::copper
        GG["GGUF v3 (.gguf)<br/>'GGUF' + 版本 + KV + 张量表 + 对齐数据块"]:::copper
    end

    subgraph IO["synop-io 纯 Rust 解析器（零外部依赖）"]
        MM["MmapFile::open()<br/>PROT_READ | MAP_PRIVATE"]:::teal
        SC["deserialize_safetensors()<br/>JsonCursor + 边界 + % 4 / % 2 检查"]:::teal
        GC["GgufFile::parse()<br/>魔数/版本 + general.alignment (32B) + 边界"]:::teal
    end

    subgraph VER["下游执行与数值安全"]
        DT["DenseTensor 上传<br/>（F32 / BF16 / F16 -&gt; F32）"]
        TR["synop-translate 验证<br/>配置与权重 is_finite() 检查"]
        LAT["DeviceNumericStatus（4B AtomicU32）<br/>运行时 NaN / +Inf / -Inf 锁存器"]
    end

    ST --> MM
    GG --> MM
    MM --> SC --> DT
    MM --> GC -->|"tensor_bytes() 零拷贝切片"| DT
    DT --> TR
    DT --> LAT
```

---

## 2. 格式安全性对比

检查点加载器应将磁盘上的每个字节都视为不可信输入。拒绝畸形偏移或未知标签永远比执行隐藏构造函数安全得多。

:::compare
@col bad Python `pickle` / `torch.load`
- 内嵌基于栈的字节码虚拟机（`REDUCE`、`GLOBAL`），加载时可执行任意代码。
- 在检查张量字节前需要 Python 运行时与对象重建。
- 容易导致整文件堆拷贝与不透明的嵌套对象图。
- 未经外部沙箱隔离时无法安全加载社区检查点。

@col good 纯 Rust Safetensors v1 &amp; GGUF v3（`synop-io`）
- 声明式二进制头部仅包含名称、形状、数据类型与字节偏移——零代码执行。
- 拒绝截断文件、非法 UTF-8、`u64` 解析溢出、逆序或越界偏移以及未对齐的数据类型切片。
- 经由 `MmapFile`（`MAP_PRIVATE | PROT_READ`）只读映射文件，零外部 crate 依赖。
- 在 `GgufFile` 中强制执行 `general.alignment`（默认 `32` 字节）与带边界检查的 `raw.get(start..end)` 读取。
:::

---

## 3. `synop-io` 中的精确校验规则

两个解析器在返回任何张量句柄之前都会以 `IoError::InvalidFormat` 快速失败。

:::steps
#### 1. 无堆复制地以只读方式映射文件
`load_safetensors()` 通过 `MmapFile::open()` 打开检查点，在 Unix 上以 `PROT_READ | MAP_PRIVATE` 映射页（在非 Unix 目标上使用回退读取路径）。

#### 2. 校验 Safetensors v1 头部、JSON 模式与字节整除性
`deserialize_safetensors()` 拒绝小于 `8` 字节的文件，校验 `8 + header_len <= bytes.len()`，验证 UTF-8 并用 `JsonCursor` 解析条目（跳过 `"__metadata__"`）。每个张量必须提供 `dtype`、`shape` 与 `data_offsets`，并满足 `off.len() == 2`、`off[0] <= off[1]` 以及 `end <= payload.len()`。

#### 3. 校验 GGUF v3 魔数、版本、元数据标签与对齐
`GgufFile::parse()` 检查 4 字节魔数 `b"GGUF"` 并将版本限制为 `2` 或 `3`。校验每个元数据值标签（`0`–`12`），通过 `saturating_mul` 计算 `numel`，将 `data_section_offset` 向上对齐至 `general.alignment`（默认 `32`），并确认 `data_section_offset <= raw.len()`。

#### 4. 在正确层级应用数值有限性检查
`synop-io` 不会静默改写原始权重块中的 `NaN` 或 `Inf` 字节。配置与转换流水线在 `synop-translate` 中执行显式 `is_finite()` 检查，而线上执行则通过 `synop-compute` 中的 4 字节 `DeviceNumericStatus` 锁存器监测异常。
:::

---

## 4. 二进制布局与支持的数据类型矩阵

:::details Safetensors v1 &amp; GGUF v3 规范（`safetensors.rs` &amp; `gguf.rs`）
| 格式 | 字段 / 类型 | 常量 / 规则 | SynOP 处理方式 |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | 头部前缀 | `8` 字节小端 `u64` | 拒绝 `< 8` 字节或 `8 + header_len > bytes.len()`。 |
| Safetensors v1 | 头部主体 | UTF-8 JSON 对象 | 由零依赖 `JsonCursor` 解析；跳过 `"__metadata__"`。 |
| Safetensors v1 | 张量条目 | `dtype`、`shape`、`data_offsets` | 检查 `off.len() == 2`、`off[0] <= off[1]`、`end <= payload.len()`。 |
| Safetensors v1 | `F32` / `BF16` / `F16` | 字节长度 `% 4 == 0` / `% 2 == 0` | 原生上传 `F32` 与 `BF16`；通过 `F16::from_bits().to_f32()` 将 `F16` 解码为 `F32`。 |
| GGUF v3 | 魔数 / 版本 | `b"GGUF"`，版本 `2` 或 `3` | 不匹配时以 `IoError::InvalidFormat` 快速失败。 |
| GGUF v3 | 对齐 | `general.alignment`（默认 `32`B） | `data_section_offset = r.pos.div_ceil(alignment) * alignment`。 |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | 标签 `0`、`1`、`30` | 映射为 `StorageFormat::Dense`（`F32`、`F16`、`BF16`）。 |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | 标签 `2`、`8`（`32` 元素/块） | `18` 字节/块（`Q4_0`），`34` 字节/块（`Q8_0`）。 |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | 标签 `12`、`13`、`14`（`256` 元素/块） | 每个超级块 `144` / `176` / `210` 字节。 |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | 标签 `16`（`256` 元素/块） | 每个超级块 `66` 字节；映射为 `QuantScheme::GgufIq2Xxs`。 |
:::
