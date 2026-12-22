# 零 Pickle 检查点：Safetensors v1 与 GGUF v3

:::tldr
- **解决的问题** | PyTorch 的 `.pt`/`.bin` 检查点内部携带 Python `pickle` 虚拟机字节码，仅加载模型权重就可能触发任意代码执行（RCE）安全漏洞；同时，将数十 GB 权重整块拷贝进堆内存会导致加载耗时与 RAM 占用飙升。
- **统一设计** | `synop-io` 不依赖任何外部库或脚本解释器，以纯 Rust 实现 **Safetensors v1** 与 **GGUF v3** 解析器与写入器；通过只读 POSIX `mmap`（`PROT_READ | MAP_PRIVATE`）映射文件，并对头部边界、对齐与偏移量进行严格校验。
- **运行时与语言支持** | 可执行的反序列化操作码为 0 个，暴露零拷贝 `&[u8]` 切片视图（`GgufFile::tensor_bytes`），将格式校验层与运行时数值安全（`DeviceNumericStatus`）彻底解耦，并在 **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23** 6 种开发语言间对等支持。
:::

---

## 1. 预备核心术语

- **`pickle` 反序列化攻击（Arbitrary Code Execution）**：Python `pickle` 并非纯数据格式，而是一台基于栈的虚拟机。当 `torch.load()` 读取不可信的 `.pt`/`.bin` 文件时，在权重真正加载进模型之前，`REDUCE`、`GLOBAL` 等指令就可能执行系统 Shell 调用等任意代码。
- **内存映射（`mmap`）**：与其调用 `read()` 将磁盘文件整个拷贝进堆内存，不如将其映射到操作系统虚拟地址空间，按需读取真正访问的页面。使用 `PROT_READ | MAP_PRIVATE` 标志打开可防止误改原始文件并与其他进程共享 OS 页缓存。
- **零拷贝切片（`&[u8]`）**：仅校验映射文件区域内的偏移量与长度后直接返回字节视图的做法。加载数 GB 权重时可避免多余的临时缓冲区拷贝，将启动延迟降至最低。
- **内存对齐（`Alignment`，如 32 字节）**：为使 SIMD（`AVX2`/`NEON`）与 GPU DMA 能够高效读取，将张量数据的起始偏移量对齐到特定字节倍数（GGUF 默认 `32` 字节）的规则。
- **量化超级块（Super-block）**：像 GGUF 的 `Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS` 格式一样，将 `256` 个元素打包为一组并连同缩放因子与零点一起压缩存储的固定大小二进制布局。

---

## 2. 常见问题与 SynOP 的解决思路

模型权重加载器在工程实践中最容易在 3 个地方翻车：

1. **社区检查点的安全隐患**：从 Hugging Face 等平台下载的 `.pt`/`.bin` 文件可能暗藏恶意 `pickle` 载荷。类似 `weights_only=True` 的修补选项在旧版本或自定义类场景下极易失效。
2. **恶意或损坏的二进制头引发内存错误**：截断文件、`u64` 长度溢出、反转偏移（`start > end`）、非法 UTF-8 字符串，或不符合 `dtype` 字节倍数的切片（例如 5 字节的 `F32`），都会导致解析器崩溃或位解释错乱。
3. **混淆加载层与数值校验层职责**：若解析器擅自将 `NaN`/`Inf` 覆盖为 `0`，反而会掩盖原始模型异常或量化损坏，使调试无从下手。

SynOP 在 `synop-io` 中通过声明式解析层解决上述问题：
- **从根源排除代码执行路径**：仅原生解析只包含元数据头（名称、形状、dtype、偏移量）与原始数值字节的 Safetensors v1 与 GGUF v3。
- **零依赖严格边界校验**：不引入外部 JSON crate，采用内置递归下降 `JsonCursor`（`safetensors.rs`）和二进制读取器（`gguf.rs`）校验所有长度、偏移、对齐与标签；任何违规均立即返回 `IoError::InvalidFormat`。
- **分层职责隔离**：`synop-io` 完整保留原始位并只负责格式完整性；显式 `is_finite()` 检查由 `synop-translate` 转换管线承担，运行时 `NaN`/`Inf` 监控由 `synop-compute` 的 4 字节 `DeviceNumericStatus` 锁存器负责。

---

## 3. 核心架构

:::cards
- **`MmapFile`（`synop-io/src/mmap.rs`）** | 无外部依赖的 POSIX `mmap(PROT_READ, MAP_PRIVATE)` 只读映射（非 Unix 平台回退至文件读取），无需堆拷贝即可暴露数 GB 检查点
- **Safetensors v1（`safetensors.rs`）** | 解析与序列化 8B LE `header_len` + UTF-8 JSON（`JsonCursor`）+ 原始载荷（`serialize_safetensors_with_metadata`、`load_safetensors`），校验 `F32` `% 4` 与 `BF16`/`F16` `% 2` 字节对齐
- **GGUF v3（`gguf.rs`）** | 支持 `b"GGUF"` 魔数、版本 `2`/`3`、KV 元数据标签（`0`~`12`）、`general.alignment`（默认 `32B`）及量化张量（`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`）的解析（`GgufFile`）与生成（`GgufWriter`）
- **数值安全边界联动** | `synop-io` 保留原始位 → `synop-translate` 在转换期执行 `is_finite()` 校验 → `DeviceNumericStatus`（4B `AtomicU32`）锁存运行时 `NaN`/`Inf`
:::

```mermaid
flowchart TD
    ST["Safetensors v1 (.safetensors): 8B 长度 + JSON + 载荷"]:::copper
    GG["GGUF v3 (.gguf): GGUF 魔数 + KV + 张量表 + 32B 对齐"]:::copper
    MM["MmapFile::open() (PROT_READ | MAP_PRIVATE)"]:::teal
    SC["deserialize_safetensors(): JsonCursor + 边界与对齐校验"]:::teal
    GC["GgufFile::parse(): 魔数/版本 + general.alignment(32B)"]:::teal
    DT["上传 DenseTensor (零拷贝切片视图)"]:::copper
    TR["synop-translate: 配置与权重 is_finite() 校验"]:::slate
    LAT["DeviceNumericStatus (4B): 运行时 NaN/Inf 锁存器"]:::slate

    ST --> MM
    GG --> MM
    MM --> SC
    MM --> GC
    SC --> DT
    GC --> DT
    DT --> TR
    DT --> LAT
```

---

## 4. 与传统方案的差异

:::compare
- **Python `pickle` / `torch.load`** | 内嵌可在加载阶段执行任意代码的字节码虚拟机（`REDUCE`、`GLOBAL`），依赖 Python 运行时与不透明对象重建，加载社区检查点时安全风险极高。
- **纯 Rust `synop-io`（Safetensors v1 · GGUF v3）** | 可执行操作码为 0 个，零外部 crate 依赖。在 `MmapFile` 只读映射之上，对截断文件、UTF-8 错误、整数溢出、反转偏移及未对齐切片一律立刻返回 `IoError::InvalidFormat` 拒收。
:::

---

## 5. 执行流程与 6 种开发语言映射

:::steps
1. **只读内存映射**：调用 `load_safetensors()` 或 `MmapFile::open()` 打开文件，并以 `PROT_READ | MAP_PRIVATE` 接入 OS 页缓存。
2. **Safetensors v1 头部校验**：确认文件至少 `8` 字节、`8 + header_len <= bytes.len()` 且头部为合法 UTF-8 JSON 后，逐个校验张量的 `dtype`·`shape`·`data_offsets`（`off.len() == 2`、`off[0] <= off[1]`、`end <= payload.len()`）及字节倍数对齐。
3. **GGUF v3 头部与对齐校验**：校验 `b"GGUF"` 魔数与版本号（`2` 或 `3`）、元数据标签（`0`~`12`）、基于 `saturating_mul` 的 `numel` 以及按 `general.alignment`（默认 `32B`）向上对齐的数据段偏移（`data_section_offset <= raw.len()`），随后由 `tensor_bytes()` 返回零拷贝切片。
4. **量化/精度映射并移交执行层**：通过 `ggml_type_to_storage_format()` 判定 `Dense`（`F32`/`F16`/`BF16`）或量化块（`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`），上传至目标设备并在转换/运行时阶段继续执行有限性检查。
5. **6 种开发语言对等调用**：检查点解析、序列化及数据加载器（`ParallelDataLoader`）均通过 C99 ABI（`synop_c_io.h`）向 **Rust · Python（`synop.io`） · TypeScript（`synop-node`） · C99/C++20（`synop/io.hpp`） · C#/Unity（`SynOP.Io`） · Java 23（`rs.synop.io`）** 提供一致接口。
:::

---

## 6. 当前限制与注意事项

- **支持的格式范围**：`synop-io` 的零 Pickle 解析器专注于官方 Safetensors v1 与 GGUF v2/v3，不直接读取历史遗留的 PyTorch `.pt`/`.bin`（pickle）文件。基本原则是在 `synop-translate` 管线中先转换为安全的 Safetensors 再加载。
- **非 Unix `mmap` 回退**：Unix 平台使用原生 `PROT_READ | MAP_PRIVATE` 的 `mmap`，非 Unix 目标平台则回退至标准文件读取缓冲区，加载大型检查点时会占用堆内存。
- **原始 `F16` 处理**：Safetensors v1 中的 `F32` 与 `BF16` 走原生上传路径；`F16` 在部分平台上可能经过 `F16::from_bits().to_f32()` 解码路径。

---

:::details 实现规范（Safetensors v1 与 GGUF v3 二进制规格）

| 格式 | 字段 / 类型 | 常量 / 校验规则 | SynOP 处理方式 |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | 头部前缀 | `8B` LE `u64` | `< 8B` 或 `8 + header_len > bytes.len()` 时立即拒收 |
| Safetensors v1 | 头部正文 | UTF-8 JSON 对象 | 零依赖 `JsonCursor` 解析（跳过 `"__metadata__"`） |
| Safetensors v1 | 张量条目 | `dtype`, `shape`, `data_offsets` | `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()` |
| Safetensors v1 | `F32` / `BF16` / `F16` | 长度 `% 4 == 0` / `% 2 == 0` | 字节倍数不匹配时返回 `IoError::InvalidFormat` |
| GGUF v3 | 魔数 / 版本 | `b"GGUF"`，版本 `2` 或 `3` | 不匹配时返回 `IoError::InvalidFormat` |
| GGUF v3 | 对齐 | `general.alignment`（默认 `32B`） | `data_section_offset = r.pos.div_ceil(alignment) * alignment` |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | 标签 `0`、`1`、`30` | 映射为 `StorageFormat::Dense` |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | 标签 `2`、`8`（`32` 元素/块） | 每块 `18B`（`Q4_0`）、`34B`（`Q8_0`） |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | 标签 `12`、`13`、`14`（`256` 元素/块） | 每超级块 `144B` / `176B` / `210B` |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | 标签 `16`（`256` 元素/块） | 每超级块 `66B`，`QuantScheme::GgufIq2Xxs` |
:::
