# Zero-Pickle Checkpoints: Safetensors v1 and GGUF v3

:::tldr
- **Problem Solved** | PyTorch `.pt`/`.bin` checkpoints embed Python `pickle` VM bytecode, exposing remote code execution (RCE) vulnerabilities simply by loading model weights. Copying tens of gigabytes of weights onto the heap also blows up load time and RAM footprint.
- **Unified Design** | `synop-io` implements **Safetensors v1** and **GGUF v3** parsers and writers in pure Rust with zero external dependencies and no script interpreter. Files are mapped read-only via POSIX `mmap` (`PROT_READ | MAP_PRIVATE`) and strictly validated for header bounds, alignment, and offsets.
- **Runtime & Language Support** | Zero executable deserialization opcodes, zero-copy `&[u8]` slice exposure (`GgufFile::tensor_bytes`), clean separation between format validation and runtime numeric safety (`DeviceNumericStatus`), and equal support across **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23**.
:::

---

## 1. Key Terms to Know First

- **`pickle` Deserialization Attack (Arbitrary Code Execution)**: Python `pickle` is not a passive data format—it is a stack-based virtual machine. When `torch.load()` reads an untrusted `.pt`/`.bin` file, opcodes such as `REDUCE` and `GLOBAL` can invoke shell commands or arbitrary code before any weights reach the model.
- **Memory Mapping (`mmap`)**: Instead of copying an entire file from disk into the heap with `read()`, the file is mapped into the process's virtual address space so pages load on demand. Opening with `PROT_READ | MAP_PRIVATE` prevents accidental writes back to disk and lets processes share the OS page cache.
- **Zero-Copy Slice (`&[u8]`)**: Validates a mapped file region's offset and byte length and returns a borrowed byte view directly. Avoiding redundant temporary buffers minimizes load latency for multi-gigabyte checkpoints.
- **Memory Alignment (e.g., 32 bytes)**: Aligns tensor payload start offsets to a fixed byte multiple (GGUF defaults to `32` bytes) so SIMD (`AVX2`/`NEON`) instructions and GPU DMA engines can read efficiently.
- **Quantized Super-Block**: A fixed-size binary layout—such as GGUF's `Q4_K`, `Q5_K`, `Q6_K`, and `IQ2_XXS`—that packs `256` elements together alongside shared scales and zero points.

---

## 2. The Problem and SynOP's Approach

Model weight loaders typically fail in three ways:

1. **Supply-chain security risk in community checkpoints**: `.pt`/`.bin` weights fetched from Hugging Face or elsewhere can hide malicious `pickle` payloads. Mitigation flags like `weights_only=True` are brittle across older versions and custom classes.
2. **Memory corruption from malformed or hostile binary headers**: Truncated files, `u64` length overflows, inverted offsets (`start > end`), invalid UTF-8 strings, or byte lengths misaligned to the tensor `dtype` (e.g., a 5-byte `F32` slice) cause crashes or silent bit misinterpretation.
3. **Conflating format parsing with numeric validation**: Silently replacing `NaN`/`Inf` with `0` inside the loader hides corrupted source weights or broken quantization, making downstream bugs nearly impossible to diagnose.

SynOP solves these issues through declarative parsing in `synop-io`:
- **No code-execution path**: Only Safetensors v1 and GGUF v3—formats containing strictly headers (names, shapes, dtypes, offsets) and raw numeric bytes—are parsed natively.
- **Zero-dependency strict bounds checking**: A built-in recursive-descent `JsonCursor` (`safetensors.rs`) and binary reader (`gguf.rs`) validate every length, offset, alignment, and type tag with no external JSON crate, returning `IoError::InvalidFormat` on any violation.
- **Clean layer separation**: `synop-io` preserves raw bits and enforces format integrity only; explicit `is_finite()` checks run in the `synop-translate` conversion pipeline, and runtime `NaN`/`Inf` detection is handled by `synop-compute`'s 4-byte `DeviceNumericStatus` latch.

---

## 3. Core Architecture

:::cards
- **`MmapFile` (`synop-io/src/mmap.rs`)** | Dependency-free POSIX `mmap(PROT_READ, MAP_PRIVATE)` read-only mapping (with buffered file-read fallback on non-Unix targets). Exposes multi-GB checkpoints without heap copies
- **Safetensors v1 (`safetensors.rs`)** | Parses and writes 8B LE `header_len` + UTF-8 JSON (`JsonCursor`) + raw payload (`serialize_safetensors_with_metadata`, `load_safetensors`). Enforces `F32` `% 4` and `BF16`/`F16` `% 2` alignment
- **GGUF v3 (`gguf.rs`)** | Parses (`GgufFile`) and emits (`GgufWriter`) `b"GGUF"` magic, versions `2`/`3`, KV metadata tags `0`–`12`, `general.alignment` (default `32B`), and quantized tensors (`Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`)
- **Numeric Safety Handoff** | `synop-io` preserves raw bits → `synop-translate` checks `is_finite()` during conversion → `DeviceNumericStatus` (4B `AtomicU32`) latches runtime `NaN`/`Inf`
:::

```mermaid
flowchart TD
    ST["Safetensors v1 (.safetensors): 8B length + JSON + payload"]:::copper
    GG["GGUF v3 (.gguf): GGUF magic + KV + tensor table + 32B align"]:::copper
    MM["MmapFile::open() (PROT_READ | MAP_PRIVATE)"]:::teal
    SC["deserialize_safetensors(): JsonCursor + bounds & alignment checks"]:::teal
    GC["GgufFile::parse(): magic/version + general.alignment(32B)"]:::teal
    DT["DenseTensor upload (zero-copy slice view)"]:::copper
    TR["synop-translate: config & weight is_finite() check"]:::slate
    LAT["DeviceNumericStatus (4B): runtime NaN/Inf latch"]:::slate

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

## 4. Comparison with Conventional Approaches

:::compare
- **Python `pickle` / `torch.load`** | Embeds an executable bytecode VM (`REDUCE`, `GLOBAL`) triggered during deserialization. Depends on a Python runtime and opaque object reconstruction, carrying high security risk for community checkpoints.
- **Pure Rust `synop-io` (Safetensors v1 · GGUF v3)** | Contains zero executable opcodes and zero external crate dependencies. Over read-only `MmapFile` mappings, truncated files, invalid UTF-8, overflows, inverted offsets, and misaligned slices are immediately rejected with `IoError::InvalidFormat`.
:::

---

## 5. Execution Flow and 6-Language Mapping

:::steps
1. **Read-only mapping**: Open the file via `load_safetensors()` or `MmapFile::open()` using `PROT_READ | MAP_PRIVATE` to share the OS page cache.
2. **Safetensors v1 header validation**: Verify that the file is at least `8` bytes long, `8 + header_len <= bytes.len()`, and the header is valid UTF-8 JSON; then validate every tensor's `dtype`, `shape`, `data_offsets` (`off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()`), and byte-width multiple.
3. **GGUF v3 header and alignment validation**: Check `b"GGUF"` magic, version (`2` or `3`), metadata tags (`0`–`12`), `saturating_mul`-guarded `numel`, and `general.alignment` (default `32B`) rounded offset (`data_section_offset <= raw.len()`), returning a zero-copy slice from `tensor_bytes()`.
4. **Precision mapping and handoff**: Map each tensor to `Dense` (`F32`/`F16`/`BF16`) or quantized blocks (`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`) via `ggml_type_to_storage_format()`, upload to the device, and continue finiteness checks at conversion and runtime layers.
5. **Call identically from all 6 development languages**: Checkpoint parsing, serialization, and data loading (`ParallelDataLoader`) are exposed through the C99 ABI (`synop_c_io.h`) across **Rust · Python (`synop.io`) · TypeScript (`synop-node`) · C99/C++20 (`synop/io.hpp`) · C#/Unity (`SynOP.Io`) · Java 23 (`rs.synop.io`)**.
:::

---

## 6. Current Limitations and Caveats

- **Supported format scope**: `synop-io`'s zero-pickle loader targets official Safetensors v1 and GGUF v2/v3. Legacy PyTorch `.pt`/`.bin` (pickle) checkpoints are intentionally not parsed directly and should be converted to Safetensors via `synop-translate` first.
- **Non-Unix `mmap` fallback**: Unix targets use native `PROT_READ | MAP_PRIVATE` `mmap`, whereas non-Unix targets fall back to standard buffered file reads that consume heap memory for large checkpoints.
- **Raw `F16` path**: Safetensors v1 `F32` and `BF16` tensors follow native upload paths, while `F16` may decode through `F16::from_bits().to_f32()` depending on the platform.

---

:::details Implementation Specification (Safetensors v1 and GGUF v3 Binary Spec)

| Format | Field / Type | Constant / Validation Rule | SynOP Handling |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | Header prefix | `8B` LE `u64` | Reject immediately if `< 8B` or `8 + header_len > bytes.len()` |
| Safetensors v1 | Header body | UTF-8 JSON object | Parsed by zero-dependency `JsonCursor` (`"__metadata__"` skipped) |
| Safetensors v1 | Tensor entry | `dtype`, `shape`, `data_offsets` | `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()` |
| Safetensors v1 | `F32` / `BF16` / `F16` | Byte length `% 4 == 0` / `% 2 == 0` | Return `IoError::InvalidFormat` on misalignment |
| GGUF v3 | Magic / version | `b"GGUF"`, version `2` or `3` | Return `IoError::InvalidFormat` on mismatch |
| GGUF v3 | Alignment | `general.alignment` (default `32B`) | `data_section_offset = r.pos.div_ceil(alignment) * alignment` |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | Tags `0`, `1`, `30` | Mapped to `StorageFormat::Dense` |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | Tags `2`, `8` (`32` elements/block) | `18B` (`Q4_0`), `34B` (`Q8_0`) per block |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | Tags `12`, `13`, `14` (`256` elements/block) | `144B` / `176B` / `210B` per super-block |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | Tag `16` (`256` elements/block) | `66B` per super-block, `QuantScheme::GgufIq2Xxs` |
:::
