# Zero-Pickle Checkpoints: Safetensors v1 and GGUF v3

:::tldr
- **Goal** | Understand why Python `pickle`/`torch.load` executes arbitrary code on load and how `synop-io` parses Safetensors v1 and GGUF v3 headers in pure Rust with strict bounds and alignment checks.
- **Pipeline** | `MmapFile::open` (`MAP_PRIVATE | PROT_READ`) -> header length / magic / version check -> bounds &amp; alignment validation -> zero-copy slice or `DenseTensor` upload
- **Guarantee** | Zero external dependencies in `synop-io`, zero executable deserialization opcodes, read-only `mmap` parsing, and explicit separation of format bounds checks from numeric finiteness checks.
:::

---

## 1. Why `pickle` and `torch.load` Are a Security Liability

Standard PyTorch `.pt`/`.bin` checkpoints serialize Python objects using the `pickle` virtual machine. Loading an untrusted file runs arbitrary Python bytecode through opcodes like `REDUCE` and `GLOBAL` before a single weight tensor reaches the model.

Safe formats separate static metadata from raw numeric bytes. `synop-io` implements both official **Safetensors v1** and **GGUF v3** directly in pure Rust with zero external crates and zero script interpreters.

:::cards
@card [MMAP] `MmapFile` (`synop-io/src/mmap.rs`)
Opens checkpoint files read-only using POSIX `mmap(PROT_READ, MAP_PRIVATE)` with zero external crates. Exposes an immutable `&[u8]` slice directly from the OS page cache without duplicating gigabytes of weights on the heap.

@card [SAFETENSORS] `safetensors.rs` (v1)
Reads an 8-byte little-endian `header_len`, validates UTF-8 and bounds, and parses the JSON header with a minimal recursive-descent `JsonCursor`. Checks offset ordering and dtype byte-size divisibility (`% 4` for `F32`, `% 2` for `BF16`/`F16`).

@card [GGUF] `gguf.rs` (v3)
Parses `llama.cpp` GGUF magic (`b"GGUF"`), versions `2`–`3`, typed KV metadata, tensor descriptors, and `general.alignment` (default `GGUF_DEFAULT_ALIGNMENT = 32`). Returns zero-copy `&[u8]` views via `GgufFile::tensor_bytes()`.

@card [NUMERICS] Finiteness Boundary
`synop-io` strictly validates binary format bounds, UTF-8, and alignment while preserving raw tensor bits. Explicit `is_finite()` validation runs in `synop-translate` config/weight checks, and runtime `NaN`/`Inf` detection latches inside `DeviceNumericStatus` (`synop-compute`).
:::

```mermaid
flowchart TD
    subgraph FILE["Checkpoint File on Disk"]
        ST["Safetensors v1 (.safetensors)<br/>8B u64 LE len + UTF-8 JSON + raw payload"]:::copper
        GG["GGUF v3 (.gguf)<br/>'GGUF' + ver + KVs + tensor table + aligned blob"]:::copper
    end

    subgraph IO["synop-io Pure-Rust Parser (0 External Deps)"]
        MM["MmapFile::open()<br/>PROT_READ | MAP_PRIVATE"]:::teal
        SC["deserialize_safetensors()<br/>JsonCursor + bounds + % 4 / % 2 checks"]:::teal
        GC["GgufFile::parse()<br/>magic/ver + general.alignment (32B) + bounds"]:::teal
    end

    subgraph VER["Downstream Execution &amp; Numeric Safety"]
        DT["DenseTensor Upload<br/>(F32 / BF16 / F16 -&gt; F32)"]
        TR["synop-translate Verification<br/>is_finite() on config &amp; weights"]
        LAT["DeviceNumericStatus (4B AtomicU32)<br/>Runtime NaN / +Inf / -Inf latch"]
    end

    ST --> MM
    GG --> MM
    MM --> SC --> DT
    MM --> GC -->|"tensor_bytes() zero-copy slice"| DT
    DT --> TR
    DT --> LAT
```

---

## 2. Format Safety Comparison

A checkpoint loader should treat every byte on disk as untrusted input. Rejecting malformed offsets or unknown tags beats executing hidden constructor functions every time.

:::compare
@col bad Python `pickle` / `torch.load`
- Embeds a stack-based bytecode VM (`REDUCE`, `GLOBAL`) that runs arbitrary code on load.
- Requires Python runtime and object reconstruction before tensor bytes can be inspected.
- Encourages full-file heap copies and opaque nested object graphs.
- Unsafe to load community checkpoints without external sandboxing.

@col good Pure-Rust Safetensors v1 &amp; GGUF v3 (`synop-io`)
- Declarative binary headers contain only names, shapes, dtypes, and byte offsets—zero code execution.
- Rejects truncated files, invalid UTF-8, `u64` parse overflows, reversed or out-of-bounds offsets, and misaligned dtype slices.
- Maps files read-only via `MmapFile` (`MAP_PRIVATE | PROT_READ`) with zero external crate dependencies.
- Enforces `general.alignment` (`32` bytes default) and bounds-checked `raw.get(start..end)` reads in `GgufFile`.
:::

---

## 3. Exact Validation Rules in `synop-io`

Both parsers fail fast with `IoError::InvalidFormat` before returning any tensor handle.

:::steps
#### 1. Map the file read-only without heap duplication
`load_safetensors()` opens the checkpoint via `MmapFile::open()`, mapping pages with `PROT_READ | MAP_PRIVATE` on Unix (with a fallback read path on non-Unix targets).

#### 2. Verify Safetensors v1 header, JSON schema, and byte divisibility
`deserialize_safetensors()` rejects files under `8` bytes, verifies `8 + header_len <= bytes.len()`, validates UTF-8, and parses entries with `JsonCursor` (skipping `"__metadata__"`). Each tensor must supply `dtype`, `shape`, and `data_offsets` with `off.len() == 2`, `off[0] <= off[1]`, and `end <= payload.len()`.

#### 3. Verify GGUF v3 magic, version, metadata tags, and alignment
`GgufFile::parse()` checks the 4-byte `b"GGUF"` magic and restricts versions to `2` or `3`. It validates every metadata value tag (`0`–`12`), computes `numel` via `saturating_mul`, rounds `data_section_offset` up to `general.alignment` (default `32`), and confirms `data_section_offset <= raw.len()`.

#### 4. Apply numeric finiteness checks at the right layer
`synop-io` does not silently rewrite `NaN` or `Inf` bytes inside raw weight blobs. Config and translation pipelines run explicit `is_finite()` checks in `synop-translate`, while live execution monitors anomalies through the 4-byte `DeviceNumericStatus` latch in `synop-compute`.
:::

---

## 4. Binary Layout and Supported Dtype Matrix

:::details Safetensors v1 &amp; GGUF v3 Specifications (`safetensors.rs` &amp; `gguf.rs`)
| Format | Field / Type | Constant / Rule | SynOP Handling |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | Header prefix | `8` bytes LE `u64` | Rejects `< 8` bytes or `8 + header_len > bytes.len()`. |
| Safetensors v1 | Header body | UTF-8 JSON object | Parsed by zero-dependency `JsonCursor`; skips `"__metadata__"`. |
| Safetensors v1 | Tensor entry | `dtype`, `shape`, `data_offsets` | Checks `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()`. |
| Safetensors v1 | `F32` / `BF16` / `F16` | Byte len `% 4 == 0` / `% 2 == 0` | Uploads `F32` &amp; `BF16` natively; decodes `F16` to `F32` via `F16::from_bits().to_f32()`. |
| GGUF v3 | Magic / Version | `b"GGUF"`, version `2` or `3` | Fails fast with `IoError::InvalidFormat` on mismatch. |
| GGUF v3 | Alignment | `general.alignment` (default `32`B) | `data_section_offset = r.pos.div_ceil(alignment) * alignment`. |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | Tags `0`, `1`, `30` | Mapped to `StorageFormat::Dense` (`F32`, `F16`, `BF16`). |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | Tags `2`, `8` (`32` elem/block) | `18` bytes/block (`Q4_0`), `34` bytes/block (`Q8_0`). |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | Tags `12`, `13`, `14` (`256` elem/block) | `144` / `176` / `210` bytes per super-block. |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | Tag `16` (`256` elem/block) | `66` bytes per super-block; mapped to `QuantScheme::GgufIq2Xxs`. |
:::
