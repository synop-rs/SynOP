# What Is OS PAL and Dynamic `dlopen`?

:::tldr
- **Goal** | Learn how `synop_hal::pal` isolates OS calls behind runtime `dlopen`/`dlsym`, detects `fork()`, and blocks ZIP-slip path attacks.
- **Pipeline** | `LibrarySearchPolicy` -> `DynamicLib::open` -> `DriverProbeSpec::probe` -> `SymbolResolver` -> `ForkEpochStamp`
- **Guarantee** | Zero compile-time vendor SDK links, zero CWD DLL hijacking, RFC 1857 drop-safe `dlclose`, and 0-byte `PathNormalizer`.
:::

---

## 1. What Is an OS PAL?

An **OS Platform Abstraction Layer (PAL)** is the thin boundary between SynOP and raw operating-system APIs. In `synop-hal`, `loader.rs` contains zero `#[cfg(target_os)]` branches and delegates every OS call to `OsPal` in `backend.rs`.

This split keeps driver loading, symbol resolution, and path checks identical across Linux, Windows, and macOS. Missing GPU drivers return a typed `DriverProbeResult::NotInstalled` value instead of crashing startup.

:::cards
@card [MODULE 037] `OsPal` & `ForkEpochStamp`
Wraps POSIX `dlopen`/`dlsym`/`dlclose`/`dlerror` with zero external crates. Stores `(pid: u32, epoch: u64)` in `ForkEpochStamp` to catch post-`fork()` child processes.

@card [MODULE 040] `DynamicLib` & `RawSymbolPtr`
Owns the `RawLibHandle` via RAII and resolves symbols as `!Send + !Sync` `RawSymbolPtr` values. `transmute_fn` asserts function-pointer size and alignment at compile time.

@card [PROBE] `DriverProbeSpec` & `SymbolResolver`
Runs a single-open, TOCTOU-free probe over OS-specific candidate names. Checks required symbols and `min_abi_version` before moving `Arc<DynamicLib>` into `Found`.

@card [FIREWALL] `PathNormalizer` (0B ZST)
Rejects path traversal, backslashes, drive colons, control bytes, symlinks, and Windows reserved names (`CON`..`LPT9`). Enforces a 4096-byte relative path cap.
:::

```mermaid
flowchart TD
    subgraph UPPER["Caller Layer (Zero cfg(target_os))"]
        SPEC["DriverProbeSpec::probe()<br/>candidates + required_symbols + min_abi_version"]:::copper
        PATH["Archive / Plugin Loader<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal (OS Firewall)"]
        POL["LibrarySearchPolicy<br/>SystemOnly / SystemAndBundled / ExplicitAbsPathOnly"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>RAII RawLibHandle + RawSymbolPtr"]:::teal
        FORK["ForkEpochStamp<br/>pid: u32 + epoch: u64"]:::teal
        OS["OsPal (backend.rs)<br/>POSIX dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["Safe Runtime Outcomes"]
        FOUND["DriverProbeResult::Found<br/>Arc&lt;DynamicLib&gt; + path + abi_version"]
        NONE["DriverProbeResult::NotInstalled<br/>Clean CPU Fallback"]
        BAD["DriverProbeResult::IncompatibleAbi<br/>missing_symbol or old ABI"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 2. Why Runtime `dlopen` Beats Compile-Time SDK Linking

Static or build-time SDK linking forces every build host to install multi-gigabyte vendor toolkits. Worse, a binary linked against `libcuda.so.1` fails inside the OS dynamic linker before `main()` runs on CPU-only machines.

Runtime `dlopen` and `dlsym` defer driver discovery until execution. One pure-Rust binary builds without CUDA, ROCm, Vulkan, or TPU SDKs and adapts to whatever silicon exists at launch.

:::compare
@col bad Compile-Time Vendor SDK Linking
- Requires CUDA, ROCm, or vendor SDKs on every developer laptop and CI runner.
- Needs separate binaries or wheels for CPU-only, CUDA 12.x, and ROCm targets.
- Missing driver aborts startup before application error handling runs.
- Unchecked `dlclose` order can unload shared libraries while GPU contexts still execute.

@col good SynOP Runtime `dlopen` / `dlsym` (`synop_hal::pal`)
- Compiles one binary with zero vendor SDK toolkits installed.
- `DriverProbeSpec::probe()` opens a candidate once and returns `Found`, `NotInstalled`, or `IncompatibleAbi`.
- `LibrarySearchPolicy` blocks current-working-directory DLL hijacking by default.
- Placing `_lib: Arc<DynamicLib>` as the last vtable field guarantees GPU contexts drop before `dlclose` (RFC 1857).
:::

---

## 3. Guarding `fork()` and Blocking ZIP-Slip

Two OS-level bugs silently corrupt ML runtimes: inheriting live GPU contexts across Unix `fork()`, and extracting malicious model archives outside the target directory.

Python `multiprocessing` defaults to `fork()` on Linux. A forked child copies parent driver handles that now belong to the wrong process, causing hangs or corrupted GPU memory.

`ForkEpochStamp::current()` snapshots `(std::process::id(), pid as u64)` when a context is created. Calling `verify_current()` compares the live PID and epoch, returning `Err((old_epoch, cur_epoch))` if a fork occurred.

```mermaid
sequenceDiagram
    autonumber
    participant Parent as Parent Process (PID 100)
    participant Pal as OsPal / DynamicLib
    participant Child as Forked Worker (PID 101)
    participant Zip as PathNormalizer (0B ZST)

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing.fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — stale GPU handle blocked
    Note over Child,Zip: Before loading sidecar plugins or archives:
    Child->>Zip: join_confined(base_dir, "../../evil.so")
    Zip-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. Enforce `LibrarySearchPolicy` before opening
`DynamicLib::open` rejects interior NUL bytes (`LoaderError::InteriorNul`). Under `ExplicitAbsPathOnly`, relative names fail with `LoaderError::PolicyViolation`.

#### 2. Probe once to eliminate TOCTOU races
`DriverProbeSpec::probe()` calls `DynamicLib::open_arc`, verifies every `required_symbol`, and runs `abi_probe_fn` on that same handle. No second path lookup or reopen occurs.

#### 3. Order vtable fields for RFC 1857 drop safety
Rust drops struct fields from first to last. Every `*ApiVTable` stores `_lib: Arc<DynamicLib>` as its **last** field so driver handles drop before `dlclose`.

#### 4. Validate archive entries and explicit paths with `PathNormalizer`
`validate_archive_entry` blocks empty strings, paths over 4096 bytes, bytes `< 0x20`, `\`, `:`, leading `/`, `.`, `..`, trailing `.`/` `, and Windows reserved stems (`CON`–`LPT9`). `join_confined` then rejects existing symlinks or reparse points (`LoaderError::SymlinkEscape`).
:::

---

## 4. API & Security Policy Reference

:::details `LibrarySearchPolicy`, `PalError`, and `LoaderError` Matrix
| Type / Variant | Size / Rule | Purpose |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8` (`0`) | Loads only from OS system library paths; blocks CWD hijacking. |
| `LibrarySearchPolicy::SystemAndBundled` | `u8` (`1`) | Permits system paths and bundled sidecar directories. |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8` (`2`) | Requires canonicalized absolute path via `validate_explicit_library_path`. |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | `!Send + !Sync` symbol pointer; compile-time size/align assert in `transmute_fn`. |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | Detects `fork()` when `cur.pid != self.pid` or `cur.epoch != self.epoch`. |
| `PathNormalizer` | `0 B` ZST | Blocks ZIP-slip (`..`, `\`, `:`, leading `/`, control bytes, `CON`–`LPT9`, symlinks). |
| `PalError` | `24 B` (`Copy`) | OS-level error enum: `NotFound`, `SymbolNotFound`, `PermissionDenied`, `InvalidArgument`, `OsRaw`. |
| `LoaderError` | `Display + Error + Send + Sync` | Loader error enum covering `LibraryNotFound`, `LoadFailed`, `SymbolNotFound`, `IncompatibleAbi`, `PolicyViolation`, `PathTraversal`, `SymlinkEscape`, `InteriorNul`, `InvalidUtf8Path`. |
:::
