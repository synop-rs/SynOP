# OS PAL and Runtime `dlopen` Driver Loading

:::tldr
- **Problem Solved** | Linking vendor GPU SDKs at build time breaks builds and execution on machines without the SDK, while `fork()` and malicious archive paths cause runtime crashes and security incidents.
- **Execution Path** | Check search policy -> Single open (`dlopen`) -> Verify required symbols & ABI version -> Record `ForkEpochStamp` -> Validate path (`PathNormalizer`)
- **Runtime Cost** | `0 B` for the path-validation type; driver probing runs once at initialization, and a missing driver returns a CPU-fallback state instead of crashing.
:::

---

## 1. Core Terms to Know First

This section defines the OS and dynamic-loader terms used throughout this primer.

- **`OS PAL` (Operating System Platform Abstraction Layer)**: A thin layer that hides platform-specific file opening, library loading, and path rules across Linux, Windows, and macOS behind one common interface. Higher-level code calls the same functions without OS-specific conditional branches.
- **Dynamic linking and `dlopen` / `dlsym` / `dlclose`**:
  - **Build-time linking** binds external libraries such as `libcuda.so.1` when building the binary. If that file is missing on the target machine, the process exits before `main()` even runs.
  - **`dlopen`** is the OS function that opens a shared library (`.so`/`.dll`/`.dylib`) **at runtime**. **`dlsym`** looks up a function address by name inside the opened library, and **`dlclose`** unloads the library from memory once it is no longer needed.
- **`ABI` (Application Binary Interface)**: The binary contract (function names, argument sizes, struct layout, and version) that two compiled pieces of code must agree on to call each other and exchange data. If an older driver has an incompatible `ABI`, calling into it can immediately corrupt memory.
- **`TOCTOU` (Time-Of-Check to Time-Of-Use)**: A race-condition bug where a file is swapped between the moment it is **checked** and the moment it is actually **opened**. Checking symbols and versions directly on the already-opened handle eliminates this gap.
- **`fork()`**: A Linux/Unix system call that clones a running parent process to create a child process. This is the default behavior of Python `multiprocessing`; inheriting a live GPU driver handle across `fork()` causes process-ID mismatches, hangs, or memory corruption.
- **`CWD` Hijacking (Current Working Directory Hijacking)**: Placing a fake `libcuda.so` or `foo.dll` in the current working directory to trick a program into loading a malicious file instead of the official system driver.
- **Path Traversal / `ZIP-slip` and Symlinks**: A vulnerability in which archive or plugin entry names contain parent-directory segments (`..`) such as `../../evil.so` to overwrite or read files outside an allowed directory. A **symbolic link** points to another path, so following one without checking can escape the intended directory.
- **`RAII` (Resource Acquisition Is Initialization)**: A pattern that acquires a resource when an object is constructed and automatically releases it when the object goes out of scope (`Drop`). This prevents missed or out-of-order `dlclose` calls.

---

## 2. The Problem and SynOP's Approach

Directly linking GPU SDKs such as CUDA, ROCm, or Vulkan at build time forces every developer workstation and CI runner to install multi-gigabyte toolkits. Worse, on CPU-only machines the process dies with a dynamic-linker error before error-handling code can ever run.

SynOP isolates OS calls behind `OsPal` in `synop_hal::pal` and defers driver discovery and symbol loading to runtime (`dlopen`/`dlsym`). It preserves runtime reliability and security with four rules:

1. **Restricted search paths**: By default, only system library paths are permitted, blocking `CWD` hijacking.
2. **Single-open probe**: Each candidate file is opened exactly once, and both required symbols and the minimum `ABI` version are verified on that same handle to eliminate `TOCTOU`.
3. **Fixed shutdown order**: Ownership is arranged so `dlclose` only runs after all GPU contexts and worker handles have been torn down.
4. **`fork()` and path-traversal blocking**: Process-ID stamping (`ForkEpochStamp`) and path normalization (`PathNormalizer`) reject inherited child handles and `ZIP-slip` attempts.

---

## 3. Core Architecture

:::cards
@card [OS Layer] `OsPal` (`backend.rs`)
Wraps POSIX `dlopen`/`dlsym`/`dlclose`/`dlerror` calls with zero external crates. Higher-level modules (`loader.rs`) contain no OS-specific conditional compilation (`#[cfg(target_os)]`).

@card [Library Handle] `DynamicLib` · `RawSymbolPtr`
Owns the opened library handle via `RAII` and extracts function addresses through a non-thread-transferable symbol pointer. Size and alignment are verified at compile time during function-pointer conversion.

@card [Probe] `DriverProbeSpec` · `SymbolResolver`
Opens each candidate library name once and verifies its required symbol list and minimum `ABI` version. Returns one of three outcomes: `Found`, `NotInstalled` (safe CPU fallback), or `IncompatibleAbi`.

@card [Path Firewall] `PathNormalizer` (`0 B`)
Blocks parent traversal (`..`), backslashes (`\`), drive colons (`:`), control characters, paths over `4096 B`, symlink escapes, and Windows reserved device names (`CON`–`LPT9`).
:::

```mermaid
flowchart TD
    subgraph UPPER["Upper Layer (No OS-Specific Branches)"]
        SPEC["DriverProbeSpec::probe()<br/>Candidates · Required Symbols · Min ABI Version"]:::copper
        PATH["Archive / Plugin Loader<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal (OS Abstraction & Security Boundary)"]
        POL["LibrarySearchPolicy<br/>CWD Hijacking Prevention Policy"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>Single-Open Handle · RAII Lifetime"]:::teal
        FORK["ForkEpochStamp<br/>Parent/Child PID Mismatch Detection"]:::teal
        OS["OsPal (backend.rs)<br/>dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["Explicit Runtime Outcome"]
        FOUND["Found<br/>Arc&lt;DynamicLib&gt; + Path + ABI Version"]
        NONE["NotInstalled<br/>CPU Fallback Without Crash"]
        BAD["IncompatibleAbi<br/>Missing Symbol or Old ABI Version"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 4. Comparison with Traditional Approaches

:::compare
@col bad Build-Time Vendor SDK Linking
- Requires CUDA and ROCm SDKs installed on every developer machine and CI runner.
- Forces separate binaries or packages for CPU-only, each CUDA version, and ROCm.
- On driverless machines, the process crashes before error-handling code runs.
- Calling `dlclose` too early unloads active GPU code and causes crashes.

@col good SynOP Runtime `dlopen` / `dlsym` (`synop_hal::pal`)
- Compiles into a single binary with zero vendor SDK dependencies.
- Opens each candidate once and returns type-safe `Found`, `NotInstalled`, or `IncompatibleAbi`.
- `LibrarySearchPolicy` blocks current-working-directory (`CWD`) library hijacking by default.
- Places `_lib: Arc<DynamicLib>` as the last field of every vtable struct so GPU contexts drop before `dlclose`.
:::

---

## 5. `fork()` Detection and Path Traversal Prevention Flow

When Python uses `multiprocessing` with `fork()`, any GPU driver handle opened by the parent is copied verbatim into the child process. SynOP records `(pid, epoch)` in `ForkEpochStamp` when creating the handle and compares it against the current process ID via `verify_current()` before use. If they differ, the stale GPU handle is rejected immediately.

Likewise, when opening sidecar plugins or model archives, `PathNormalizer` first enforces string-level rules (`validate_archive_entry`) and then checks the real filesystem for symlink escapes (`join_confined`).

```mermaid
sequenceDiagram
    autonumber
    participant Parent as Parent Process (PID 100)
    participant Pal as OsPal / DynamicLib
    participant Child as Forked Child (PID 101)
    participant Guard as PathNormalizer (0 B)

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — Stale GPU handle blocked
    Note over Child,Guard: Before loading an external plugin or archive:
    Child->>Guard: join_confined(base_dir, "../../evil.so")
    Guard-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. Search Policy and String Validation Before Open
`DynamicLib::open` rejects paths containing interior NUL (`\0`) bytes (`LoaderError::InteriorNul`). Under `ExplicitAbsPathOnly`, relative paths are blocked with `LoaderError::PolicyViolation`.

#### 2. Symbol and ABI Verification on a Single Handle
`DriverProbeSpec::probe()` checks every `required_symbol` and `abi_probe_fn` on the same handle returned by `DynamicLib::open_arc`. Because the path is never re-resolved or reopened, `TOCTOU` cannot occur.

#### 3. Field Ordering for Guaranteed Drop Order
Rust drops struct fields in declaration order (first to last, RFC 1857). Every `*ApiVTable` places `_lib: Arc<DynamicLib>` as its final field so `dlclose` runs only after all lower-level GPU handles have been released.

#### 4. Dual Verification of Archive Entries and Real Paths
`validate_archive_entry` filters out empty strings, paths exceeding `4096 B`, control bytes (`< 0x20`), `\`, `:`, leading `/`, `.`, `..`, trailing `.`/space, and Windows reserved names (`CON`–`LPT9`), after which `join_confined` rejects symlink and reparse-point escapes.
:::

---

## 6. Current Limitations and Caveats

- **Recommended Python multiprocessing start method**: While `ForkEpochStamp` prevents corrupted handles from being used after `fork()`, using the `spawn` start method is still recommended when multiple workers access GPUs.
- **Offline verification environments**: On machines without a real GPU driver or with `CUDA_VISIBLE_DEVICES=` empty, probing returns `NotInstalled` / CPU fallback; live CUDA/ROCm driver loading itself can only be verified on nodes with matching hardware.

---

:::details Implementation Reference (`LibrarySearchPolicy` · `PalError` · `LoaderError`)
| Type / Variant | Size / Rule | Role |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8` (`0`) | Loads only from OS system library paths to block `CWD` hijacking. |
| `LibrarySearchPolicy::SystemAndBundled` | `u8` (`1`) | Allows system paths and the bundled sidecar directory. |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8` (`2`) | Allows only absolute paths that pass `validate_explicit_library_path`. |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | `!Send + !Sync` symbol pointer; `transmute_fn` checks size and alignment at compile time. |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | Detects `fork()` when `cur.pid != self.pid` or `cur.epoch != self.epoch`. |
| `PathNormalizer` | `0 B` ZST | Blocks `ZIP-slip`, path traversal, symlink escapes, control bytes, and `CON`–`LPT9`. |
| `PalError` | `24 B` (`Copy`) | `NotFound`, `SymbolNotFound`, `PermissionDenied`, `InvalidArgument`, `OsRaw`. |
| `LoaderError` | `Display + Error + Send + Sync` | `LibraryNotFound`, `LoadFailed`, `SymbolNotFound`, `IncompatibleAbi`, `PolicyViolation`, `PathTraversal`, `SymlinkEscape`, `InteriorNul`, `InvalidUtf8Path`. |
:::
