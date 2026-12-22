# OS PAL 与运行时 `dlopen` 驱动加载

:::tldr
- **解决的问题** | 构建时直接链接厂商 GPU SDK 会导致无 SDK 机器上构建与运行失败，同时 `fork()` 与恶意归档路径会引发运行时故障与安全事故。
- **执行路径** | 搜索策略校验 -> 单次打开（`dlopen`）-> 必需符号与 ABI 版本验证 -> 记录 `ForkEpochStamp` -> 路径校验（`PathNormalizer`）
- **运行时开销** | 路径校验类型 `0 B`；驱动探测仅在初始化时执行一次，若未检测到驱动则返回 CPU 回退状态而非直接退出。
:::

---

## 1. 需先了解的核心术语

首先明确本文涉及的操作系统与加载器术语的确切含义。

- **`OS PAL`（Operating System Platform Abstraction Layer，操作系统平台抽象层）**：将 Linux、Windows、macOS 之间不同的文件打开、动态库加载与路径规则封装在统一接口背后的薄层。上层代码无需按操作系统做条件分支即可调用同一组函数。
- **动态链接与 `dlopen` / `dlsym` / `dlclose`**：
  - **构建时链接**是在编译程序时将 `libcuda.so.1` 等外部库预先绑定进去。若运行机器缺少该文件，程序会在进入 `main()` 之前直接终止。
  - **`dlopen`** 是在程序**运行时**打开共享库（`.so`/`.dll`/`.dylib`）的操作系统函数。**`dlsym`** 用于在已打开的库中按名称查找函数地址，**`dlclose`** 用于在使用完毕后将库从内存中卸载。
- **`ABI`（Application Binary Interface，应用程序二进制接口）**：两段已编译代码在调用函数与交换数据时必须一致的二进制规范（函数名、参数大小、结构体布局、版本号）。若驱动版本过低导致 `ABI` 不匹配，调用瞬间即可能破坏内存。
- **`TOCTOU`（Time-Of-Check to Time-Of-Use，检查与使用时间差）**：在**检查**文件是否存在与实际**打开**文件之间，目标文件被替换为另一文件的竞态条件漏洞。对已打开的同一句柄直接检查符号与版本即可消除这一窗口。
- **`fork()`**：在 Linux/Unix 上复制当前父进程以创建子进程的系统调用。它是 Python `multiprocessing` 的默认行为；若将存活的 GPU 驱动句柄原样继承给子进程，进程标识符不一致会导致挂起（hang）或内存损坏。
- **`CWD` 劫持（Current Working Directory Hijacking）**：在当前工作目录放置伪造的 `libcuda.so` 或 `foo.dll`，诱导程序加载恶意文件而非系统正版驱动的攻击手法。
- **路径穿越 / `ZIP-slip` 与符号链接**：在压缩包或插件条目名中嵌入 `../../evil.so` 等上级目录跳转（`..`），以覆盖或读取允许目录之外文件的漏洞。**符号链接**指向其他路径，若不经检查直接跟随，也可能跳出限定目录。
- **`RAII`（Resource Acquisition Is Initialization，资源获取即初始化）**：对象创建时获取资源、生命周期结束销毁时（`Drop`）自动释放资源的模式，可避免遗漏 `dlclose` 或卸载顺序错误。

---

## 2. 面临的问题与 SynOP 的解决思路

若在构建时直接链接 CUDA、ROCm、Vulkan 等 GPU SDK，所有开发机与 CI 服务器都必须安装数 GB 的工具包。更严重的是，在纯 CPU 环境中，程序甚至来不及进入错误处理代码，就会因动态链接器报错而立即退出。

SynOP 将操作系统调用隔离到 `synop_hal::pal` 的 `OsPal` 中，并把驱动文件搜索与符号加载推迟到运行时（`dlopen`/`dlsym`）。同时通过以下四条规则维持运行时稳定性与安全性：

1. **限制搜索路径**：默认仅允许系统库路径，阻断当前工作目录（`CWD`）劫持。
2. **单次打开探测**：只打开文件一次，并在同一句柄上同时校验必需符号与最低 `ABI` 版本，消除 `TOCTOU`。
3. **固定销毁顺序**：通过所有权布局保证仅在 GPU 上下文与工作对象全部清理完毕后才执行 `dlclose`。
4. **阻断 `fork()` 继承与路径穿越**：借助进程编号戳记（`ForkEpochStamp`）与路径规范化（`PathNormalizer`）拒绝被复制的子进程句柄及 `ZIP-slip`。

---

## 3. 核心结构

:::cards
@card [OS 层] `OsPal` (`backend.rs`)
不依赖外部 crate，直接封装 POSIX 的 `dlopen`/`dlsym`/`dlclose`/`dlerror` 调用。上层模块（`loader.rs`）中不包含按操作系统的条件分支（`#[cfg(target_os)]`）。

@card [动态库句柄] `DynamicLib` · `RawSymbolPtr`
通过 `RAII` 持有已打开的库句柄，并以禁止跨线程移动的符号指针提取函数地址。转换为函数指针时在编译期校验大小与对齐。

@card [探测器] `DriverProbeSpec` · `SymbolResolver`
对候选文件名仅打开一次，校验必需符号列表与最低 `ABI` 版本。返回值严格为 `Found`、`NotInstalled`（CPU 安全回退）或 `IncompatibleAbi` 之一。

@card [路径防火墙] `PathNormalizer` (`0 B`)
拦截上级目录跳转（`..`）、反斜杠（`\`）、盘符冒号（`:`）、控制字符、超过 `4096 B` 的路径、符号链接逃逸及 Windows 保留名（`CON`–`LPT9`）。
:::

```mermaid
flowchart TD
    subgraph UPPER["上层（无操作系统条件分支）"]
        SPEC["DriverProbeSpec::probe()<br/>候选列表 · 必需符号 · 最低 ABI 版本"]:::copper
        PATH["归档 / 插件加载器<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal（OS 抽象 · 安全边界）"]
        POL["LibrarySearchPolicy<br/>阻断 CWD 劫持的策略"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>单次打开句柄 · RAII 生命周期管理"]:::teal
        FORK["ForkEpochStamp<br/>检测父/子进程 PID 不一致"]:::teal
        OS["OsPal (backend.rs)<br/>dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["显式运行时结果"]
        FOUND["Found<br/>Arc&lt;DynamicLib&gt; + 路径 + ABI 版本"]
        NONE["NotInstalled<br/>无崩溃回退至 CPU"]
        BAD["IncompatibleAbi<br/>缺少符号或 ABI 版本过低"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 4. 与传统方案的差异

:::compare
@col bad 构建时直接链接厂商 SDK
- 所有开发环境与 CI Runner 都必须安装 CUDA / ROCm SDK。
- 需要为纯 CPU、不同 CUDA 版本、ROCm 分别构建二进制或安装包。
- 在无驱动的机器上，错误处理代码尚未执行进程即已终止。
- 若过早调用 `dlclose`，正在使用的 GPU 代码会被卸载并导致崩溃。

@col good SynOP 运行时 `dlopen` / `dlsym` (`synop_hal::pal`)
- 无需厂商 SDK 即可编译为单一二进制文件。
- 候选库仅打开一次，以类型安全方式返回 `Found`、`NotInstalled`、`IncompatibleAbi`。
- `LibrarySearchPolicy` 默认阻止当前工作目录（`CWD`）动态库劫持。
- 在 vtable 结构体最后一个字段放置 `_lib: Arc<DynamicLib>`，确保 GPU 上下文先于 `dlclose` 释放。
:::

---

## 5. `fork()` 检测与路径穿越阻断流程

在 Python 中使用 `multiprocessing` 的 `fork()` 模式时，父进程已打开的 GPU 驱动句柄会被原样复制到子进程。SynOP 在创建句柄时将 `(pid, epoch)` 写入 `ForkEpochStamp`，并在使用前通过 `verify_current()` 与当前进程 ID 比对；若数值不一致，立即拒绝继续使用陈旧的 GPU 句柄。

此外，在打开旁路（sidecar）插件或模型归档时，`PathNormalizer` 会先校验字符串规则（`validate_archive_entry`），再拦截真实文件系统上的符号链接逃逸（`join_confined`）。

```mermaid
sequenceDiagram
    autonumber
    participant Parent as 父进程 (PID 100)
    participant Pal as OsPal / DynamicLib
    participant Child as fork 后的子进程 (PID 101)
    participant Guard as PathNormalizer (0 B)

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — 拦截被复制的旧 GPU 句柄
    Note over Child,Guard: 加载外部插件 / 归档前:
    Child->>Guard: join_confined(base_dir, "../../evil.so")
    Guard-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. 打开前执行搜索策略与字符串校验
`DynamicLib::open` 会拒绝包含内部 NUL（`\0`）字节的路径（`LoaderError::InteriorNul`）。在 `ExplicitAbsPathOnly` 策略下，相对路径会被拦截为 `LoaderError::PolicyViolation`。

#### 2. 使用单次打开的句柄验证符号与 ABI
`DriverProbeSpec::probe()` 直接在 `DynamicLib::open_arc` 打开的同一句柄上检查全部 `required_symbol` 与 `abi_probe_fn`。由于不存在二次查询或重新打开，不会触发 `TOCTOU`。

#### 3. 通过字段顺序保证 Drop 顺序
Rust 按结构体字段声明顺序（从前到后）执行释放（RFC 1857）。所有 `*ApiVTable` 的最后一个字段均为 `_lib: Arc<DynamicLib>`，保证仅在底层 GPU 句柄清理结束后才调用 `dlclose`。

#### 4. 对归档条目与真实路径执行双重校验
先由 `validate_archive_entry` 过滤空字符串、超 `4096 B`、控制字节（`< 0x20`）、`\`、`:`、前导 `/`、`.`、`..`、末尾 `.`/空格以及 Windows 保留名（`CON`–`LPT9`），再由 `join_confined` 拒绝符号链接与重解析点逃逸。
:::

---

## 6. 当前限制与注意事项

- **Python 多进程推荐方式**：尽管 `ForkEpochStamp` 能阻止在 `fork()` 后使用损坏的句柄，但在多 worker 场景下使用 GPU 仍推荐采用 `spawn` 启动方式。
- **离线验证环境**：在没有实际 GPU 驱动的机器或 `CUDA_VISIBLE_DEVICES=` 为空的环境中，系统会按 `NotInstalled` / CPU 回退运行，因此 CUDA/ROCm 驱动加载本身只能在具备对应硬件的节点上验证。

---

:::details 实现规范（`LibrarySearchPolicy` · `PalError` · `LoaderError`）
| 类型 / 变体 | 大小 / 规则 | 职责 |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8` (`0`) | 仅从 OS 系统库路径加载，阻断 `CWD` 劫持。 |
| `LibrarySearchPolicy::SystemAndBundled` | `u8` (`1`) | 允许系统路径与内置旁路目录。 |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8` (`2`) | 仅允许通过 `validate_explicit_library_path` 的绝对路径。 |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | `!Send + !Sync` 符号指针；在 `transmute_fn` 中于编译期校验大小与对齐。 |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | 若 `cur.pid != self.pid` 或 `cur.epoch != self.epoch`，则判定检测到 `fork()`。 |
| `PathNormalizer` | `0 B` ZST | 拦截 `ZIP-slip`、路径穿越、符号链接逃逸、控制字节、`CON`–`LPT9`。 |
| `PalError` | `24 B` (`Copy`) | `NotFound`, `SymbolNotFound`, `PermissionDenied`, `InvalidArgument`, `OsRaw`. |
| `LoaderError` | `Display + Error + Send + Sync` | `LibraryNotFound`, `LoadFailed`, `SymbolNotFound`, `IncompatibleAbi`, `PolicyViolation`, `PathTraversal`, `SymlinkEscape`, `InteriorNul`, `InvalidUtf8Path`. |
:::
