# 什么是 OS PAL 与动态 `dlopen`？

:::tldr
- **目标** | 了解 `synop_hal::pal` 如何将操作系统调用隔离在运行时 `dlopen`/`dlsym` 之后、检测 `fork()` 并拦截 ZIP-slip 路径攻击。
- **路径** | `LibrarySearchPolicy` -> `DynamicLib::open` -> `DriverProbeSpec::probe` -> `SymbolResolver` -> `ForkEpochStamp`
- **保证** | 零编译期厂商 SDK 链接、杜绝当前工作目录 DLL 劫持、符合 RFC 1857 的安全 `dlclose` 析构顺序，以及 0 字节 `PathNormalizer`。
:::

---

## 1. 什么是 OS PAL？

**操作系统平台抽象层（OS Platform Abstraction Layer，PAL）** 是位于 SynOP 与底层操作系统 API 之间的精简边界。在 `synop-hal` 中，`loader.rs` 不包含任何 `#[cfg(target_os)]` 分支，而是将所有 OS 调用委托给 `backend.rs` 中的 `OsPal`。

这种拆分使驱动加载、符号解析与路径检查在 Linux、Windows 与 macOS 上保持完全一致。缺失 GPU 驱动时会返回带类型的 `DriverProbeResult::NotInstalled`，而不会在启动时崩溃。

:::cards
@card [MODULE 037] `OsPal` 与 `ForkEpochStamp`
零外部 crate 封装 POSIX `dlopen`/`dlsym`/`dlclose`/`dlerror`。在 `ForkEpochStamp` 中存储 `(pid: u32, epoch: u64)` 以捕获 `fork()` 后的子进程。

@card [MODULE 040] `DynamicLib` 与 `RawSymbolPtr`
通过 RAII 持有 `RawLibHandle`，并将符号解析为 `!Send + !Sync` 的 `RawSymbolPtr`。`transmute_fn` 在编译期断言函数指针的大小与对齐。

@card [探测] `DriverProbeSpec` 与 `SymbolResolver`
在特定操作系统的候选库名列表上执行单次打开、无 TOCTOU 竞争的探测。在将 `Arc<DynamicLib>` 移入 `Found` 之前校验必需符号与 `min_abi_version`。

@card [防火墙] `PathNormalizer`（0B ZST）
拒绝路径穿越、反斜杠、盘符冒号、控制字节、符号链接及 Windows 保留名（`CON`..`LPT9`）。强制实施 4096 字节相对路径上限。
:::

```mermaid
flowchart TD
    subgraph UPPER["调用方层（零 cfg(target_os)）"]
        SPEC["DriverProbeSpec::probe()<br/>candidates + required_symbols + min_abi_version"]:::copper
        PATH["归档 / 插件加载器<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal（OS 防火墙）"]
        POL["LibrarySearchPolicy<br/>SystemOnly / SystemAndBundled / ExplicitAbsPathOnly"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>RAII RawLibHandle + RawSymbolPtr"]:::teal
        FORK["ForkEpochStamp<br/>pid: u32 + epoch: u64"]:::teal
        OS["OsPal（backend.rs）<br/>POSIX dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["安全运行时结果"]
        FOUND["DriverProbeResult::Found<br/>Arc&lt;DynamicLib&gt; + path + abi_version"]
        NONE["DriverProbeResult::NotInstalled<br/>干净回退至 CPU"]
        BAD["DriverProbeResult::IncompatibleAbi<br/>missing_symbol 或过旧 ABI"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 2. 为何运行时 `dlopen` 胜过编译期 SDK 链接

静态或构建期 SDK 链接迫使每台构建主机都安装数 GB 的厂商工具包。更糟的是，在纯 CPU 机器上，直接链接 `libcuda.so.1` 的二进制文件会在 `main()` 执行前就在 OS 动态链接器中崩溃。

运行时 `dlopen` 与 `dlsym` 将驱动发现推迟到执行阶段。单个纯 Rust 二进制无需安装 CUDA、ROCm、Vulkan 或 TPU SDK 即可完成构建，并在启动时自动适配实际硬件。

:::compare
@col bad 编译期厂商 SDK 链接
- 要求每台开发者笔记本和 CI 执行机都安装 CUDA、ROCm 或厂商 SDK。
- 需要为纯 CPU、CUDA 12.x 与 ROCm 目标分别维护二进制或 wheel。
- 驱动缺失会在应用错误处理运行前直接中止进程启动。
- 未经检查的 `dlclose` 顺序可能在 GPU 上下文仍在运行时卸载共享库。

@col good SynOP 运行时 `dlopen` / `dlsym`（`synop_hal::pal`）
- 零厂商 SDK 工具包即可编译出单个二进制。
- `DriverProbeSpec::probe()` 仅打开候选库一次，并返回 `Found`、`NotInstalled` 或 `IncompatibleAbi`。
- `LibrarySearchPolicy` 默认拦截当前工作目录（CWD）DLL 劫持。
- 将 `_lib: Arc<DynamicLib>` 置于 vtable 最后一个字段，确保 GPU 上下文先于 `dlclose` 析构（RFC 1857）。
:::

---

## 3. 防护 `fork()` 与拦截 ZIP-Slip

两个操作系统级缺陷会静默破坏 ML 运行时：在 Unix `fork()` 时继承存活的 GPU 上下文，以及将恶意模型归档解压到目标目录之外。

Python `multiprocessing` 在 Linux 上默认使用 `fork()`。fork 出的子进程会复制父进程的驱动句柄，但这些句柄现在属于错误进程，会导致挂起或显存损坏。

`ForkEpochStamp::current()` 在上下文创建时快照 `(std::process::id(), pid as u64)`。调用 `verify_current()` 会比较当前 PID 与 epoch，若发生过 fork 则返回 `Err((old_epoch, cur_epoch))`。

```mermaid
sequenceDiagram
    autonumber
    participant Parent as 父进程（PID 100）
    participant Pal as OsPal / DynamicLib
    participant Child as Fork 子进程（PID 101）
    participant Zip as PathNormalizer（0B ZST）

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing.fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — 已拦截过期 GPU 句柄
    Note over Child,Zip: 在加载旁路插件或归档前：
    Child->>Zip: join_confined(base_dir, "../../evil.so")
    Zip-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. 打开前强制执行 `LibrarySearchPolicy`
`DynamicLib::open` 会拒绝内部 NUL 字节（`LoaderError::InteriorNul`）。在 `ExplicitAbsPathOnly` 策略下，相对名称会以 `LoaderError::PolicyViolation` 失败。

#### 2. 单次探测以消除 TOCTOU 竞态
`DriverProbeSpec::probe()` 调用 `DynamicLib::open_arc`，在同一句柄上验证每个 `required_symbol` 并运行 `abi_probe_fn`。不会发生第二次路径查找或重新打开。

#### 3. 按 RFC 1857 安排 vtable 字段顺序以保障析构安全
Rust 按从前到后的顺序析构结构体字段。每个 `*ApiVTable` 都将 `_lib: Arc<DynamicLib>` 放在**最后一个**字段，确保驱动句柄在 `dlclose` 前完成析构。

#### 4. 用 `PathNormalizer` 校验归档条目与显式路径
`validate_archive_entry` 拦截空字符串、超过 4096 字节的路径、`< 0x20` 的字节、`\`、`:`、前导 `/`、`.`、`..`、末尾 `.`/` ` 以及 Windows 保留名（`CON`–`LPT9`）。`join_confined` 随后拒绝已有符号链接或重解析点（`LoaderError::SymlinkEscape`）。
:::

---

## 4. API 与安全策略参考

:::details `LibrarySearchPolicy`、`PalError` 与 `LoaderError` 矩阵
| 类型 / 变体 | 大小 / 规则 | 用途 |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8`（`0`） | 仅从 OS 系统库路径加载；拦截 CWD 劫持。 |
| `LibrarySearchPolicy::SystemAndBundled` | `u8`（`1`） | 允许系统路径与内置旁路目录。 |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8`（`2`） | 要求经由 `validate_explicit_library_path` 校验的规范化绝对路径。 |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | `!Send + !Sync` 符号指针；在 `transmute_fn` 中做编译期大小/对齐断言。 |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | 当 `cur.pid != self.pid` 或 `cur.epoch != self.epoch` 时检测出 `fork()`。 |
| `PathNormalizer` | `0 B` ZST | 拦截 ZIP-slip（`..`、`\`、`:`、前导 `/`、控制字节、`CON`–`LPT9`、符号链接）。 |
| `PalError` | `24 B`（`Copy`） | OS 级错误枚举：`NotFound`、`SymbolNotFound`、`PermissionDenied`、`InvalidArgument`、`OsRaw`。 |
| `LoaderError` | `Display + Error + Send + Sync` | 加载器错误枚举，涵盖 `LibraryNotFound`、`LoadFailed`、`SymbolNotFound`、`IncompatibleAbi`、`PolicyViolation`、`PathTraversal`、`SymlinkEscape`、`InteriorNul`、`InvalidUtf8Path`。 |
:::
