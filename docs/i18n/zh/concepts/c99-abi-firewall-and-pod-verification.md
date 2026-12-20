# 什么是 C99 ABI 防火墙与 4 层 POD 验证？

:::tldr
- **目标** | 理解 `libsynop_ffi` 如何拦截 Rust 栈展开（unwind）、捕获空指针与非有限输入，并跨 6 种语言锁定结构体字节布局。
- **路径** | `宿主调用` -> `ffi_guard`（`catch_unwind`）-> `NonNull` / 定义域检查 -> `Rust 核心` -> 1032B TLS `ErrorSlot`
- **保证** | 零跨 ABI Panic、兼容 `dlclose` 的 `!needs_drop` TLS，以及基于 `SYNOP_SCHEMA_ABI_VERSION 0x00010300` 的 4 层编译/测试期 POD 大小验证。
:::

---

## 1. 什么是 C99 ABI 防火墙？

**C99 ABI 防火墙**是 `crates/synop-ffi` 中的边界层，它将 Rust 内部实现隔离在纯 `extern "C"` 接口（`libsynop_ffi.so` / `libsynop_ffi.a`）之后。任何 Rust Panic、`Result` 或胖指针（fat pointer）都绝不会跨越这一边界。

每个导出函数都将函数体包裹在 `ffi_guard` 中，返回定宽的 `SynopStatus`（`u32`），并将 UTF-8 诊断信息存入线程局部的 `ErrorSlot`。下游宿主通过 `synop_last_error_code()` 与 `synop_last_error_utf8(out_len)` 检查失败原因。

:::cards
@card [防火墙] `ffi_guard`（`PanicFirewall`）
在 `catch_unwind(AssertUnwindSafe(f))` 内执行闭包，并在进入时清空旧的线程错误。将 `&str` 或 `String` Panic 载荷向下转型并映射为 `SYNOP_ERR_PANIC`（`255`）。

@card [TLS] 1032B `Copy` `ErrorSlot`
保存 `code: u32`、`len: u32` 与 `msg: [u8; 1024]`，末尾带 NUL 终止符，消息长度上限为 1023 字节。通过断言 `!needs_drop::<ErrorSlot>()` 确保 `dlclose` 与 `FreeLibrary` 绝不运行堆析构函数。

@card [入口] `NonNull` 指针与切片检查
`require_non_null`、`require_non_null_mut`、`require_slice` 与 `require_slice_mut` 会拒绝空指针并返回 `SYNOP_ERR_NULL_POINTER`（`1`）。零长度切片安全返回 `&[]` 而不会解引用。

@card [RAII] 不透明 8B 句柄
`SynopTensorHandle` 以由 `Box::into_raw` 支撑的不透明 8 字节指针形式跨越 C 边界。`synop_tensor_free` 与 `synop_string_free` 对空指针均为安全空操作，与 C 标准 `free` 语义一致。
:::

```mermaid
flowchart TD
    subgraph SSOT["单一事实来源（synop-opschema）"]
        ABI["SCHEMA_ABI_VERSION = 0x00010300<br/>63 个核心算子 + 固定 #[repr(C)] 契约"]:::copper
    end

    subgraph LOCK["跨 6 种语言的 4 层 POD 布局锁"]
        L1["第 1 层：Rust（crates/synop-ffi）<br/>307 条 size_of + 106 条 !needs_drop 断言"]:::teal
        L2["第 2 层：C99 / C++20（cpp/include）<br/>179 条 SYNOP_STATIC_ASSERT + 255 条 static_assert"]:::teal
        L3["第 3 层：C# / .NET / Unity（csharp）<br/>189 条 Unsafe.SizeOf&lt;T&gt;() 断言"]:::teal
        L4["第 4 层：Java 23 Panama / Kotlin（jvm）<br/>180 条 structLayout + 183 条 byteSize() 检查"]:::teal
        NATIVE["Python（PyO3）与 TypeScript（napi-rs）<br/>直连 Rust ABI + 共享 SSOT 算子表"]:::copper
    end

    ABI --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    ABI --> NATIVE
```

---

## 2. 为何未受保护的 `extern "C"` 会在生产环境中失败

在 Rust 中，让 Panic 跨越 `extern "C"` 栈帧进行栈展开属于未定义行为（UB）。面向 C99、C++20（`-fno-exceptions -fno-rtti`）、.NET 或 JVM 的编译器无法解析 Rust 栈帧。

当动态库通过 `dlclose` 或 `FreeLibrary` 动态卸载时，线程局部错误缓冲区还会带来第二重隐患。如果 TLS 槽位持有带析构函数的堆 `String`，库卸载后的线程退出清理可能会跳转到已解除映射的代码段。

:::compare
@col bad 未受保护的 `extern "C"` 与堆 TLS
- Rust 内部 Panic 跨越 `extern "C"` 栈展开，导致未定义行为或进程直接中止。
- 未经检查的裸指针解引用会使宿主运行时（JVM、CLR、Python、C++）发生段错误。
- 堆分配的 TLS `String` 缓冲区会注册析构函数，在 `dlclose`/`FreeLibrary` 后可能崩溃。
- 静默的结构体大小漂移会在某一语言头文件遗漏填充字节时破坏跨语言字段读取。

@col good `PanicFirewall` + 1032B `!needs_drop` TLS `ErrorSlot`
- `ffi_guard` 在 `catch_unwind` 内捕获每个 Panic 与 `Err`，统一返回 `u32` 类型的 `SynopStatus`。
- `NonNull` 守卫将所有空指针或空切片转化为 `SYNOP_ERR_NULL_POINTER`（`1`）。
- `ErrorSlot` 为 `const` 初始化、`Copy`、`1032` 字节，并在编译期证明满足 `!needs_drop`。
- 四层验证机制在编译期或测试期立即捕获任何字节大小或对齐偏差。
:::

---

## 3. 追踪一次受保护的 FFI 调用与 4 层 POD 锁

每次 FFI 调用都遵循确定性的错误槽协议。`ffi_guard` 在进入 Rust 前先清空调用方的线程局部 `ErrorSlot`，确保陈旧错误信息绝不会跨调用泄漏。

伴随缓冲区 `LAST_ERROR_BUF`（`UnsafeCell<[u8; 1024]>`）在同一线程上同步保存复制后的 NUL 结尾 UTF-8 字节。`synop_last_error_utf8` 返回的指针在当前线程发生下一次 FFI 错误前始终有效。

```mermaid
sequenceDiagram
    autonumber
    participant Host as 宿主（C / C++ / C# / Java）
    participant Firewall as PanicFirewall（ffi_guard）
    participant Core as Rust 核心（synop-compute / rl）
    participant TLS as ErrorSlotTLS（1032B Copy）

    Host->>Firewall: extern "C" 调用（裸指针、标量）
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt 正常成功
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else 空指针 / 非有限值 / 计算错误
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    else 捕获 Rust Panic
        Core-->>Firewall: Err(panic payload)
        Firewall->>TLS: set_last_error(255, "Rust panic caught...")
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    end
```

:::steps
#### 1. 用 `size_of` 与 `!needs_drop` 锁定 Rust 布局
`crates/synop-ffi/src/*.rs` 中的每个 `#[repr(C)]` POD 结构体都附带 `const _: () = { assert!(core::mem::size_of::<T>() == N); assert!(!core::mem::needs_drop::<T>()); };` 检查。该 crate 当前强制执行 **307** 条 `size_of` 与 **106** 条 `!needs_drop` 编译期断言。

#### 2. 在 C99 `_Static_assert` 与 C++20 `static_assert` 中镜像布局
`generated/include/synop_abi.h` 将 `SYNOP_STATIC_ASSERT(cond, msg)` 定义为 C99 中的 `_Static_assert` 与 C++20 中的 `static_assert`。`cpp/include/` 下的头文件强制执行 **179** 条 `SYNOP_STATIC_ASSERT` 检查以及 **255** 条 C++20 `static_assert` 封装检查。

#### 3. 用 `Unsafe.SizeOf<T>()` 验证可直接位拷贝的 C# 结构体
`csharp/` 中的托管 P/Invoke 结构体无法运行 C 预处理器断言。`Stage0SmokeTests.cs` 等单元测试会针对精确的 C99 字节数执行 **189** 条 `Unsafe.SizeOf<T>()` 检查。

#### 4. 通过 `ValueLayout` 与 `byteSize()` 强制校验 Java 23 Panama 布局
`jvm/synop-java/src/main/java/rs/synop/nativeabi/*.java` 使用显式 `ValueLayout.*` 原语声明了 **180** 条 `MemoryLayout.structLayout(...)` 定义。JUnit 测试在调用 downcall 句柄前断言 **183** 项精确的 `byteSize()` 相等性。
:::

---

## 4. `SynopStatus` 与固定布局 POD 参考

:::details 全部 `SynopStatus` 错误码与已验证固定布局 POD 示例
| 符号 / 结构体 | 值 / 大小 | 对齐 / 规则 | 来源 / 验证层 |
| :--- | :--- | :--- | :--- |
| `SYNOP_OK` | `0u` | 正常返回 | `firewall.rs`、`synop_c.h` |
| `SYNOP_ERR_NULL_POINTER` | `1u` | 被 `NonNull::new` 拒绝 | `firewall.rs`、`synop_c.h` |
| `SYNOP_ERR_INVALID_ARG` | `2u` | 越界索引、形状或缓冲区容量 | `firewall.rs`、`synop_c.h` |
| `SYNOP_ERR_NON_FINITE` | `3u` | 定义域/张量入口处出现 `NaN` 或 `±Inf` | `firewall.rs`、`synop_c.h` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4u` | `DomainScalarError::OutOfDomain` | `firewall.rs`、`synop_c.h` |
| `SYNOP_ERR_COMPUTE` | `5u` | 兜底 `ComputeError` 映射 | `firewall.rs`、`synop_c.h` |
| `SYNOP_ERR_RL` | `6u` | 受特性门控的 `framework` RL 错误 | `firewall.rs`、`synop_c.h` |
| `SYNOP_ERR_PANIC` | `255u` | 由 `ffi_guard` 中的 `catch_unwind` 捕获 | `firewall.rs`、`synop_c.h` |
| `ErrorSlot` | `1032 B` | `Copy`、`!needs_drop`，最多 1023B 消息 + NUL | `firewall.rs`（`size_of`、`!needs_drop`） |
| `SynopDeviceHandle` | `8 B` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 B` | `align(4)`；2 个 `u32` + 4 个 `u8` 标志位 | `synop_c.h`、C# `Unsafe.SizeOf`、Java `ValueLayout` |
| `SynopVisionBox4` | `16 B` | `!needs_drop` 边界框 POD | `vision.rs`、`synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 B` | `align(8)`；5 个 `f64` / `double` 指标 | `synop_c.h`、C# `Unsafe.SizeOf`、Java `ValueLayout` |
| `SynopServeSamplingParams` | `48 B` | 采样配置 POD | `serve.rs`、C# `Unsafe.SizeOf`、Java `ValueLayout` |
| `SynopTensorShapeSpec` | `72 B` | `dims[8]`（`i64`）+ `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 B` | Flow-GRPO 训练器配置 POD | `rl_trainers.rs`（`size_of`） |
| `SynopVisionLayerCatalog` | `128 B` | `!needs_drop` 视觉层尺寸表 | `vision.rs`、`synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 B` | 张量元数据快照 POD | `tensor.rs`、`synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 B` | 模型卡摘要 POD | `model.rs`、`synop_c_model.h`、C# `Unsafe.SizeOf` |
:::
