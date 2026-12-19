# 08 — 多语言原生互操作与游戏/移动端引擎

SynOP 从单一编译后的纯 Rust 核心出发，向 **6 种宿主语言**与 **4 大游戏/移动端部署平台**提供原生能力——**零 `Python.h` 依赖**、**零 V8 C++ 头文件**、**零 `msvcp140` 运行时依赖**，并保持 **100% 符号与 POD 内存布局对等**。

---

## 1. 多语言对等矩阵

| 语言 / 平台 | 绑定 Crate / 目录 | ABI / 传输层 | 符号 / POD 数量 | 实时 RL 训练器 | 诊断与转译能力 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 个 crate | 原生 Rust API | 原生 22-crate API | 20 / 20 | 完整支持 |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | 完整 18-crate + `translate` | 20 / 20 | 完整支持 + Jupyter HTML + AST 重写器 |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | 纯 C Node-API v9（`napi-rs`） | 完整 18-crate + `Symbol.dispose` | 20 / 20 | 完整支持（22 个 Translate N-API 算子） |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | 纯 C99 `libsynop_ffi` | **1,759 / 1,759** · **179 / 179** POD | 20 / 20 | 完整支持（20 个 Translate C99 算子） |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT 拆分 | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | 完整支持 |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke（`netstandard2.1` + `net8.0`，IL2CPP `__Internal`） | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | 完整支持（`SynopTranslationHub`） |
| **Java 23（桌面/服务端）** | `jvm/synop-java` | JDK 23 Panama FFM（`MethodHandle` + `Linker.upcallStub`） | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | 完整支持（`SynopTranslate`） |
| **Android（Java 17 / Kotlin）** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI 对等 + AAR | `SyncVecEnv` 实时桥接 | 核心功能 + KMP 回退 |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | 统一 KMP API + `SynOPFFI.xcframework` | 统一 KMP API | 完整支持（`SynopTranslateKmp`） |

---

## 2. 纯 C99 ABI 防火墙（`crates/synop-ffi`）

`libsynop_ffi`（同时产出 `cdylib` 与 `staticlib`）是 C、C++20、Unreal Engine 5、C#、Unity IL2CPP、Java 23 Panama FFM、Android JNI 与 iOS `cinterop` 共同依赖的单一二进制底座：

- **Panic 防火墙（Panic Firewall）**：每个 `extern "C"` 入口点均将执行逻辑包裹于 `catch_unwind` 中，并由 1032 字节的 `Copy`、`dlclose` 安全线程局部错误缓冲区提供支撑（`synop_last_error_code()`、`synop_last_error_message()`），确保 Rust panic 绝不跨越 FFI 展开。
- **严格 POD 内存布局契约**：全部 **179** 个 `#[repr(C)]` POD 结构体均由四端同步执行静态尺寸校验：
  - Rust `const _: () = assert!(size_of::<T>() == ...)`
  - C99/C++20 `STATIC_ASSERT(sizeof(...))`（`cpp/include/synop/synop_c*.h`）
  - C# `Unsafe.SizeOf<T>()`（`csharp/SynOP.Tests/`）
  - Java 23 `MemoryLayout.byteSize()`（`jvm/synop-java/`）
- **零异常 C++20 RAII 封装（`cpp/include/synop/`）**：
  - 在 `-fno-exceptions -fno-rtti` 编译选项下零警告通过（满足 Unreal Engine 及嵌入式/游戏构建规范）。
  - 每个句柄均为 8 字节只移动（move-only）RAII 包装器，统一返回 `synop::Expected<T, Error>`。
  - 内置编译期零字节 `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>`。

---

## 3. 游戏引擎集成

### Unreal Engine 5.3+（`unreal/Plugins/SynOP/`）
- **宏安全头文件隔离**：在 `cpp/tests/ue5_adapter_test.cpp` 中通过模拟 Unreal 常见宏污染（`check`、`verify`、`TEXT`、`PI`、`MIN`、`MAX`、`UE_LOG`）完成严格验证。
- **清晰的 UHT 拆分**：
  - `SynopVecEnvBridge.h`：纯 C++20 桥接层（可在 Unreal Header Tool 之外独立编译）
  - `SynopVecEnvComponent.h`：顶层 `UCLASS()` `USynopVecEnvComponent` ActorComponent，供 Blueprint 与 C++ 强化学习环境直接挂载
- **打包命令**：
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unreal_plugin.sh
  ```

### Unity（`unity/Packages/com.synop.runtime/`）
- **双目标编译**：同时面向 `netstandard2.1`（C# 9.0，兼容 Unity 2021.3+ Mono 与 IL2CPP AOT）以及 `.NET 8.0`。
- **IL2CPP AOT 就绪**：
  - iOS 与 WebGL 通过 `[DllImport("__Internal")]` 静态链接 `libsynop_ffi.a`（`staticlib`）。
  - 所有 RL 与诊断回调均采用静态 `[MonoPInvokeCallback]` 委托配合 `GCHandle` 上下文固定（零运行时 JIT 代码生成）。
  - `Runtime/Unity/` 目录下提供零 GC 的 `Span<float>` / `NativeArray<float>` 适配器（已在 `#define UNITY_5_3_OR_NEWER` 条件下验证）。
- **打包命令**：
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unity_upm.sh
  ```

---

## 4. JVM、Kotlin Multiplatform 与移动端集成

### Java 23 Panama FFM（`jvm/synop-java`）
- 在桌面与服务端 JVM 上彻底告别 JNI 样板代码：直接通过 `java.lang.foreign.Linker` 与 `MemorySegment` 绑定全部 **1,759** 个 C99 符号，借助 `Arena`（`AutoCloseable`）实现确定性堆外内存生命周期管理，并通过 `Linker.upcallStub` 支持实时 RL 与诊断回调。

### Android ART JNI 与 AAR（`jvm/synop-jni`、`jvm/synop-android`）
- 面向 Java 17 / Android ART（未搭载 Panama FFM），通过轻量级 C99 JNI 垫片（`74 / 74` 方法对等）结合零拷贝 `DirectByteBuffer` 与实时 `JavaVM` `GlobalRef` `SyncVecEnv` RL 回调桥接提供支持。
- 打包命令（需安装 Android NDK）：`./scripts/pack_android_aar.sh`

### Kotlin Multiplatform 与 iOS（`jvm/synop-kmp`、`ios/`）
- 共享 `commonMain` Kotlin API，底层分别由 `jvmMain`（Panama FFM）、`androidMain`（JNI）与 `iosMain`（基于 `synop_c.h` + `libsynop_ffi.a` 的 Kotlin/Native `cinterop`）实现。
- 打包命令（需 macOS Xcode）：`./scripts/pack_ios_xcframework.sh`

---

## 5. SSOT 算子模式代码生成（`synop-xtask`）

全部 6 种语言通过以下命令与 `synop-opschema::CORE_OP_TABLE` 保持严格同步：

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

生成的产物统一位于 `generated/` 目录下（`python/`、`typescript/`、`cpp/`、`csharp/`、`java/`、`kotlin/`）。
