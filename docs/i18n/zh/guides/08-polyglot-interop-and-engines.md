# 08 — 多语言原生互操作与游戏 / 移动端引擎

SynOP 从单一编译的原生引擎出发，将纯 Rust 计算、数值安全、深度诊断、强化学习与中心枢纽转译器核心全面暴露给 **6 种宿主语言**与 **4 大游戏/移动端部署平台**——全程**零 `Python.h`**、**零 V8 C++ 头文件**、**零 `msvcp140` 运行时依赖**，且实现 **100% 符号与 POD 内存布局对等**。

本手册将先深入剖析位于 SynOP 心脏地带的纯 C99 ABI 防火墙，再逐一详解每种受支持语言与游戏/移动端引擎的构建、内存生命周期、错误处理、回调桥接、打包流程与常见陷阱排查。

---

## 1. 完整 6 语言 + 4 引擎能力对等矩阵

| 语言 / 平台 | 绑定 Crate / 目录 | ABI / 传输层 | 符号 / POD 覆盖 | 实时 RL 训练器 | 诊断与转译器 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 个 crate | 直接 Rust API | 原生 22-crate API | 20 / 20 | 完整 |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | 完整 18-crate + `translate` | 20 / 20 | 完整 + Jupyter HTML + AST 重写器 |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | 纯 C Node-API v9（`napi-rs`） | 完整 18-crate + `Symbol.dispose` | 20 / 20 | 完整（22 个 Translate N-API 算子） |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | 纯 C99 `libsynop_ffi` | **1,759 / 1,759** · **179 / 179** POD | 20 / 20 | 完整（20 个 Translate C99 算子） |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT 拆分 | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | 完整 |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke（`netstandard2.1` + `net8.0`，IL2CPP `__Internal`） | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | 完整（`SynopTranslationHub`） |
| **Java 23（桌面/服务端）** | `jvm/synop-java` | JDK 23 Panama FFM（`MethodHandle` + `Linker.upcallStub`） | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | 完整（`SynopTranslate`） |
| **Android（Java 17 / Kotlin）** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI 对等 + AAR | `SyncVecEnv` 实时桥接 | 核心 + KMP 回退 |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | 统一 KMP API + `SynOPFFI.xcframework` | 统一 KMP API | 完整（`SynopTranslateKmp`） |

```mermaid
flowchart LR
    CORE["纯 Rust SynOP 核心 (22 Crates)"] --> PY["PyO3 0.23<br/>Python (.venv / torch)"]
    CORE --> NAPI["Node-API v9<br/>TypeScript (@synop-rs/synop)"]
    CORE --> FFI["纯 C99 ABI 防火墙<br/>libsynop_ffi (cdylib + staticlib)<br/>1,759 符号 · 179 POD"]

    FFI --> CPP["C99 & C++20<br/>(-fno-exceptions -fno-rtti)"]
    CPP --> UE5["Unreal Engine 5.3+<br/>SynOP.uplugin"]
    FFI --> CS["C# / .NET 8 & netstandard2.1<br/>Unity UPM (Mono + IL2CPP)"]
    FFI --> JAVA["Java 23 Panama FFM<br/>(jvm/synop-java)"]
    FFI --> JNI["Android ART JNI + AAR<br/>(jvm/synop-jni / synop-android)"]
    FFI --> IOS["iOS XCFramework<br/>(cinterop + libsynop_ffi.a)"]
    JAVA & JNI & IOS --> KMP["Kotlin Multiplatform<br/>(jvm/synop-kmp commonMain)"]
```

---

## 2. 深入剖析纯 C99 ABI 防火墙（`crates/synop-ffi`）

`libsynop_ffi`（同时构建为 `cdylib` 与 `staticlib`）是支撑 C99、C++20、Unreal Engine 5、C#/.NET、Unity IL2CPP、Java 23 Panama FFM、Android JNI 与 iOS `cinterop` 的唯一原生二进制库。三项不可妥协的工程保障确保它在游戏引擎、JVM 与移动端沙盒中绝对安全。

### 2.1 `PanicFirewall` 与 `dlclose` 安全 TLS 错误槽（`crates/synop-ffi/src/firewall.rs`）

让 Rust panic 跨越 `extern "C"` 栈展开会立即导致未定义行为。全部 **1,759** 个导出 C 符号都在 `ffi_guard(...)` 保护下运行：

1. **清零与捕获**：先清空调用线程的错误槽，再在 `std::panic::catch_unwind(AssertUnwindSafe(...))` 内执行 FFI 函数体。
2. **定宽 `SynopStatus`（`uint32_t`）**：将 `Ok(())`、领域错误、NULL 指针、非有限浮点数以及捕获到的 panic 映射为确定性状态码：
   - `SYNOP_OK = 0` · `SYNOP_ERR_NULL_POINTER = 1` · `SYNOP_ERR_INVALID_ARG = 2` · `SYNOP_ERR_NON_FINITE = 3` · `SYNOP_ERR_OUT_OF_DOMAIN = 4` · `SYNOP_ERR_COMPUTE = 5` · `SYNOP_ERR_RL = 6` · `SYNOP_ERR_PANIC = 255`。
3. **1032 字节 `dlclose` 安全 `Copy` TLS 缓冲区**：错误上下文存放在 `#[repr(C)]` `Copy` 结构体中（`!needs_drop`，编译期断言 `size_of::<ErrorSlot>() == 1032`：`code: u32`、`len: u32`、`msg: [u8; 1024]`）。由于工作线程退出时无需执行任何 TLS 析构器，通过 `dlclose`/`FreeLibrary` 动态卸载 `libsynop_ffi.so`（Unreal 编辑器热重载、Unity 编辑器域重载）绝不会触发段错误。
4. **C99 错误检查符号**：
   - `SynopStatus synop_last_error_code(void)` —— 返回当前线程最近一次状态码。
   - `const char* synop_last_error_utf8(size_t* out_len)` —— 返回以 NUL 结尾的 UTF-8 诊断消息指针，有效期持续至该线程下一次 FFI 错误发生之前（高层绑定将其封装为 `.message` / `ErrorInfo`）。
   - `void synop_clear_last_error(void)` —— 清空调用线程的错误槽。

| `SynopStatus` 常量 | 状态码 | 触发条件 | 推荐宿主处理动作 |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | 调用成功 | 安全读取输出缓冲区 / 句柄 |
| `SYNOP_ERR_NULL_POINTER` | `1` | 向必需指针或非空切片传入了 `NULL` | 修正调用方封送逻辑 / 缓冲区分配 |
| `SYNOP_ERR_INVALID_ARG` | `2` | 非法形状、秩、方言名或格式错误的 JSON | 将 `synop_last_error_utf8` 呈现给用户 |
| `SYNOP_ERR_NON_FINITE` | `3` | 有限入口 / 数学边界拦截到 `NaN` 或 `±Inf` | 检查上游输入，或改用 `MaskSafe` 入口 |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | 违反领域标量不变量（`PositiveF32`、`UnitIntervalF32`、`LogProbF32`） | 在 FFI 调用前限幅/校验超参数 |
| `SYNOP_ERR_COMPUTE` | `5` | 计算内核或 HAL 执行错误 | 检查 `synop_numeric_status_snapshot` 与错误文本 |
| `SYNOP_ERR_RL` | `6` | RL 训练器、回放缓冲区或环境回调失败 | 检查回调返回码与环境维度 |
| `SYNOP_ERR_PANIC` | `255` | `PanicFirewall` 边界截获了 Rust panic | 记录缺陷报告；宿主进程保持存活且安全 |

### 2.2 四层 POD 内存布局验证

全部 **179** 个 `#[repr(C)]` POD 结构体同时在四种语言中锁定字节大小，任何字段增删或对齐漂移都会在编译/测试期立刻暴露：

| 验证层级 | 精确机制 | 典型锁定 POD 大小示例 |
| :--- | :--- | :--- |
| **Rust（`crates/synop-ffi`）** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20（`cpp/include/synop/`）** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopHubCertSummary` = `32B` · `SynopGrpoLossResult` = `40B` |
| **C# / Unity（`csharp/SynOP.Tests/`）** | `Unsafe.SizeOf<T>()` 断言（`netstandard2.1` + `net8.0`） | `SynopEquivalenceReport` = `48B`（覆盖全部 179 个 POD） |
| **Java 23 Panama（`jvm/synop-java/`）** | `MemoryLayout.byteSize()` 断言 | 全部 179 个 `StructLayout` 均与 C99 头文件交叉验证 |

### 2.3 内存所有权与确定性释放契约

- **物理 NULL 拒绝**：所有指针参数在解引用前都必须经过 `NonNull::new` 检查；`NULL` 会干净地返回 `SYNOP_ERR_NULL_POINTER`。
- **Rust 所有的 UTF-8 字符串**：所有由 Rust 分配的 `char** out_*` 字符串**必须**通过 `synop_string_free(char* ptr)` 释放——绝不可调用宿主 `free()`。
- **不透明 8 字节句柄**：每个不透明句柄（`SynopTensorHandle*`、`SynopSyncVecEnvHandle*`、训练器句柄、诊断监控器）均由配对的 `*_free` 函数释放（传入 `NULL` 为安全空操作）：

```c
#include <stdio.h>
#include "synop/synop_c.h"
#include "synop/synop_c_translate.h"

int main(void) {
    char* dialects_json = NULL;
    SynopStatus st = synop_translate_supported_dialects_json(&dialects_json);
    if (st != SYNOP_OK) {
        size_t err_len = 0;
        const char* msg = synop_last_error_utf8(&err_len);
        fprintf(stderr, "SynOP error %u: %.*s\n", st, (int)err_len, msg);
        return 1;
    }
    printf("Dialects: %s\n", dialects_json);
    synop_string_free(dialects_json); /* Always release Rust heap strings via synop_string_free */
    return 0;
}
```

---

## 3. 各语言与游戏 / 移动端引擎分步集成指南

### 3.1 Python（`PyO3 0.23` + `maturin`）

- **构建与安装**：
  ```bash
  CUDA_VISIBLE_DEVICES= uv run maturin develop --release
  ```
- **GIL 管理与 33 种 DType 互操作**：计算密集型 Rust 入口点均会释放 Python GIL（`py.allow_threads(...)`），使多线程 Python 工作进程充分扩展至多核。`Tensor.tolist()` 与缓冲区入口支持全部 **33 种 SynOP DType**（`F32`、`F64`、`F16`、`BF16`、`FP8`、整型与量化格式），并执行严格有限性校验。
- **零依赖核心 vs 实机 ML 框架集成**：
  - 零依赖 `.venv` 即可运行 **100% 的 SynOP 功能**——核心计算、深度诊断、全部 20 个 RL 训练器、`synop.translate` 中心枢纽、`HubOracle` 以及 `SourceRewriter`——完全无需 `torch` 或 `transformers`。
  - 安装 `torch` 与 `transformers` 后，即可解锁实机 `verify_pytorch_equivalence` 与 `verify_huggingface_live` 等价性验证门禁。
  ```python
  import synop
  from synop import translate as st

  t = synop.Tensor.from_f32_finite([1.0, 2.0, 3.0, 4.0], [2, 2])
  assert t.tolist() == [[1.0, 2.0], [3.0, 4.0]]  # Supports all 33 SynOP DTypes
  dialects = st.supported_dialects()             # Zero external ML deps required
  ```
- **内存与错误生命周期**：PyO3 `#[pyclass]` 封装将原生 Rust `Arc`/堆对象的析构绑定至 Python 对象终结；Rust 错误映射为强类型 Python 异常（`ValueError`、`RuntimeError`），彻底杜绝底层段错误。
- **常见注意事项**：
  - 切勿在 `uv` 管理的虚拟环境中混用 `pip install`；始终使用 `uv run maturin develop`。
  - 当同一台机器上存在活跃 GPU 训练任务时，务必在 CPU 测试命令前加上 `CUDA_VISIBLE_DEVICES=`。

### 3.2 TypeScript / JavaScript（`@synop-rs/synop`，Node-API v9）

- **构建与原生插件暂存**：
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
  SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
  cd ts && npm run build && npm test
  ```
  `ts/scripts/stage-native.mjs` 会将 `target/<profile>/libsynop_node.{so,dylib,dll}` 复制为 `ts/synop_node.node`，并将 `generated/ts/synop_opschema.ts` 同步至 `ts/src/_opschema_generated.ts`。
- **零拷贝 `Float32Array` 与 TC39 `using` / `Symbol.dispose`**：数值 API 直接在 Node-API v9 类型化数组缓冲区上接收与返回 `Float32Array`（零 V8 C++ 头文件耦合）。每个原生句柄（`Tensor`、诊断监控器、RL 训练器）均实现了 `[Symbol.dispose]()`，确保确定性的堆外内存释放：
  ```ts
  import { Tensor, compute, translate } from "@synop-rs/synop";

  {
    using a = Tensor.fromF32Finite(new Float32Array([1, 2, 3, 4]), [2, 2]);
    using b = Tensor.fromF32Finite(new Float32Array([5, 6, 7, 8]), [2, 2]);
    using c = compute.matmul(a, b);
    console.log("matmul:", c.toFloat32Array());
  } // Deterministic Rust drop on block exit — zero GC lag

  const dialects = translate.SynopTranslateHub.supportedDialects();
  ```
- **错误处理与类型检查**：所有 `SynopStatus` 失败都会抛出携带 Rust 诊断信息的标准 JS `Error` 对象；整个包通过严格 `tsc --noEmit` 检查。
- **常见注意事项**：
  - 离开 `using` 块（或手动调用 `.dispose()`）后切勿再次引用该句柄；SynOP 会检测释放后使用并立即抛出异常。
  - 暂存 Release 构建时请向 `stage-native.mjs` 传入 `SYNOP_PROFILE=release`（默认为 `debug`）。

### 3.3 C99 与 C++20（`cpp/include/synop/`）

- **构建与 CMake 集成**：
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
  cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
  ```
  集成至任意 CMake 项目：
  ```cmake
  target_include_directories(my_app PRIVATE ${SYNOP_ROOT}/cpp/include ${SYNOP_ROOT}/generated/include)
  target_link_libraries(my_app PRIVATE ${SYNOP_ROOT}/target/release/libsynop_ffi.so)
  ```
- **`-fno-exceptions -fno-rtti` RAII、`Expected<T>` 与零字节 `TypedTensor`**：
  - 所有 C99 头文件均通过 `gcc -std=c99 -Wall -Wextra -Werror -pedantic`；所有 C++20 头文件均通过 `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`。
  - 每个句柄（`synop::Tensor`、`synop::translate::OwnedCString`）都是 8 字节仅可移动（move-only）的 RAII 封装。
  - 可能失败的函数返回 `synop::Expected<T>`（包含值 `T` 或经由 `synop_last_error_utf8` 填充的定长 288 字节 `synop::ErrorInfo`）。
  - `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` 在编译期编码数值安全性，**运行时开销为 0 字节**（`sizeof(TypedTensor<S>) == 8`）：
  ```cpp
  #include "synop/tensor.hpp"

  auto logits = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_logits, dims);
  auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(seq_len);
  if (!logits || !mask) {
      std::fprintf(stderr, "SynOP error %u: %s\n", logits.error().code, logits.error().message);
  }
  ```
- **常见注意事项**：绝不可让 C++ 异常从传入 `libsynop_ffi` 的 C 回调中向外展开；务必将回调标记为 `noexcept` 并返回 `SynopStatus` 状态码。

### 3.4 Unreal Engine 5.3+（`unreal/Plugins/SynOP/`）

- **宏污染免疫**：Unreal 的 `CoreMinimal.h` 与 `Windows.h` 定义了 15 个极具侵入性的宏（`check`、`verify`、`ensure`、`checkf`、`TEXT`、`PI`、`TRUE`、`FALSE`、`ERROR`、`near`、`far`、`small`、`interface`、`min`、`max`）。`cpp/tests/ue5_adapter_test.cpp` 会在包含头文件前预先定义上述全部 15 个宏，确保所有 4 个 UE5 插件头文件都能干净编译运行。
- **清晰的 UHT 拆分（`Source/SynOPRuntime/Public/`）**：
  - `SynopVecEnvBridge.h`：纯 C++20 `synop::unreal::ISynopVecEnvHandler` 与 `FSynopVecEnvBridge`（无需 Unreal Header Tool 即可独立编译；在游戏/仿真主线程上同步执行回调，零隐藏后台线程）。
  - `SynopVecEnvComponent.h`：顶层 `UCLASS()` `USynopVecEnvComponent : public UActorComponent, public synop::unreal::ISynopVecEnvHandler`，开箱即用于蓝图/C++ Actor：
  ```cpp
  UCLASS(ClassGroup = (SynOP), meta = (BlueprintSpawnableComponent))
  class UMyAgentEnvComponent : public USynopVecEnvComponent {
      GENERATED_BODY()
  public:
      synop::Expected<void> OnResetEnv(size_t EnvIndex, std::optional<uint64_t> Seed, std::span<float> OutObs) noexcept override {
          std::fill(OutObs.begin(), OutObs.end(), 0.0f);
          return {};
      }
      synop::Expected<synop::rl::EnvStepOutput> OnStepEnv(size_t EnvIndex, std::span<const float> Action, std::span<float> OutObs) noexcept override {
          // Step Unreal simulation on game thread and fill OutObs + reward/terminated/truncated
          return synop::rl::EnvStepOutput{/*reward=*/1.0f, /*terminated=*/false, /*truncated=*/false};
      }
  };
  ```
- **打包与安装**：
  ```bash
  # Validates SynOP.uplugin, builds synop-ffi (release), stages C/C++20 headers + synop_abi.h + native libs
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
  # Optional flags: --skip-rust (re-stage existing libs) | --debug (stage target/debug)
  ```
  脚本会自动填充 `unreal/Plugins/SynOP/Source/ThirdParty/SynOPFFI/`（`Include/synop/`、`GeneratedInclude/synop_abi.h`、`Lib/`）。将 `unreal/Plugins/SynOP/` 复制到 `<YourUE5Project>/Plugins/SynOP/`，在 `.uproject` 中启用 `"SynOP"`，并重新生成 Visual Studio / Rider / Xcode 项目文件即可。
- **常见注意事项**：在 UHT 头文件中始终保持 `*.generated.h` 为最后一个 `#include`，并确保在 PIE（Play-In-Editor）卸载前由 `EndPlay()` 调用 `Bridge.Shutdown()`。

### 3.5 C# / .NET（`netstandard2.1` + `net8.0`）与 Unity UPM（`com.synop.runtime`）

- **双目标编译与 IL2CPP AOT 静态链接**：
  - 同时干净编译面向 `netstandard2.1`（C# 9.0，Unity 2021.3+ Mono 与 IL2CPP AOT）与 `.NET 8.0`。
  - `SynopNativeLib.LibName` 在 `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` 条件下自动切换为 `[DllImport("__Internal")]`（将 `libsynop_ffi.a` 静态链接入 IL2CPP 产物），其他平台则加载 `"synop_ffi"`。
- **IL2CPP 安全回调与零 GC `Span<float>` / `NativeArray<float>`**：
  - 所有 RL 与诊断回调均经由静态 `[AOT.MonoPInvokeCallback(typeof(...))]` 跳板配对 `GCHandle` 上下文固定进行分发（零运行时 JIT 生成；`GCHandle.Free()` 在 `drop_fn` 中自动执行）。
  - 继承 `SynopVecEnvBehaviour`（`Runtime/Unity/SynopVecEnvBehaviour.cs`）即可快速构建 Unity RL 环境，或借助 `SynopUnityExtensions`（`#if UNITY_5_3_OR_NEWER`）实现兼容 Burst/Jobs 的零 GC `NativeArray<float>` 数据交换：
  ```csharp
  using SynOP.Core;
  using SynOP.Rl;
  using SynOP.Safety;
  using SynOP.Unity;
  using Unity.Collections;

  public sealed class CartPoleEnv : SynopVecEnvBehaviour {
      protected override SynopUnitResult OnResetEnv(int envIndex, ulong? seed, Span<float> obsOut) {
          obsOut.Clear();
          return SynopUnitResult.Ok();
      }
      protected override SynopResult<EnvStepOutput> OnStepEnv(int envIndex, ReadOnlySpan<float> action, Span<float> nextObsOut) {
          nextObsOut.Clear();
          return SynopResult<EnvStepOutput>.Ok(new EnvStepOutput(reward: 1.0f, terminated: false, truncated: false));
      }
  }

  // Zero-GC Unity NativeArray<float> round-trip (Unity Jobs / Burst friendly)
  using var obsTensor = SynopUnityExtensions.FromNativeArrayFinite(nativeObs, stackalloc long[] { 1, 8 }).Unwrap();
  obsTensor.CopyF32ToNativeArray(nativeOut);
  ```
- **打包并在 Unity 中安装**：
  ```bash
  # Checks zero .asmdef same-directory collisions, builds synop-ffi + SynOP.dll, stages into UPM
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh
  # Optional flags: --skip-rust | --skip-dotnet | --debug
  ```
  在 Unity Package Manager 中点击 **Add package from disk…** 并选择 `unity/Packages/com.synop.runtime/package.json`。
- **常见注意事项**：在 IL2CPP 下切勿将实例 lambda 直接作为原生函数指针传递；将仅限 Unity 的脚本保留在 `Runtime/Unity/`（配 `SynOP.Unity.asmdef`）内，避免与 `SynOP.dll` 产生 `.asmdef` 冲突。

### 3.6 Java 23 Panama FFM（`jvm/synop-java`）

- **构建与测试**：
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cd jvm && ./gradlew :synop-java:test
  ```
- **零 JNI 架构与确定性生命周期**：
  - 直接通过 `java.lang.foreign.Linker`、`MethodHandle` 与 `MemorySegment` 绑定全部 **1,759** 个 C99 符号与 **179** 个 `StructLayout`——零 C JNI 样板代码。
  - 短生命周期调用在 `try (Arena arena = Arena.ofConfined())` 内分配，并在 `finally` 块中通过 `synop_string_free` 释放 Rust 堆字符串。
  - `SyncVecEnv` 将 `Linker.upcallStub` 回调固定在独占的 `Arena.ofShared()` 中。调用 `close()` 时，会**先释放原生 Rust 句柄**（确保 Rust 在上调存根依然有效时调用 `drop_fn`），**然后再**关闭回调 `Arena`：
  ```java
  // 1. Live RL SyncVecEnv with Linker.upcallStub callbacks
  try (SyncVecEnv env = SyncVecEnv.create(4, 8, 2, resetFn, stepFn).unwrap()) {
      VecEnvStepResult step = env.step(actions).unwrap();
      System.out.println("rewards=" + step.rewards().length);
  }

  // 2. Central Hub Transpiler (uses Arena.ofConfined() + synop_string_free internally)
  SynopResult<String> dialects = SynopTranslate.supportedDialectsJson();
  if (!dialects.isOk()) {
      throw new IllegalStateException("SynOP FFI error: " + dialects.error().message());
  }
  ```
- **常见注意事项**：在 JDK 23+ 上运行需传递 `--enable-native-access=ALL-UNNAMED`；绝不可在关闭所属原生句柄之前提前关闭共享回调 `Arena`。

### 3.7 Android ART JNI 与 AAR（`jvm/synop-jni`、`jvm/synop-android`）

- **为什么在 Android 上使用 JNI**：Android ART 面向 Java 17，不包含 JDK 23 Panama FFM。`jvm/synop-jni` 用精简的 C99 JNI 桥接封装 `libsynop_ffi.so`（**74 / 74** 对等方法）：
  - **零拷贝 `DirectByteBuffer`**：使用 `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())`（`GetDirectBufferAddress`）免去每步数组拷贝直接交换浮点数据。
  - **实时 `JavaVM` + `GlobalRef` `SyncVecEnv` 桥接**：`SynopJniBridge` 为你的 `SynopEnvCallback`（`onReset`、`onStep`）挂载 JNI `GlobalRef`，并在原生环境句柄释放时干净解除：
  ```java
  SynopEnvCallback cb = new SynopEnvCallback() {
      @Override public int onReset(int envIdx, boolean hasSeed, long seed, float[] outObs) {
          java.util.Arrays.fill(outObs, 0.0f);
          return SynopJniBridge.SYNOP_OK;
      }
      @Override public int onStep(int envIdx, float[] action, float[] outObs, float[] outRewardAndFlags) {
          outRewardAndFlags[OUT_REWARD_INDEX] = 1.0f;
          outRewardAndFlags[OUT_TERMINATED_INDEX] = 0.0f;
          outRewardAndFlags[OUT_TRUNCATED_INDEX] = 0.0f;
          return SynopJniBridge.SYNOP_OK;
      }
  };
  ```
- **打包 Android AAR**：
  ```bash
  # Prerequisites: ANDROID_NDK_HOME set, rustup targets aarch64-linux-android + x86_64-linux-android, `cargo install cargo-ndk`
  ./scripts/pack_android_aar.sh                 # Builds arm64-v8a + x86_64 (API 26) -> jvm/synop-android/src/main/jniLibs/
  cd jvm && ./gradlew :synop-android:assembleRelease
  ```
- **常见注意事项**：堆分配的 `ByteBuffer.allocate(...)` 无法提取直接内存地址——务必使用 `allocateDirect(...)`；真机开发时可向 `pack_android_aar.sh` 传入 `--arm64-only` 加快构建，并记得在 `Activity.onDestroy` 中关闭 `SyncVecEnv`。

### 3.8 Kotlin Multiplatform 与 iOS（`jvm/synop-kmp`、`ios/`）

- **`commonMain` `expect` / `actual` 架构**：
  `jvm/synop-kmp/src/commonMain/kotlin/rs/synop/kmp/` 声明一套共享 Kotlin API（`SynopTranslateKmp`、张量、诊断、RL），并由三个平台 `actual` 实现：
  - `jvmMain` → 委托至 `:synop-java`（Java 23 Panama FFM）。
  - `androidMain` → 委托至 `:synop-jni` 与用于 `SynopTranslateKmp` 的纯 Kotlin 布局/等价性内核。
  - `iosMain` → 通过 Kotlin/Native `cinterop` 直接绑定 `libsynop_ffi.a` 与全部 18 个 ISO C99 头文件（`cpp/include/synop/synop_c*.h`）。
  ```kotlin
  // Shared commonMain code — compiles identically for JVM, Android, and iOS
  val receipt = SynopTranslateKmp.transpileHfConfig(configJson, targetDialect = "pytorch")
  val transposed = SynopTranslateKmp.transpose2dF32(weights, rows = 32, cols = 16)
  ```
- **打包 `SynOPFFI.xcframework`（需 macOS + Xcode）**：
  ```bash
  # Prerequisites: macOS Xcode (`xcodebuild`), rustup targets aarch64-apple-ios & aarch64-apple-ios-sim
  ./scripts/pack_ios_xcframework.sh
  # Outputs: ios/build/SynOPFFI.xcframework (device arm64 + simulator arm64 + ios/module.modulemap)
  ```
- **常见注意事项**：`xcodebuild -create-xcframework` 仅在 macOS 上运行（Linux CI 使用 `kotlinc -Werror` 编译并验证 `jvmMain` 与 `androidMain`）；向 `iosMain` C 回调传递 Kotlin 对象时，请使用 `kotlinx.cinterop.StableRef.create(obj)` 包装并在 `drop_fn` 中释放。

---

## 4. SSOT 6 语言算子模式代码生成（`synop-xtask`）

全部 6 种宿主语言通过 `crates/synop-xtask` 锁定在同一个单一事实来源——`synop-opschema::CORE_OP_TABLE` 与 `SCHEMA_ABI_VERSION` 上。切勿手动编辑 `generated/` 下的任何文件。

### 新增算子的标准工作流

1. **在 `crates/synop-opschema/`（`CORE_OP_TABLE`）中注册一次算子**；若线缆布局变更，则同步递增 `SCHEMA_ABI_VERSION`。
2. **运行 6 语言代码生成器**：
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
   ```
   该命令会原子性地重新生成全部 6 种语言的模式产物：
   - `generated/include/synop_abi.h` —— C99、C++20、Unreal Engine 5、iOS `cinterop`
   - `generated/python/synop_opschema.py` —— Python
   - `generated/ts/synop_opschema.ts` —— TypeScript（由 `stage-native.mjs` 同步至 `ts/src/_opschema_generated.ts`）
   - `generated/csharp/SynopOpSchema.g.cs` —— C# / .NET / Unity UPM
   - `generated/java/SynopOpSchema.java` —— Java 23 / Android JNI
   - `generated/kotlin/SynopOpSchema.kt` —— Kotlin Multiplatform
3. **刷新暂存引擎包**：按需运行 `node ts/scripts/stage-native.mjs`、`./scripts/pack_unreal_plugin.sh` 与 `./scripts/pack_unity_upm.sh`。
4. **验证零漂移（CI 门禁）**：
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
   ```
   只要任何生成文件与 `CORE_OP_TABLE` 存在偏差，`--check` 就会在下游语言测试套件运行前立即以非零状态码退出。

---

## 5. 端到端多语言验证清单

在发布新版本或修改任何 C99 符号/POD 之前，请在本地运行完整多语言验证套件（当 GPU 有活跃负载时保持 `CUDA_VISIBLE_DEVICES=`）：

```bash
# 1. SSOT schema drift gate & Rust core + FFI crates
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-ffi -p synop-translate

# 2. C99 (-pedantic) & C++20 (-fno-exceptions -fno-rtti) + UE5 macro-pollution tests
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure

# 3. Python (zero-dep .venv)
CUDA_VISIBLE_DEVICES= uv run pytest

# 4. TypeScript (Node-API v9 + strict tsc)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && npm run build && npm test)

# 5. C# / .NET / Unity (netstandard2.1 + net8.0 + Unsafe.SizeOf POD checks)
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln -c Release

# 6. Java 23 Panama FFM + Kotlin Multiplatform (jvmMain + androidMain -Werror)
(cd jvm && ./gradlew :synop-java:test :synop-kmp:jvmTest :synop-kmp:compileDebugKotlinAndroid)
```

每一层验证的都是完全相同的已编译 Rust 核心——因此只要全部六道门禁通过，你便拥有覆盖桌面端、服务端、Web、Unreal Engine 5、Unity、Android 与 iOS 的端到端 ABI、内存布局、内存安全与数值等价保障。
