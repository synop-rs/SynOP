# 08 — 多语言原生互操作与游戏 / 移动端引擎

:::tldr
- **目标** | 基于单一编译的纯 Rust 原生内核，在 6 种宿主语言与 4 种游戏/移动端引擎中运行 SynOP 的计算、安全、诊断、20 个 RL 训练器与转译器。
- **路径** | 理解 C99 ABI 防火墙 -> 遵循 `synop-xtask` SSOT 代码生成循环 -> 按目标语言或引擎手册集成 -> 运行 6 门禁多语言 CI 套件。
- **保证** | 零 `Python.h`、零 V8 C++ 头文件、零 `msvcp140`、1,759 个 C99 符号、179 个尺寸锁定 POD，以及 `dlclose` 安全的 1032B TLS `PanicFirewall`。
:::

## 1. 桥接拓扑与 ABI 防火墙

单一 22-crate Rust 核心经三条原生桥接（`PyO3 0.23`、`Node-API v9` 以及同时编译为 `cdylib` 与 `staticlib` 的 `libsynop_ffi`）扇出至所有桌面、服务器、游戏与移动端运行时。

```mermaid
flowchart TD
    CORE["纯 Rust SynOP 核心<br/>22 个 Crate · 零外部依赖"]:::copper

    subgraph BRIDGES["原生桥接 (零 Python.h / V8 头文件)"]
        PYB["PyO3 0.23<br/>Python 扩展"]
        NAPIB["Node-API v9<br/>libsynop_node"]
        FFIB["libsynop_ffi (C99 ABI)<br/>1,759 符号 · 179 POD"]:::safe
    end

    subgraph HOSTS["6 种宿主语言"]
        PY["Python 3.10+<br/>33 DType · 零依赖"]
        TS["TypeScript / Node 20<br/>Float32Array · using"]
        CPP["C99 &amp; C++20<br/>-fno-exceptions -fno-rtti"]
        CS["C# / .NET 8<br/>netstandard2.1 · P/Invoke"]
        JVM["Java 23 &amp; Kotlin (KMP)<br/>Panama · JNI · cinterop"]
    end

    subgraph ENGINES["4 种游戏与移动端引擎"]
        UE5["Unreal Engine 5.3+<br/>SynOP.uplugin · UHT 分离"]
        UNITY["Unity 2022.3+ UPM<br/>Mono + IL2CPP __Internal"]
        ANDROID["Android ART AAR<br/>74 JNI 算子 · DirectBuf"]
        IOS["iOS XCFramework<br/>SynOPFFI.xcframework"]
    end

    CORE --> PYB
    CORE --> NAPIB
    CORE --> FFIB

    PYB --> PY
    NAPIB --> TS
    FFIB --> CPP
    FFIB --> CS
    FFIB --> JVM

    CPP --> UE5
    CS --> UNITY
    JVM --> ANDROID
    JVM --> IOS
```

`crates/synop-ffi` 中的每个 C99 入口均强制执行三条硬性 ABI 契约，确保游戏编辑器、JVM 与移动端沙盒永不跨原生边界崩溃。

:::cards
@card [ZERO-PANIC] `PanicFirewall`（`firewall.rs`）
全部 1,759 个 C99 符号均在 `ffi_guard(...)`（`std::panic::catch_unwind(AssertUnwindSafe(...))`）内执行，将所有错误或 panic 映射为定宽 `SynopStatus`（`uint32_t`：`0..6` 或 `255`）。

@card [DLCLOSE-SAFE] 1032B `!needs_drop` TLS `ErrorSlot`
错误详情存于无 TLS 析构器的 `#[repr(C)]` `Copy` 结构体（`code: u32`、`len: u32`、`msg: [u8; 1024]`），可安全承受 UE5 热重载与 Unity Editor 域重载触发的 `dlclose`/`FreeLibrary`。

@card [4-LAYER LOCK] 179 个尺寸锁定 POD
每个 `#[repr(C)]` POD 同时在 Rust（`size_of`）、C99/C++20（`SYNOP_STATIC_ASSERT`）、C#（`Unsafe.SizeOf`）与 Java 23 Panama（`MemoryLayout.byteSize`）四层完成编译/测试断言。
:::

---

## 2. FFI 调用与清理时序

每次 C99 调用先清空线程局部错误槽，在跨 `extern "C"` 返回前截获 panic，并依赖成对释放函数（`synop_string_free` / `*_free`）完成确定性回收。

```mermaid
sequenceDiagram
    autonumber
    participant Host as 宿主运行时
    participant Firewall as PanicFirewall
    participant Core as Rust 核心
    participant TLS as ErrorSlot TLS

    Host->>Firewall: 调用 C99 符号 (libsynop_ffi)
    Firewall->>TLS: 清空 1032B Copy 槽 (!needs_drop)
    Firewall->>Core: NonNull 校验 + catch_unwind
    Core-->>Firewall: Ok(结果) 或 Err / 截获 panic
    Firewall->>TLS: 出错时写入 SynopStatus + UTF-8 消息
    Firewall-->>Host: 返回 SynopStatus (0..6 或 255)
    Host->>TLS: 若 != SYNOP_OK 则读 synop_last_error_utf8(&len)
    Host->>Firewall: 调用 synop_string_free / *_free (释放)
```

### 通过 `synop-xtask` SSOT 代码生成新增算子

全部 6 种宿主语言均锁定于 `synop-opschema::CORE_OP_TABLE` 与 `SCHEMA_ABI_VERSION`。切勿手改 `generated/` 下的文件。

:::steps
#### 1. 编辑 `synop-opschema`
在 `crates/synop-opschema/`（`CORE_OP_TABLE`）中登记一次算子；若线缆布局变更，则递增 `SCHEMA_ABI_VERSION`。

#### 2. 运行 `synop-xtask codegen`
原子化重新生成全部 6 种语言的 Schema 产物：
- `generated/include/synop_abi.h`（C99、C++20、UE5、iOS `cinterop`）
- `generated/python/synop_opschema.py`（Python）
- `generated/ts/synop_opschema.ts`（TypeScript，同步至 `ts/src/_opschema_generated.ts`）
- `generated/csharp/SynopOpSchema.g.cs`（C# / .NET / Unity UPM）
- `generated/java/SynopOpSchema.java`（Java 23 / Android JNI）
- `generated/kotlin/SynopOpSchema.kt`（Kotlin Multiplatform）

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
```

#### 3. 归档引擎包并校验 `--check`
同步各宿主绑定归档（`node ts/scripts/stage-native.mjs`、`./scripts/pack_unreal_plugin.sh`、`./scripts/pack_unity_upm.sh`）并运行 CI 零漂移门禁：

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

#### 4. 运行 6 语言一致性测试套件
执行 Rust `synop-ffi`/`synop-translate`、CTest（`-pedantic` + `-fno-exceptions -fno-rtti`）、Python `pytest`、Node 20 `npm test`、`dotnet test` 与 Gradle `:synop-java:test` + `:synop-kmp`（完整命令见深度参考）。
:::

---

## 3. 语言与引擎集成手册

选择目标运行时，查看构建命令、内存/错误生命周期、可复制示例与平台避坑要点。

:::tabs group=lang
@tab [py] Python
**传输层**：`PyO3 0.23` + `maturin`（`src/python/`、`python/synop/`）。重算内核释放 GIL（`py.allow_threads(...)`），`Tensor.tolist()` 支持全部 **33 种 SynOP DType**，`.venv` 零外部 ML 依赖即可运行 100% SynOP 功能（安装 `torch` + `transformers` 可启用实机 `verify_pytorch_equivalence` 与 `verify_huggingface_live`）。

```bash
CUDA_VISIBLE_DEVICES= uv run maturin develop --release
```

```python
import synop
from synop import translate as st

t = synop.Tensor.from_f32_finite([1.0, 2.0, 3.0, 4.0], [2, 2])
assert t.tolist() == [[1.0, 2.0], [3.0, 4.0]]  # Supports all 33 SynOP DTypes
dialects = st.supported_dialects()             # Zero external ML deps required
```

- **生命周期与错误**：`#[pyclass]` 将 Rust 析构绑定至 Python 对象回收；Rust 错误映射为 `ValueError` / `RuntimeError`。
- **避坑要点**：切勿向 `uv` 管理的 `.venv` 混用 `pip install`；存在活跃 GPU 任务时给 CPU 测试加上 `CUDA_VISIBLE_DEVICES=` 前缀。

@tab [ts] TypeScript
**传输层**：纯 C Node-API v9（`crates/synop-node`、`@synop-rs/synop`，零 V8 C++ 头文件）。支持零拷贝 `Float32Array` 收发，并为所有句柄实现 TC39 `using` / `[Symbol.dispose]()`。

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
cd ts && npm run build && npm test
```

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

- **生命周期与错误**：`stage-native.mjs` 将 `target/<profile>/libsynop_node.{so,dylib,dll}` 拷贝至 `ts/synop_node.node`，并同步 `generated/ts/synop_opschema.ts` -> `ts/src/_opschema_generated.ts`。`SynopStatus` 失败转为 JS `Error`；包代码通过严格 `tsc --noEmit`。
- **避坑要点**：访问已释放的 `using` 句柄会立即抛错；打包 release 二进制时须设置 `SYNOP_PROFILE=release`（默认为 `debug`）。

@tab [cpp] C99 / C++20
**传输层**：纯 C99 `libsynop_ffi` + 纯头文件 C++20（`cpp/include/synop/`）。通过 `gcc -std=c99 -Wall -Wextra -Werror -pedantic` 与 `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`。

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
```

```cmake
target_include_directories(my_app PRIVATE ${SYNOP_ROOT}/cpp/include ${SYNOP_ROOT}/generated/include)
target_link_libraries(my_app PRIVATE ${SYNOP_ROOT}/target/release/libsynop_ffi.so)
```

```cpp
#include "synop/tensor.hpp"

auto logits = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_logits, dims);
auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(seq_len);
if (!logits || !mask) {
    std::fprintf(stderr, "SynOP error %u: %s\n", logits.error().code, logits.error().message);
}
```

- **生命周期与错误**：8 字节仅移动 RAII 句柄（`synop::Tensor`、`synop::translate::OwnedCString`）、携带定长 288B `synop::ErrorInfo` 的 `synop::Expected<T>`，以及零字节编译期 `TypedTensor<FiniteState | MaskSafeState | UnverifiedState>`（`sizeof == 8`）。
- **避坑要点**：原生 C 回调务必标记 `noexcept` 并返回 `SynopStatus` 码，绝不让 C++ 异常跨 `libsynop_ffi` 展开。

@tab [ue5] Unreal Engine 5
**传输层**：`unreal/Plugins/SynOP/`（UE 5.3+，C++20 `-fno-exceptions -fno-rtti`）。全部 4 个插件头文件均在预定义 15 个侵入式 Unreal/Windows 宏（`check`、`verify`、`ensure`、`checkf`、`TEXT`、`PI`、`TRUE`、`FALSE`、`ERROR`、`near`、`far`、`small`、`interface`、`min`、`max`）的条件下通过 `cpp/tests/ue5_adapter_test.cpp`。

```bash
# Validates SynOP.uplugin, builds synop-ffi (release), stages headers + synop_abi.h + native libs
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
# Optional flags: --skip-rust | --debug
```

**清晰的 UHT 分离**：`SynopVecEnvBridge.h` 提供纯 C++20 `ISynopVecEnvHandler` / `FSynopVecEnvBridge`（在游戏线程同步执行，零隐藏线程）；`SynopVecEnvComponent.h` 将其封装为蓝图可生成的 `UCLASS()`。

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
        return synop::rl::EnvStepOutput{/*reward=*/1.0f, /*terminated=*/false, /*truncated=*/false};
    }
};
```

- **安装**：将 `unreal/Plugins/SynOP/`（已填充 `Source/ThirdParty/SynOPFFI/{Include/synop,GeneratedInclude/synop_abi.h,Lib}`）拷贝到 `<Project>/Plugins/SynOP/`，在 `.uproject` 中启用 `"SynOP"` 并重新生成工程文件。
- **避坑要点**：确保 `*.generated.h` 始终作为最后一个 `#include`；在 `EndPlay()` 中于 PIE 销毁前调用 `Bridge.Shutdown()`。

@tab [cs] C# / Unity
**传输层**：面向 `netstandard2.1`（C# 9.0，Unity 2021.3+ Mono 与 IL2CPP AOT）和 `net8.0` 的 P/Invoke（`csharp/`、`unity/Packages/com.synop.runtime/`）。`SynopNativeLib.LibName` 在 `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` 下自动切换为 `[DllImport("__Internal")]`（静态 `libsynop_ffi.a`），其余平台使用 `"synop_ffi"`。

```bash
# Checks zero .asmdef collisions, builds synop-ffi + SynOP.dll, stages UPM package
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh
# Optional flags: --skip-rust | --skip-dotnet | --debug
```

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

// Zero-GC Unity NativeArray<float> round-trip (#if UNITY_5_3_OR_NEWER, Jobs/Burst friendly)
using var obsTensor = SynopUnityExtensions.FromNativeArrayFinite(nativeObs, stackalloc long[] { 1, 8 }).Unwrap();
obsTensor.CopyF32ToNativeArray(nativeOut);
```

- **安装与回调**：在 Unity Package Manager 中通过 **Add package from disk...** 添加 `unity/Packages/com.synop.runtime/package.json`。静态 `[AOT.MonoPInvokeCallback(typeof(...))]` 跳板通过 `GCHandle` 固定上下文（并在 `drop_fn` 中释放）。
- **避坑要点**：IL2CPP 下切勿将实例 lambda 作为原生函数指针传入；Unity 脚本保留在 `Runtime/Unity/`（`SynOP.Unity.asmdef`），避免与 `SynOP.dll` 产生 `.asmdef` 冲突。

@tab [java] Java 23 FFM
**传输层**：JDK 23 Panama FFM（`jvm/synop-java`），经 `java.lang.foreign.Linker`、`MethodHandle` 与 `MemorySegment` 直接绑定全部 **1,759** 个 C99 符号与 **179** 个 `StructLayout`——零 C JNI 代码。

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cd jvm && ./gradlew :synop-java:test
```

```java
// 1. Live RL SyncVecEnv with Linker.upcallStub callbacks in owned Arena.ofShared()
try (SyncVecEnv env = SyncVecEnv.create(4, 8, 2, resetFn, stepFn).unwrap()) {
    VecEnvStepResult step = env.step(actions).unwrap();
    System.out.println("rewards=" + step.rewards().length);
}

// 2. Central Hub Transpiler (uses Arena.ofConfined() + synop_string_free in finally)
SynopResult<String> dialects = SynopTranslate.supportedDialectsJson();
if (!dialects.isOk()) {
    throw new IllegalStateException("SynOP FFI error: " + dialects.error().message());
}
```

- **生命周期**：`SyncVecEnv.close()` **先**释放原生 Rust 句柄（确保 Rust 调用 `drop_fn` 时 upcall 桩仍有效），再关闭回调 `Arena`。
- **避坑要点**：JDK 23+ 运行时需传入 `--enable-native-access=ALL-UNNAMED`；绝不在关闭所属原生句柄前关闭共享回调 `Arena`。

@tab [android] Android AAR
**传输层**：面向 Android ART Java 17（无 Panama FFM）的精简 C99 JNI 桥接（`jvm/synop-jni`、`jvm/synop-android`，**74 / 74** 个 JNI 等价方法）。采用零拷贝 `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())`（`GetDirectBufferAddress`）及面向 `SyncVecEnv` 回调的 `JavaVM` + `GlobalRef`。

```bash
# Requires: ANDROID_NDK_HOME, rustup targets aarch64-linux-android + x86_64-linux-android, `cargo install cargo-ndk`
./scripts/pack_android_aar.sh          # Builds arm64-v8a + x86_64 (API 26) -> jvm/synop-android/src/main/jniLibs/
cd jvm && ./gradlew :synop-android:assembleRelease
```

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

- **避坑要点**：堆内 `ByteBuffer.allocate(...)` 无法提取直接地址——务必使用 `allocateDirect(...)`；本地真机迭代可给 `pack_android_aar.sh` 传 `--arm64-only` 提速，并在 `Activity.onDestroy` 中关闭 `SyncVecEnv`。

@tab [kmp] KMP / iOS
**传输层**：`jvm/synop-kmp` `commonMain` `expect`/`actual`，底层分别由 `jvmMain`（`:synop-java` Panama FFM）、`androidMain`（`:synop-jni` + 纯 Kotlin `SynopTranslateKmp` 布局/等价内核）与 `iosMain`（`libsynop_ffi.a` + 经 Kotlin/Native `cinterop` 导入的全部 18 个 ISO C99 头文件 `cpp/include/synop/synop_c*.h`）支撑。

```bash
# Requires: macOS Xcode (`xcodebuild`), rustup targets aarch64-apple-ios & aarch64-apple-ios-sim
./scripts/pack_ios_xcframework.sh
# Outputs: ios/build/SynOPFFI.xcframework (device arm64 + simulator arm64 + ios/module.modulemap)
```

```kotlin
// Shared commonMain code — compiles identically for JVM, Android, and iOS
val receipt = SynopTranslateKmp.transpileHfConfig(configJson, targetDialect = "pytorch")
val transposed = SynopTranslateKmp.transpose2dF32(weights, rows = 32, cols = 16)
```

- **避坑要点**：`xcodebuild -create-xcframework` 仅在 macOS 运行（Linux CI 用 `kotlinc -Werror` 编译校验 `jvmMain` 与 `androidMain`）；向 `iosMain` C 回调传递 Kotlin 对象时使用 `kotlinx.cinterop.StableRef.create(obj)` 包装，并在 `drop_fn` 中释放。
:::

---

## 4. 深度参考

:::details 完整 6 语言与 4 引擎能力对齐矩阵（1,759 符号、179 POD）
| 语言 / 平台 | 绑定 Crate / 目录 | ABI / 传输层 | 符号 / POD 覆盖 | 实时 RL 训练器 | 诊断与转译器 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 个 Crate | 直接 Rust API | 原生 22-crate API | 20 / 20 | 完整支持 |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | 完整 18-crate + `translate` | 20 / 20 | 完整 + Jupyter HTML + AST 重写器 |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | 纯 C Node-API v9（`napi-rs`） | 完整 18-crate + `Symbol.dispose` | 20 / 20 | 完整（22 个转译 N-API 算子） |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | 纯 C99 `libsynop_ffi` | **1,759 / 1,759** · **179 / 179** POD | 20 / 20 | 完整（20 个转译 C99 算子） |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT 分离 | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | 完整支持 |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke（`netstandard2.1` + `net8.0`、IL2CPP `__Internal`） | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | 完整（`SynopTranslationHub`） |
| **Java 23（桌面/服务端）** | `jvm/synop-java` | JDK 23 Panama FFM（`MethodHandle` + `Linker.upcallStub`） | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | 完整（`SynopTranslate`） |
| **Android（Java 17 / Kotlin）** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI 对齐 + AAR | `SyncVecEnv` 实时桥接 | 核心 + KMP 回退 |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | 统一 KMP API + `SynOPFFI.xcframework` | 统一 KMP API | 完整（`SynopTranslateKmp`） |
:::

:::details 四层 POD 校验与内存所有权契约
### `SynopStatus` 状态码与错误查询符号

线程局部错误查询符号：`SynopStatus synop_last_error_code(void)`、`const char* synop_last_error_utf8(size_t* out_len)`（以 NUL 结尾的 UTF-8，在该线程下一次出错前保持有效）以及 `void synop_clear_last_error(void)`。

| `SynopStatus` 常量 | 码值 | 触发条件 | 推荐宿主处理 |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | 调用成功 | 安全读取输出缓冲区 / 句柄 |
| `SYNOP_ERR_NULL_POINTER` | `1` | 必填指针或非空切片传入 `NULL` | 修复调用方封送 / 缓冲区分配 |
| `SYNOP_ERR_INVALID_ARG` | `2` | 形状、秩、方言名错误或非法 JSON | 向用户透出 `synop_last_error_utf8` |
| `SYNOP_ERR_NON_FINITE` | `3` | 有限入口或数学边界拦截到 `NaN` 或 `+/-Inf` | 检查上游输入或改用 `MaskSafe` 入口 |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | 违反领域标量约束（`PositiveF32`、`UnitIntervalF32`、`LogProbF32`） | 在 FFI 调用前限幅/校验超参数 |
| `SYNOP_ERR_COMPUTE` | `5` | 内核或 HAL 执行错误 | 检查 `synop_numeric_status_snapshot` 与错误文本 |
| `SYNOP_ERR_RL` | `6` | RL 训练器、采样缓冲区或环境回调失败 | 检查回调返回码与环境维度 |
| `SYNOP_ERR_PANIC` | `255` | Rust panic 在 `PanicFirewall` 边界被截获 | 记录缺陷报告；宿主进程保持存活 |

### 四层 POD 尺寸锁定（179 个结构体）

| 校验层 | 精确机制 | 典型锁定 POD 尺寸 |
| :--- | :--- | :--- |
| **Rust（`crates/synop-ffi`）** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20（`cpp/include/synop/`）** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopHubCertSummary` = `32B` · `SynopGrpoLossResult` = `40B` |
| **C# / Unity（`csharp/SynOP.Tests/`）** | `Unsafe.SizeOf<T>()` 断言（`netstandard2.1` + `net8.0`） | `SynopEquivalenceReport` = `48B`（全部 179 个 POD） |
| **Java 23 Panama（`jvm/synop-java/`）** | `MemoryLayout.byteSize()` 断言 | 全部 179 个 `StructLayout` 与 C99 头文件逐一核对 |

### 所有权规则与最小 C99 示例

- **物理 NULL 拒绝**：所有指针均经过 `NonNull::new`；传入 `NULL` 直接返回 `SYNOP_ERR_NULL_POINTER`。
- **Rust 分配的 UTF-8 字符串**：所有 `char** out_*` 分配的字符串必须调用 `synop_string_free(char* ptr)` 释放——切勿调用宿主 `free()`。
- **不透明 8 字节句柄**：`SynopTensorHandle*`、`SynopSyncVecEnvHandle*`、训练器句柄与诊断监视器均通过配对的 `*_free` 释放（传入 `NULL` 为安全空操作）。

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
    synop_string_free(dialects_json);
    return 0;
}
```
:::

:::details 完整多语言 CI 验证命令
发版或修改任意 C99 符号/POD 前，在本地运行全部 6 道门禁（存在活跃 GPU 任务时始终保留 `CUDA_VISIBLE_DEVICES=`）：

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
:::
