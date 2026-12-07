# 01. Compute & Numeric Core Specification (`synop-dtype` · `synop-opschema` · `synop-hal` · `synop-compute` · `synop-tensor`)

> **Status**: Design Frozen — Baseline v1.3 (Foundation 2-Crate & L0–L2 Compute Core)
> **Component Diagrams**: [00-master-interfaces.puml](diagrams/03-component/puml/00-master-interfaces.puml) · [01-dtype-internals.puml](diagrams/03-component/puml/01-dtype-internals.puml) · [01b-opschema-internals.puml](diagrams/03-component/puml/01b-opschema-internals.puml) · [02-hal-pal-and-parallel-cpu.puml](diagrams/03-component/puml/02-hal-pal-and-parallel-cpu.puml) · [03-hal-accelerators-and-collective.puml](diagrams/03-component/puml/03-hal-accelerators-and-collective.puml) · [04-compute-lazy-graph-and-fusion.puml](diagrams/03-component/puml/04-compute-lazy-graph-and-fusion.puml) · [05-compute-memory-and-devicemesh.puml](diagrams/03-component/puml/05-compute-memory-and-devicemesh.puml) · [06-tensor-standalone-linalg.puml](diagrams/03-component/puml/06-tensor-standalone-linalg.puml)
> **Behavior & Class Views**: [10-class-architecture.md](10-class-architecture.md) (Parts 1–5 `001`–`105` Complete — **Compute Core 100% Complete**: `synop-dtype` `001`–`009` · `synop-opschema` `010`–`027` · `macros`/`xtask` `028`–`036` · Full L0 `synop-hal` `037`–`071` · Full L1 `synop-compute` `072`–`091` · Full L2 `synop-tensor` `092`–`105`) · [03-parallel-cpu-numa-sync-barrier-dispatch.puml](diagrams/05-sequence/puml/03-parallel-cpu-numa-sync-barrier-dispatch.puml)

## 1. Foundation: `synop-dtype` & `synop-opschema` (`no_std` 이중 기초 계층)

### 1.1 Foundation #1: `synop-dtype` (Pure Rust 수치 타입 & 블록 양자화 엔진)

외부·내부 의존성 0(`no_std` 호환)의 단일 진실 원천(SSOT)으로서, 표준 Rust가 제공하지 않는 모든 저비트 부동소수점과 블록 양자화 스토리지를 정의한다.

- **직교 `StorageFormat` (정확 8B) 및 바이트/서브바이트 엄격 분리**:
  - `Dense(ScalarDType)` (**`>= 8-bit` 바이트 주소 지정 전용 33종**, `#[repr(u32)] SynopDTypeTag` 영구 고정, `0 = INVALID`, `F8E4M3FN = 32`): `Bool`, `U8/I8/U16/I16/U32/I32/U64/I64/U128/I128`, PyTorch 아핀 양자화 `QInt8/QUInt8/QInt32`, `F16`, `BF16`, `TF32`, `F32`, `F64`, **`F128` (IEEE-754 `binary128` 16B 순수 정수 `no_std` 코덱)**, **`C32` (`2×F16`)**, `C64`, `C128`, **`C256` (`2×F128`)** + **FP8 9종**(`F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ`).
  - **서브바이트 `fp4`/`fp6` 영구 격리 및 PyTorch 2.6+ 1급 지원**: `FP4_E2M1FN`(`FP4_E2M1_X2`), `FP6_E2M3FN`, `FP6_E3M2FN`은 `Dense(ScalarDType)`에 편입하지 않으며, 오직 `FloatSpec` 코덱 SSOT와 **`StorageFormat::BlockQuantized(QuantScheme)`** 및 **`StorageFormat::PackedSubByte(CompactFloatSpec)`**(`lanes == 1`, `StorageFormat` 8B 유지) 전용으로만 표현한다(`K_multiplier=2` 물리 차원 핵 원천 차단).
  - `BlockQuantized(QuantScheme)` (**25종 완비**, `const fn QuantScheme::block_spec() -> QuantBlockSpec`):
    - GGUF (13종): `GgufQ4_0`, `GgufQ4_1`, `GgufQ8_0`, `GgufQ2_K`, `GgufQ3_K`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufIq1S`, `GgufIq2Xxs`, `GgufIq3Xxs`, `GgufIq4Nl`, `GgufIq4Xs`
    - OCP MX & NVIDIA Blackwell FP4 (6종): `Mxfp4E2M1`(1×32+E8M0), `Nvfp4E2M1`(2단 1×16+E4M3FN+TensorWise F32), `Mxfp6E2M3`, `Mxfp6E3M2`, `Mxfp8E4M3`, `Mxfp8E5M2`
    - Weight-Only & Ternary (6종): `Nf4`, `BnbFp4`, `HqqInt4`, `HqqInt2`, `AwqInt4`, `GptqInt4`, `BitNet158` (총 26종).
  - **`ScalarElement` 트레이트 + 3-Tier DType 하강 & 플러그인형 `ComputeBackend` SPI**:
    - 모든 `DenseTensor`는 `StorageFormat`을 1급 메타로 보유하며(`from_slice<T: ScalarElement>`, `cast`, `quantize`, `dequantize`), `synop-compute`는 **Tier-1(네이티브 타입 커널) → Tier-2(혼합정밀 F32 누적) → Tier-3(범용 코덱/캐스트 브리지)** 3계층으로 전 DType을 처리한다.
    - 모든 연산 디스패치는 하드코딩된 `match DeviceKind::CPU | CUDA` 대신 **`BackendRegistry`**에 등록된 **`ComputeBackend` SPI**(`CpuBackend`, `CudaBackend`, 외부 OOT 디바이스 플러그인 동등 취급)를 경유하며, `synop-graph`는 **`GraphBackendCompiler` SPI**를 통해 디바이스별로 그래프 캡처·실행을 플러그인화한다.
  - **`BitPacked1` (`u1` 64-bit 워드 패킹) & `SurrogateKind` (`ADR-018`)**: 바이너리 스파이크·마스크 스토리지 전용 **`BitPacked1`**(`u64` 워드당 64비트 패킹 — FP32 대비 **32× HBM 절감**)을 1급 스토리지 포맷으로 제공하고, SNN 및 양자화 비매끄러운 미분을 위한 **`SurrogateKind`** 열거형(`ATan`, `FastSigmoid`, `SuperSpike`, `Triangular`, `SteIdentity`, `SteClipped`)을 Foundation SSOT에 동결한다.
  - `CustomFloat(CompactFloatSpec)`: 비표준 실험용 `>= 8-bit` 비트폭의 비트-정확 `SoftFloat` 연산 (`CompactFloatSpec(u32)` 무손실 32-bit 패킹).
- **10속성 순수 정수 `FloatSpec` (`no_std`) & 정규 `qNaN`**:
  - 기존 6필드(`exp_bits`, `mantissa_bits`, `bias`, `has_inf`, `has_nan`, `supports_subnormal`)에 4대 직교 속성(**`is_signed`**, **`overflow: OverflowPolicy::{Saturate, ToInf, ToNan}`**, **`zero: ZeroPolicy::{SignedZero, UnsignedZeroOnly, NoZero}`**, **`nan_enc: NanEncoding::{IeeePayload, AllOnesMantissa, NegativeZeroSlot, MaxExponentAllOnes}`**)을 추가한 10속성 스펙이다.
  - 모든 변환은 **100% 순수 정수 비트 연산**(`u32::leading_zeros()`, MXCSR/FPCR 하드웨어 상태 완전 무의존)으로 구현하며, 스칼라·CPU SIMD·GPU 셰이더 전 구간에서 단일 정규 **`CANONICAL_QNAN_F32_BITS = 0x7FC0_0000`** 비트 일치를 강제한다.
- **반올림·스케일링·대칭 압축 코덱 규약**:
  - `RoundingMode`: `NearestEven`, `TowardZero`, **`RoundToOdd`**(`f64→f32→저비트` 이중 반올림 & GCC SVE 오동작 차단), **`TiesAway`**(OCP MX `E8M0` 명시화), `Stochastic(PhiloxKey)`.
  - `ScaleGranularity`: `PerTensor`, `PerChannel(axis)`, `PerGroup(group_size)`, `MicroScaling(block_size)`.
  - **`QuantCodecPair`**: `encode_from_f32` / `decode_to_f32` 대칭 활성화 압축 코덱 인터페이스(항상 `f32` 대칭 스케일 복원으로 FW/BW `use_scaling` 비대칭 폭주 차단).
  - 승격 테이블은 `const fn` 및 exhaustive `match`로 구현하며(전역 뮤텍스·초기화 레이스 0건), 저비트 GEMM의 기본 누적 타입은 `F32`(명시적 오버라이드 가능)다.
- **블록 양자화 뷰 불변식 (Frozen Decision G1-Q1)**:
  - `BlockQuantized` 텐서는 **블록 경계에 정렬된 슬라이스**만 Zero-Copy로 허용한다. 블록 내부를 절단하는 비정렬 슬라이스는 암묵적 대량 역양자화 OOM을 막기 위해 명시적 오류 또는 `lazy_dequant` 옵트인을 요구한다.

```rust
// [01 / synop-dtype] Zero-Dep, no_std — 10-Attr Pure Integer FloatSpec & QuantCodecPair
pub const CANONICAL_QNAN_F32_BITS: u32 = 0x7FC0_0000;

#[derive(Clone, Copy, Eq, PartialEq)] pub enum OverflowPolicy { Saturate, ToInf, ToNan }
#[derive(Clone, Copy, Eq, PartialEq)] pub enum ZeroPolicy { SignedZero, UnsignedZeroOnly, NoZero }
#[derive(Clone, Copy, Eq, PartialEq)] pub enum NanEncoding { IeeePayload, AllOnesMantissa, NegativeZeroSlot, MaxExponentAllOnes }

#[derive(Clone, Copy, Eq, PartialEq)]
pub struct FloatSpec {
    pub exp_bits: u8, pub mantissa_bits: u8, pub bias: i32,
    pub has_inf: bool, pub has_nan: bool, pub supports_subnormal: bool,
    pub is_signed: bool, pub overflow: OverflowPolicy, pub zero: ZeroPolicy, pub nan_enc: NanEncoding,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub enum RoundingMode { NearestEven, TowardZero, RoundToOdd, TiesAway, Stochastic(PhiloxKey) }

#[repr(u32)] #[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub enum SurrogateKind { ATan, FastSigmoid, SuperSpike, Triangular, SteIdentity, SteClipped } // ADR-018
// StorageFormat::BitPacked1 (u1 64-bit word-packed binary spike/mask — 32x HBM savings vs FP32)

pub trait QuantCodecPair: Send + Sync {
    fn storage_format(&self) -> StorageFormat;
    fn encode_from_f32(&self, src: &[f32], dst: &mut [u8], scale_out: &mut [f32], rnd: RoundingMode);
    fn decode_to_f32(&self, src: &[u8], scale: &[f32], dst: &mut [f32]);
}
```

### 1.2 Foundation #2: `synop-opschema` (컴파일 타임 연산자 스키마 SSOT)

오직 `synop-dtype`(`INumericSpec`)만 단방향 참조하는 제2 Foundation 크레이트(`no_std`, 내부 proc-macro `synop-opschema-macros` 포함)로서, L1–L3a 및 번역/FFI 계층이 공유하는 **`IOpSchemaSpec`** 단일 진실 원천을 제공한다.

- **`define_opset!` proc-macro SSOT & 도메인 프리미티브 확장 (`ADR-018` · `ADR-019`)**: 도메인 모듈(`ops::{eltwise, reduce, linalg, quant, control, view}` + 신규 도메인 모듈)로 분할 선언된 순수 SSA 프리미티브를 컴파일 타임 Rust AST로 정의한다. 외부 YAML + Python 다중 파서, 기동 시 문자열 재파싱, 5종 `SchemaKind` 자동 증식 폭발을 영구 배제한다.
  - **`SparseGraphOps`**: `spmm`, `sddmm`, `edge_softmax`, `segment_reduce`, 결정론적 `scatter_reduce`, `implicit_sparse_gemm`(3D Submanifold SparseConv `spconv`/`Minkowski`), `segmented_tp`(Equivariant `E(3)/SE(3)` Clebsch-Gordan `SegmentedTensorProduct`), **`SpatialIndexOps`**(`knn`, `ball_query`, `fps` Farthest Point Sampling).
  - **`DeformableOps`**: `deform_sample_aggregate`(통합 2D/3D `DCNv2`/`DCNv3`/`DCNv4` grouped depthwise-separable + ragged 피라미드 Multi-Scale `MSDeformAttn`) 및 `grid_sample_nd`(bilinear/trilinear/RoIAlign).
  - **`EventDrivenOps`**: `spike_matmul`(비트마스크 add-only / 무곱셈) 및 `heaviside_surrogate`(`SurrogateKind` 연동).
  - **`SpectralOps`**: `fft_nd`, `rfft_nd`, `irfft_nd`, `stft`(`01` `c64`/`c128` + `08` Wirtinger 미분 연동).
  - **`TemporalScanOps`**: 3대 정준 스캔 모드 — ① 순차 `fused_scan`(SNN/RNN + `08::REMAT` Binomial Revolve $O(\log T)$ 재계산), ② `parallel_associative_scan` / Chunkwise `SSD`(Mamba-2 / Gated DeltaNet / RWKV-7 / **TTT**), ③ Log-Semiring `dp_scan`(`CTC`/`RNN-T` 음성 손실).
  - **`ScanSortOps` & `FusedRaggedEmbedding`**: 공용 `radix_sort`, `exclusive_scan`, `unique_consecutive`, `topk`, `box_nms`(MoE 토큰 치환 · CSR 구축 · 객체 탐지 NMS · LLM Top-P · 선택 3DGS `DiffTileRaster` 공용) 및 `FusedRaggedEmbedding`(`embedding_bag` + 희소 행 단위 갱신).
- **재할당 금지 고정 비트 `OpFlags(u64)`**: 알파벳 정렬 서수 재할당을 금지하고 명시적 비트 위치로 $O(1)$ 비트마스크 판정을 제공한다(`PURE`, `POINTWISE`, `REDUCTION`, `VIEW_META_ONLY`, `DATA_DEP_SHAPE`, `DATA_DEP_VALUE`, `PRNG_KEYED`, `LAYOUT_CONTIGUOUS`, `LAYOUT_EXACT_STRIDE`, `QUANT_FUSIBLE`, `PROBE_TRANSPARENT`, 및 `ADR-018` 추가 6비트: **`SPARSE_INVARIANT`**, **`SURROGATE_ADJOINT`**, **`ADD_ONLY_ACCUM`**, **`IRREGULAR_GATHER`**, **`FP32_COORD_REQUIRED`**, **`CHANNEL_LAST_PREFERRED`** [`NHWC`/`NDHWC`]).
- **`OpMeta` · `LayoutContract` · `AdjointPolicy` · 명명된 `ReturnSpec`**: L1 `04`와 L3a `09`가 100% 공용하는 `OpMeta::infer_meta` + `Precomputed`, 선언적 `LayoutContract::{AnyStrided, Contiguous, ColMajor, BlockAligned(u32)}`, 자동 미분 정책 `AdjointPolicy`, 정적 문서(`doc`)를 연산자 정의와 함께 단일 지점에 동결한다.
- **백엔드 독립 5축 수치 안전 정책 SSOT (`FiveAxisNumericPolicy`)**: 각 연산자의 ① 입력 승격 규칙, ② 누적 정밀도, ③ 저정밀도(FP16/BF16/FP8) 허용 여부, ④ 리덕션/소프트맥스 정밀도, ⑤ 역전파 정밀도 5축 정책을 백엔드와 무관한 단일 테이블로 고정하여 백엔드별 수동 오등록 드리프트를 차단한다. 특히 **`FP32_COORD_REQUIRED`** 플래그가 설정된 연산(`DeformableOps` 등)은 특징 텐서가 BF16/FP8이어도 **연속 샘플링 좌표가 절대 저정밀도로 양자화되지 않도록** `FiveAxisNumericPolicy`가 컴파일 타임 강제한다.
- **무-`.init_array` `const CORE_OP_TABLE` & 직교 Cargo Feature 프루닝**: `pub static CORE_OP_TABLE: &[OpDescriptor] = synop_opschema::ENABLED_OPS;`를 `synop_runtime_init()`(`OnceLock`)이 명시 참조하므로 ThinLTO `--gc-sections` 환경에서도 `.init_array`/`#[ctor]` 및 whole-archive 링커 플래그 0건으로 초기화된다. 직교 Cargo Feature 격자(`ops-{core,linalg,sdpa} × dtype-{fp8,quant-gguf,quant-mxfp4} × {train,inspect}`)로 엣지/모바일 바이너리를 컴파일 타임 프루닝한다.
- **불변 실행·컴파일 컨텍스트 (`ExecutionContext` & `CompileContext`)**: TLS 전역 가변 정책을 제거하고, L0/L1 실행 경계에는 32B `Copy` **`ExecutionContext`**(불변 `ComputePolicy` 내장: 정밀도·Denormal·결정론·SM 유보·SDPA·`probe_mask`)를, L1/L3a 컴파일 경계에는 `EvalBoundaryTrigger` 1회 스냅샷 **`CompileContext<'a>`**(`exec` + `CompilePolicy` + `ExecutionMode` + `CompileStance` + `recompile_limits` + `active_probe_sig` + `&DeviceCapabilitiesTable`)를 명시 배관한다.

```rust
// [01b / synop-opschema] Foundation #2 — no_std, 유일 의존성: synop-dtype
#[repr(transparent)] #[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub struct OpFlags(pub u64); // 명시적 고정 비트 위치 (서수 재할당 영구 금지)
impl OpFlags {
    pub const PURE: Self = Self(1 << 0);             pub const POINTWISE: Self = Self(1 << 1);
    pub const REDUCTION: Self = Self(1 << 2);        pub const VIEW_META_ONLY: Self = Self(1 << 3);
    pub const DATA_DEP_SHAPE: Self = Self(1 << 4);   pub const DATA_DEP_VALUE: Self = Self(1 << 5);
    pub const PRNG_KEYED: Self = Self(1 << 6);       pub const LAYOUT_CONTIGUOUS: Self = Self(1 << 7);
    pub const LAYOUT_EXACT_STRIDE: Self = Self(1 << 8); pub const QUANT_FUSIBLE: Self = Self(1 << 9);
    pub const PROBE_TRANSPARENT: Self = Self(1 << 10);
    // ADR-018 Fixed Bits (Never Reassigned)
    pub const SPARSE_INVARIANT: Self = Self(1 << 11);       pub const SURROGATE_ADJOINT: Self = Self(1 << 12);
    pub const ADD_ONLY_ACCUM: Self = Self(1 << 13);         pub const IRREGULAR_GATHER: Self = Self(1 << 14);
    pub const FP32_COORD_REQUIRED: Self = Self(1 << 15);    pub const CHANNEL_LAST_PREFERRED: Self = Self(1 << 16);
}

#[repr(C)] #[derive(Clone, Copy)]
pub struct ExecutionContext { // 32B Copy — TLS 전역 플래그 0
    pub precision: PrecisionPolicy, pub denormal: DenormalMode, pub deterministic: bool, pub _pad: u8,
    pub sm_carveout: u16, pub sdpa_pref: SdpaBackendPref, pub probe_mask: u64, // 0 == 0.0% Probe 바이패스
}

pub struct CompileContext<'a> { // EvalBoundaryTrigger 1회 스냅샷 -> 전 패스 불변 배관
    pub exec: ExecutionContext, pub mode: ExecutionMode, pub stance: CompileStance,
    pub recompile_limits: (u16, u16), pub active_probe_sig: u64, pub caps: &'a DeviceCapabilitiesTable,
}

pub static CORE_OP_TABLE: &[OpDescriptor] = synop_opschema::ENABLED_OPS; // synop_runtime_init() 명시 참조
```

---

## 2. Layer 0: `synop-hal` (독립 물리 프로세서, 6종 선택 역량 & 1급 Parallel-CPU)

### 2.1 물리 프로세서 독립성 계약 & 통합 가속기 HAL

각 물리 프로세서 드라이버(`CpuDevice`, `CudaDevice`, `RocmDevice`, `MetalDevice`, `VulkanDevice`, `TpuDevice`, `NpuDevice`)는 상호 의존성 0인 독립 플러그인으로 `IHardwareDevice`(`HardwareDevice`) 트레이트를 구현하며, 단일 프로세스 내 `RwLock<Vec<Arc<dyn HardwareDevice>>>` 레지스트리에서 **이종 멀티 가속기 동시 공존**과 무제한 OOT 등록(`E0046`/Stable C-ABI `synop_plugin_init`)을 지원한다.

- **정준 식별자 & 동기화 토큰**:
  - **`DeviceHandle { kind: DeviceKind, id: DeviceId(u32) }`**(C-ABI `SynopDeviceKind` 1:1 매핑).
  - **`HalEventToken { device: DeviceHandle, stream_id: StreamId, timeline_value: u64, pool_slot: u32 }`** (`Copy`, 24B, C-ABI `SynopEventToken`)을 L0–L6·FFI 공용 동기화 값 타입으로 단일화한다. 원시 이벤트 핸들(`EventHandle`)은 퍼-디바이스 `#[repr(align(CACHE_LINE_BYTES))] EventPool` 내부에만 은닉한다.
  - `query_event()`는 비차단이며 `NotReady`/OOM 시 sticky-error를 즉시 클리어하고, Drop-Safe 비동기 해제는 스트림별 HoL-Free `DeviceDeferredFreeQueue`(`VecDeque<(HalEventToken, DeferredBuf)>`)로 수행한다.
- **6종 선택적 역량 서브트레잇 (God-Interface 분해)**:
  - `IHardwareDevice` 하위 3종: **`IVmmMemoryBackend`**(`VmmMemoryBackend`: VA 예약·물리 청크 매핑/해제·P2P `set_peer_access`·`pal::HandleTransfer` IPC), **`IGraphCapture`**(`GraphCaptureBackend`: 2중 RAII 롤백 캡처·인스턴스 런치), **`IUmaMemoryBackend`**(`UmaMemoryBackend`: 4-티어 제로카피 힙).
  - `ICollectiveDriver` 하위 2종 + 분리 1종: **`ISymmetricMemoryBackend`**(`SymmetricMemoryBackend`: 128B 선두 시그널 패드 결합 VMM·4단계 `MulticastSetup`·`CommGeneration`·시스템 스코프 아토믹·지연 해제), **`IRdmaTransportBackend`**(`RdmaTransportBackend`: `pal::DynamicLib` NIXL/Mooncake/ibverbs, 부팅 1회 `register_slab` MR·`cache_peer_endpoint`·배치 스캐터-개더 `submit_batch`·CQ/`eventfd`·ARM64 `Release` 브리지), 분리 플러그인 **`IRendezvousStore`**(`RendezvousStore`: 3-OS `rustls`·핸드셰이크 워커 오프로드·`compare_set` 원자 취소).
- **벤더 드라이버 규율 (`VersionedDriverLoader` · Metal · Vulkan · Collective)**:
  - **CUDA/ROCm**: `pal::DynamicLib` 기반 `VersionedDriverLoader`(`cuGetProcAddress_v2` 최소 ABI 버전 핀닝 `12000/12030/12080/12090` + `Option<FnPtr>` 폴백, `device_count==0` 우아 강등), `(device, stream)`-바운드 벤더 BLAS 핸들·재사용 워크스페이스 슬랩 + 바운드 정수 키 LRU 플랜 캐시.
  - **Metal (`MetalUmaDeviceDriver`)**: 3단 AOT 메탈립 섀도잉(`metal_41 > 40 > basic`) + 4중 기능 게이트 + `include_bytes!` MSL + `commitAndContinue(16)`/인플라이트 CB ≤32 백프레셔 + 2 GiB 블릿 청킹 + `@autoreleasepool` + `MTLSharedEvent`.
  - **Vulkan (`VulkanPortableDriver`)**: Vulkan 1.2+ Timeline Semaphore + Push Constant(128B+) + 링 풀 + 1급 SSBO/BDA + `VK_KHR_cooperative_matrix`; Metal/Vulkan 양측 `#[repr(C, align(16))]` 셰이더 ABI `const_assert!`.
  - **독립 `ICollectiveDriver`**: 전 플러그인(NCCL/RCCL/PJRT-ICI/Gloo/Local Ring) `pal::DynamicLib` 런타임 로딩, `NcclCAbi` DI(공유 `api_mutex_` 0), `CollectiveCaps(u64)`, `split`/`shrink`/`reconfigure`, 단일 `CollectiveHandle`(GPU `start_event` 타임아웃·`CommMeta`·RAII `TimeoutLease`), `#[repr(C)] CollectiveFlightRecord` 링 스냅샷, 16B/FP8 SWAR 무동기 GPU NaN 검증.
- **비정형·희소·변형·스파이크·스펙트럴·정렬 가속기 커널 & Neuromorphic OOT (`03`, `ADR-018` · `ADR-019`)**:
  - **Degree-Aware `gSpMM`/`gSDDMM`**: 고차수 허브 정점은 Merge-Path / Warp-per-Row, 저차수 정점은 Thread-per-Row로 동적 분기하고 결정론적 세그먼트 축약(deterministic segmented reduction)을 보장한다.
  - **Zero-`im2col` 벡터화 `NHWC`/`NDHWC` Deformable 커널**: GPU `bf16x8`/`f32x4` 벡터 로드·보간과 결정론적 타일/워프 협력 역전파(tile/warp-cooperative backward)로 대량 `im2col` 중간 버퍼 실체화를 제거한다.
  - **Bitmask Add-Only `spike_matmul` & Neuromorphic OOT**: GPU warp-ballot 비트마스크 무곱셈 누적 커널을 제공하고, **`03::AcceleratorProbeRegistry`** 하위에 **`Loihi 2` / `Akida` / `SpiNNaker2`** Neuromorphic OOT 플러그인 경로를 정식 수용한다.
  - **런타임 동적 FFT & 공용 `ScanSortOps`/3DGS**: `pal::DynamicLib`으로 `cuFFT`/`hipFFT`를 런타임 로딩(정적 SDK 링크 0건, `GATE-03`)하고 네이티브 Metal/Vulkan FFT 셰이더를 제공하며, `radix_sort` · `exclusive_scan` · `unique_consecutive` · `topk` · `box_nms` 및 선택적 3D Gaussian Splatting **`DiffTileRaster`**(타일 비닝 + 전방→후방 알파 블렌딩) 커널을 통합한다.

```rust
// [03 / synop-hal] Unified HardwareDevice + 6 Optional Capability Traits
#[derive(Clone, Copy, Eq, PartialEq, Hash)] pub struct DeviceId(pub u32);
#[derive(Clone, Copy, Eq, PartialEq, Hash)] pub struct StreamId(pub u64);
#[derive(Clone, Copy, Eq, PartialEq, Hash)] pub struct DeviceHandle { pub kind: DeviceKind, pub id: DeviceId }
#[derive(Clone, Copy, Eq, PartialEq, Hash)] pub struct HalEventToken {
    pub device: DeviceHandle, pub stream_id: StreamId, pub timeline_value: u64, pub pool_slot: u32,
}
#[derive(Clone, Copy)] pub enum StreamLeaseKind { Dedicated, Pooled }

pub trait HardwareDevice: Send + Sync + 'static {
    type Buffer: DeviceBuffer; type Stream: ExecutionStream; type Kernel: CompiledKernel;
    fn handle(&self) -> DeviceHandle;
    fn capabilities(&self) -> &DeviceCapabilitiesTable;
    fn allocate(&self, bytes: usize, align: usize, hint: AllocHint) -> HalResult<Self::Buffer>;
    fn create_stream(&self, prio: StreamPriority, lease: StreamLeaseKind, part: Option<PartitionId>) -> HalResult<Self::Stream>;
    fn record_event(&self, stream: &Self::Stream, flags: EventFlags) -> HalResult<HalEventToken>;
    fn query_event(&self, token: &HalEventToken) -> HalResult<bool>;
    fn wait_event(&self, stream: &Self::Stream, token: &HalEventToken) -> HalResult<()>;
    fn elapsed_ms(&self, start: &HalEventToken, end: &HalEventToken) -> HalResult<f32>;
    fn compile_kernel(&self, spec: &KernelSpec) -> HalResult<Self::Kernel>;
    fn launch(&self, stream: &Self::Stream, k: &Self::Kernel, args: &KernelArgs, ctx: &ExecutionContext) -> HalResult<()>;
    fn copy_async(&self, stream: &Self::Stream, src: CopyEndpoint, dst: CopyEndpoint, bytes: usize) -> HalResult<()>;
    fn synchronize(&self, stream: &Self::Stream) -> HalResult<()>;
    fn shutdown(&self) -> HalResult<()>;
    fn as_vmm(&self) -> Option<&dyn VmmMemoryBackend> { None }
    fn as_graph_capture(&self) -> Option<&dyn GraphCaptureBackend> { None }
    fn as_uma_allocator(&self) -> Option<&dyn UmaMemoryBackend> { None }
}

pub trait CollectiveDriver: Send + Sync {
    fn caps(&self) -> CollectiveCaps;
    fn all_reduce(&self, buf: DeviceBufMut, op: ReduceOp, stream: StreamId, cfg: &CollectiveConfig) -> HalResult<CollectiveHandle>;
    fn split(&self, color: Option<u32>, key: u32) -> HalResult<Option<Box<dyn CollectiveDriver>>>;
    fn shrink(&self, exclude_ranks: &[u32], abort_mode: bool) -> HalResult<Box<dyn CollectiveDriver>>;
    fn reconfigure(&self, spec: &ReconfigureSpec) -> HalResult<u64>;
    fn snapshot_flight_ring(&self, out: &mut Vec<CollectiveFlightRecord>);
    fn swar_nan_check_async(&self, buf: DeviceBufRef, dtype: ScalarDType, flag_out: DeviceBufMut, stream: StreamId) -> HalResult<()>;
    fn as_symmetric_memory(&self) -> Option<&dyn SymmetricMemoryBackend> { None }
    fn as_rdma_transport(&self) -> Option<&dyn RdmaTransportBackend> { None }
}
// + 분리 플러그인: pub trait RendezvousStore: Send + Sync (3-OS rustls + compare_set 원자 취소)
```

### 2.2 1급 Parallel-CPU 아키텍처 (Frozen Decision G1-Q2, v1.3 강화)

1. **격리 전용 쓰레드 풀 & Zero-OpenMP**: 전역 풀(`rayon`) 및 외부 OpenMP 런타임(`libomp`/`libgomp`/`vcomp`) 사용을 전면 금지하고 `CpuDevice`별 독립 Chase-Lev Work-Stealing 풀을 소유한다. **락 외부 태스크 클로저 `Drop`**, **`O(1)` TLS `in_pool()`**, 0-할당 스택 **`SyncBarrier`**(`while self.remaining.load(Ordering::Acquire) != 0` 루프로 Spurious-Wakeup UAF 차단), `wake_all()` 완료 배리어를 강제한다. 기본 워커 수는 물리 코어 수(SMT 제외)이며 `CpuDeviceConfig`로 오버라이드 가능하다.
2. **코어 파티셔닝 (`CorePartition`) & OS Affinity/QoS 피닝**: 물리 코어를 논리 파티션(`CorePartition::Inference`, `CorePartition::Inspect`, L6 비동기 체크포인트 업로더용 `CorePartition::Io`)으로 분리·피닝해 캐시 및 지연 간섭을 원천 차단한다(상세 OS 매핑은 [07-cross-platform-pal.md](07-cross-platform-pal.md)).
3. **Adaptive Cost Dispatcher & FLOP/Byte `wake_subset(k)`**: 소규모 연산(`< inline_threshold`)은 호출 쓰레드에서 즉시 실행하고, 중/대규모 연산은 FLOP/Byte 비용 모델로 산출한 최소 워커 수만 선별 기상하는 **`wake_subset(k)`**를 사용한다. 워커는 기본 `50 µs` 스핀 대기 후 `pal::FutexWord` 기반 OS 파킹으로 전환한다.
4. **2 MiB THP · 플랫폼 캐시라인 · 64B 테일 패딩 · First-Touch NUMA & 비동기 스트림 직결**: `>= 2 MiB` 청크는 실제 **2 MiB 경계 정렬 + `MADV_HUGEPAGE`**로 할당하고, 플랫폼별 `CACHE_LINE_BYTES`(Apple Silicon `128B` / x86·기타 `64B`) 정렬 및 64B 테일 패딩(`ctx == data`)을 적용한다. 병렬 워커의 First-Touch 초기화로 로컬 NUMA 노드에 페이지를 배치하며, **`CpuStreamQueue → DeferredFreeQueue`** 이벤트 게이트를 직결해 CPU도 GPU와 동일한 1급 비동기 `IHardwareDevice` 계약을 완성한다.
5. **런타임 SIMD(SVE/RVV VLA) · `DenormalGuard` · 아레나 BLIS · 2D 타일드 CPU 어텐션 & 비정형/스펙트럴 CPU 커널 (`ADR-018` · `ADR-019`)**: write-once `AtomicPtr(Relaxed)` + 다운그레이드 전용 `SYNOP_CPU_ISA`, `#[target_feature]` 격리 마이크로커널(`AVX-512F/BF16/VNNI` → `AVX2+FMA` → `ARM NEON` → **ARM SVE / RISC-V RVV VLA(`svcntw`/`vsetvl`)** → `Scalar`), 커널 스코프 RAII **`DenormalGuard`**(x86 MXCSR / AArch64 전체 64b `FPCR`+`FZ16` 보존), 순수 정수 FP8 SIMD 코덱, 배치 불변 마스킹 테일(특이 도메인 `1.0` 패딩) + 4-way FP32/SIMD 트리/128B 정렬 리덕션을 제공한다. BLIS 3중 캐시 타일링은 **워커 아레나 패킹 재사용**과 Fused Dequant Micro-Kernel(`GGUF Q4_K/Q8_0`, `FP8`)을 통합하며, **2D 타일드 온라인 소프트맥스 CPU 어텐션**, **CPU Stockham SIMD FFT**(`SpectralOps`), **Zero-`im2col` AVX-512/NEON/SVE 4/8-코너 FMA Deformable 커널**, **AVX-512 비트마스크 add-only `spike_matmul`**, Degree-Aware 병렬 CPU `gSpMM`/`ScanSortOps`를 1급 커널로 포함한다.

---

## 3. Layer 1: `synop-compute` (`UnifiedProcessor`)

모든 물리 프로세서(CPU/GPU/TPU/NPU 단일·이종·분산 메쉬)를 하나의 가상 연산 컴포넌트로 통합한다.

### 3.1 MLX 스타일 Lazy SSA Graph, 기하 정규화 & 보수적 융합
- **Lazy Graph, 1급 `SparseLayout` & Eval 경계**: 연산은 `OpNode` (`op: OpCode`, `flags: OpFlags`, `sharding: ShardingSpecId(4B)`, `layout_contract: LayoutContract`)로 지연 기록되며, `04`↔`09` 공용 `OpMeta::infer_meta(&mut SymEngine, ...)` + `Precomputed`, ARM64 TBI/MTE 안전 **8B 아레나 태그 `SymDim(i64)`**, 1급 **`RaggedLayout { offsets_buf, max_seqlen, min_seqlen }`** 및 1급 **`SparseLayout`**(`CSR` / `CSC` / `COO` / `BCSR` / `SparseVoxel3D` / `EventStreamAER` — `RaggedLayout` 및 `07::BlockMaskSpec`(`BCSR`)과 통합 표현)을 사용한다. `EvalBoundaryTrigger`에서 불변 **`&CompileContext`를 1회 스냅샷**해 전 패스에 배관하며(TLS 조회 0회), 최소 의존 서브그래프(Minimal Backward Slice)만 컴파일·실행한다(`ExecutionMode::Eager` 전환 지원).
- **다중 오퍼랜드 기하 정규화 (`MultiOperandGeometryNormalizer`)**: 다중 오퍼랜드 `reorder`/`coalesce`, `collapse_dims(exclude_dim)`(`dims == 0` 가드 & `NC11` 순열 보존), 선언적 `LayoutContract` IR 전파, 하드웨어 스케일 `SwizzleType` 사전 전파 및 대칭 `0 → i64::MAX` SDPA 물리 레이아웃 매칭을 수행한다.
- **`OpFlags(u64)` $O(1)$ 퓨전 & 비정형/변형/정렬 하강 (`ADR-018` · `ADR-019`)**: 연속 Elementwise 융합, `Dequant + MatMul → FusedQuantMatMul`, QDQ→`ScaledMatMul`+Epilogue, 능력 주도 SDPA 하강에 더해, ① **자동 `Gather -> EdgeFn -> Scatter` (`gSDDMM` + `gSpMM`) 퓨전**(중간 `[|E|, d]` 엣지 피처 HBM 실체화 **0**), ② **Zero-`im2col` `offset/mask -> deform_sample_aggregate -> out_proj` 퓨전**(`FP32_COORD_REQUIRED` · `CHANNEL_LAST_PREFERRED` 준수), ③ **`ScanSortOps`**(`radix_sort`/`exclusive_scan`/`unique_consecutive`/`topk`/`box_nms` · 선택 3DGS `DiffTileRaster` 타일 비닝) 공용 하강을 피크 메모리·대역폭·레지스터 압력·역양자화 통합 비용 함수로 결정한다.
- **보수적 In-Place 증명 & 2D Strip-Packing**: `OverlapProof::{Disjoint, Aliased, TooHard}`에서 **`TooHard → 안전 신규 출력 슬롯`**으로 보수적 폴백하며, 3계층 의존성(`MemoryDep`/`AliasDep`/`OrderDep`) · **`ManagedTensorRanges`** 역방향 에일리어스 수명 확장 · $O(\log N)$ 세그먼트 트리 · 간접 주소(`DynamicSlice`/`Gather`) 고정점 오염 전파 · 디바이스 무관 Best-Fit / **2D Strip-Packing** 단일 슬랩 오프셋 플래너를 구동한다.
- **32비트 인덱싱 증명 & 커널 런치**: `|stride|` 절댓값을 포함한 32비트 인덱싱 증명(`1 + sum((size - 1) * |stride_bytes|) <= i32::MAX`) + Granlund-Montgomery **`IntDividerU32`** + **`SplitUntil32Bit`** + `coalesced_rank` 경량 ABI + 선택적 `03::IGraphCapture` 직접 하강(`StatelessPrngSplitter`로 조건부 `if`/`while` RNG 무제약) + `09` 공용 `KernelConstraintPred` 및 `Arc<AtomicU64>` 세대 토큰을 제공한다.

### 3.2 하이브리드 메모리 풀, VMM, 자동 `recordStream` & `PinnedStagingRing`
- **불변 `Arc` `cow_clone`, 자동 `recordStream` & 통합 9-variant `BufferRole`**:
  - `cow_clone`은 불변 `Arc<UnifiedBuffer>` $O(1)$ 공유로 고정한다(Eager 2× HBM COW 전면 폐기; 쓰기 재사용은 `04` SSA Liveness 증명 전속).
  - 모든 커널·통신 경계에서 `AutoStreamUseTracker`(`SmallVec<[StreamKey; 4]>`)로 소비자 스트림을 자동 태깅(`record_stream`)하고 `limbo_bytes = active - allocated` 워터마크를 추적한다. `ExternalBufferRegistry`는 `SynopExternalDeleter`에도 내부 풀과 동등한 `record_stream` 규율을 적용한다.
  - 3중 풀 격리(`PoolKind::{ Regular, CommP2P { alloc_id /* pal::Csprng */ }, NeverReuseButFree }`)와 L1 `05`·L3b `11` 공용 통합 9-variant **`BufferRole::{ Param, ShardedParam, UnshardedSlot, Grad, Activation, StateSlot, CommStaging, OptState, Temp }`**를 1급 태그로 부여한다.
- **4종 비재귀 샤드 풀 · VMM · 그래프 전용 풀 · 대칭 슬랩 풀**:
  - `UmaZeroCopyAllocator`: 4-티어 Placement Heap(`8/32 MiB/1 GiB/2 MiB align`) + 32버킷 + Low/High 워터마크.
  - `DiscreteSlabBuddyPool`: 67-샤드 정렬 포인터 맵(스택 0-할당 키) + 16분할 라운딩 + 하위 **`VmmExpandableBacking`**(`IVmmMemoryBackend`: 2/20 MiB 청크, `VaReserveClassCap`, P2P `set_peer_access`) + 하위 **`SymmetricSlabPool`**(`no_split`, `use_on_oom=false`, `BTreeMap` $O(\log N)$, `SymmetricPoolScope`).
  - **`GraphPrivatePoolManager`**: VA 격리, 정적 DAG 선행자 증명, `PoolCheckpointState` 분기 스냅샷/복원, 캡처 선행 device+host 라우팅 & 2중 RAII 롤백, 호출자 출력 Zero-Clone 리플레이, `(StreamId, StreamGenId)` ABA 방지.
  - `PagedBlockPool`: 고정 크기 블록 할당기(L5 Paged KV-Cache 기반, 부팅 1회 RDMA MR 등록 호환, `RaggedLayout` 연동).
  - **`PinnedStagingRing` ($K \ge 2$, 순수 DMA)**: `IHardwareDevice` 바인딩 · 5단계 락 · 락 밖 RAII `PendingHostFrees` · 스트림별 HoL-Free `VecDeque<(HalEventToken, BlockId)>` · 유휴 CPU 0% · 64 MiB H2D 가중치 스테이징 · **다중 슬롯($K \ge 2$) D2H 체크포인트 `HalEventToken` 펜스 & L6 `release_slot()` 백프레셔**(L1 내부에 체크포인트 저장·버저닝 로직 0%, INV-5 준수).
- **락 외부 4단계 `OomPressureGuard` & `IMemoryTelemetry`**: OOM 시 락 외부에서 `Drain(+PendingHostFrees) → Evict/Offload → Rematerialize → UnmapUnusedVmmChunks` 4단계 머신을 실행하고, 고정 링버퍼 `IMemoryTelemetry`로 `synop-inspect`에 무스톨 보고한다.
- **UVA/Pinned/RDMA Graph Feature Store & HBM↔Host↔NVMe 3계층 임베딩 캐시 (`05`, `ADR-018` · `ADR-019`)**:
  - **Graph Feature Store & Halo-Node 교환**: `PinnedStagingRing` + `03::IRdmaTransportBackend` 위에서 초대규모 그래프 정점 특징을 UVA/Pinned/원격 RDMA로 무복사 페칭하고, 분산 파티션 경계의 Halo-node 특징을 선형 SSA 통신 토큰으로 교환한다.
  - **HBM↔Host↔NVMe 3계층 Ragged 임베딩 캐시**: `04::RaggedLayout` 기반 RecSys/DLRM 초거대 임베딩 테이블(`07::FusedRaggedEmbedding`)의 핫 키는 HBM, 웜 키는 Host Pinned, 콜드 키는 NVMe로 계층화하고 `05` **Table / Col / Row `AllToAll`** 샤딩 통신과 직결한다.

### 3.3 1급 `DeviceMesh`, CuTe `MeshLayout` & 선형 SSA 집합 통신
- **CuTe 행-우선 `MeshLayout` / `FlatLayout`**: 임의 순열 `slice`, 루트 `CommGroupRegistry` 일괄 `abort`, CooR `Op::MeshCoord`, `SimulatedMeshDriver`, L6 읽기 전용 `local_hypercube_slice -> ChunkBounds`(INV-5)를 제공한다.
- **직교 `Placement` + `ShardOrder` & 우선순위 큐 1D→ND 전파**: `Placement::{ Replicate, Shard { dim }, StridedShard { dim, split_factor: SymDimId }, Partial(ReduceOp) }`와 `ShardOrder`를 직교 분리하고, 1D `SingleDimShardingRule`을 우선순위 큐로 ND 확장하여 Bounded 4B `ShardingSpecId`로 인터닝한다.
- **무상태 Dijkstra `Redistribute`, 선형 SSA `(TensorVal, AsyncToken)` & 고정 `ArenaSlotBinding`**:
  - 실측 토폴로지 비용 기반 무상태 Dijkstra `Redistribute`로 집합 통신을 삽입하며, 모든 비동기 통신은 **선형 SSA 토큰 불변식**(`(%y_inflight, %tok) = comm.all_reduce.start %x` → `%y = comm.wait %y_inflight, %tok`, 정확히 1회 소비)으로 컴파일 타임 검증한다.
  - FSDP식 파라미터 수집·해제는 런타임 `storage.resize_(0↔N)` 대신 **컴파일 타임 SSA `Unshard`/`Reshard` + 고정 오프셋 `ArenaSlotBinding`**으로 정적 배정한다.
  - **`StreamKey { device: DeviceHandle, id: StreamId, gen: StreamGenId }`**와 7-variant **`StreamRole::{ Compute, CommAllGather, CommReduceScatter, CommAllReduce, ParamCopyIn, DmaOffload, Inspect }`** 기반의 다중 스트림 프리페칭 및 동일 스트림 Event Elision을 수행한다.

```rust
// [05 / synop-compute::memory & mesh] Canonical Types (CA-01, CA-03, CA-05, CA-08)
#[repr(u8)] #[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub enum BufferRole {
    Param, ShardedParam, UnshardedSlot, Grad, Activation, StateSlot, CommStaging, OptState, Temp,
}
#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub enum StreamRole {
    Compute, CommAllGather, CommReduceScatter, CommAllReduce, ParamCopyIn, DmaOffload, Inspect,
}
#[derive(Clone, Copy, Eq, PartialEq, Hash)] pub struct StreamGenId(pub u64);
#[derive(Clone, Copy, Eq, PartialEq, Hash)] pub struct StreamKey {
    pub device: DeviceHandle, pub id: StreamId, pub gen: StreamGenId,
}
pub struct ArenaSlotBinding { pub slot_id: u32, pub byte_offset: u64, pub byte_len: u64, pub role: StreamRole }
```

### 3.4 `ExecutableProgram`
L2 독립 행렬 파이프라인과 L3a JIT/AOT 컴파일러가 공통 소비하는 자족적 실행 프로그램이다.

---

## 4. Layer 2: `synop-tensor` (독립 행렬 · 텐서 · 선형대수 엔진)

- **Zero-NN-Dependency & `<= 128B` 구체 치수 메타데이터**:
  - 의존성은 오직 `synop-dtype`, `synop-opschema`, `synop-compute`뿐이며, `synop-nn` · Autograd · `PyObjectSlot` · `VariableVersion` · `ExtraMeta` **0B**를 컴파일러와 `GATE-01`이 강제한다.
  - **`InlineShapeStrides`**(`<= 5D` `[i64; 10]` 인라인, `> 5D` 불변 `Box<[i64]>`, 비교는 `0..rank` 슬라이스 한정) + 1B **`LayoutFlags(u8)`** + **`const_assert!(size_of::<TensorMeta>() <= 128)`**을 확정한다. L2 핫패스는 구체 치수(`i64`) 전용이며, 8B 아레나 태그 `SymDim(i64)`은 `04`/`09` IR에만 격리한다.
- **View · `QuantLayoutDescriptor` · `ScaledBlas v2` · `u128` Einsum**:
  - Dense 0-copy `Strides/Offset` 변환, `collapse_dims(exclude_dim)` + 대칭 `0 → i64::MAX` 물리 차원 보존 + GQA 0-copy 브로드캐스트.
  - **`QuantLayoutDescriptor`**: 논리 형상 `(M, K)`와 블록 양자화 스펙을 보존하여 `K_multiplier=2` 물리 크기 누출을 원천 제거한다(벤더 스위즐 레이아웃 바인딩은 `04`/HAL 위임).
  - **`ScaledBlas v2`**: 6종 명시적 `ScalingType`(`TensorWise`, `RowWise`, `BlockWise1x16`, `BlockWise1x32`, `BlockWise1x128`, `BlockWise128x128`) + 다단계(NVFP4) `ScalingRecipe` + 사전 정렬 검증.
  - `EinsumPathOptimizer`: `u128`/포화 산술 기반 연쇄 수축 DP.
- **Standalone `linalg` & 네이티브 `RandomizedSpectralEngine` (Frozen Decision G1-Q3, v1.3 확정)**:
  - **`ExactDecompositionEngine`**: `svd`, `qr`, `eigh`, `cholesky`, `solve`, `inv`, `norm`, `cond` — **CPU 배치 병렬화(`02` 격리 풀) + GPU 비동기 디바이스 `info` 텐서(블로킹 D2H 스톨 제거) + 단일 재사용 워크스페이스 슬랩 + LAPACK `f32::next_up()` `+1 ULP` 워크스페이스 쿼리 가드(`> 2^24`)**.
  - **`RandomizedSpectralEngine`**: 대형 파라미터·그래디언트 행렬의 실시간 스펙트럼 분석을 위한 L2 1급 네이티브 구현 — **HMT `randomized_svd` · Lanczos `top_singular_values` · Hutch++ Trace · `effective_rank` · `stable_rank` · Subspace Principal Angles**, 및 `synop-nn` 의존성 0(`INV-3`)으로 단독 실행되는 **독립 Graph Laplacian · PageRank · Spectral GNN** 연산을 제공한다.
- **희소 텐서 · 불변 그래프 토폴로지 · 등변 텐서곱 · 독립 FFT (`06`, `ADR-018` · `ADR-019`)**:
  - **`SparseTensor` & `GraphTopology`**: `04::SparseLayout` 위의 1급 희소 텐서와 불변 이중 **`CSR`/`CSC` 뷰** `GraphTopology`를 제공해 순전파(row-major `CSR`)와 결정론적 역전파(col-major `CSC`)가 메타 복사 없이 공유한다.
  - **`SegmentedTensorProduct`**: Equivariant `E(3)/SE(3)` Clebsch-Gordan 세그먼트 텐서곱(`01b::segmented_tp`)의 L2 독립 실행 경로.
  - **`synop-tensor::fft`**: `01` `c64`/`c128` 복소 텐서 기반 `fft_nd`/`rfft_nd`/`irfft_nd`/`stft` 독립 신호·PDE 스펙트럴 엔진(`02` Stockham SIMD / `03` 동적 `cuFFT`·`hipFFT`·Metal/Vulkan FFT 하강).

```rust
// [06 / synop-tensor] Zero-NN-Dep, Concrete-Dim Hot Path, <= 128B TensorMeta Budget (CA-02)
#[repr(transparent)] #[derive(Clone, Copy, Eq, PartialEq)]
pub struct LayoutFlags(pub u8); // bit0=CONTIGUOUS | bit1=CHANNELS_LAST | bit2=CHANNELS_LAST_3D | bit3=NON_OVERLAPPING_DENSE

pub enum InlineShapeStrides { // <=5D 힙 할당 0, memmove 0; 비교는 0..rank 슬라이스 한정
    Inline { rank: u8, data: [i64; 10] }, // sizes[0..rank] | strides[5..5+rank]
    Heap   { rank: u8, data: Box<[i64]> },
}

pub struct TensorMeta { // 구체 치수 전용 (PyObjectSlot / AutogradMeta / VariableVersion / ExtraMeta 0B)
    pub shape_strides: InlineShapeStrides,
    pub storage_offset: i64,
    pub format: StorageFormat,
    pub quant_layout: Option<QuantLayoutDescriptor>,
    pub flags: LayoutFlags,
    pub sharding: Option<ShardingSpecId>,
}
const _: () = assert!(core::mem::size_of::<TensorMeta>() <= 128);

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub enum ScalingType { TensorWise, RowWise, BlockWise1x16, BlockWise1x32, BlockWise1x128, BlockWise128x128 }
pub struct ScalingRecipe { pub lhs: SmallVec<[ScaleSpec; 2]>, pub rhs: SmallVec<[ScaleSpec; 2]>, pub accum: ScalarDType }
```
