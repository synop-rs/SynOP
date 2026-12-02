# 01. Compute & Numeric Core Specification (`synop-dtype` · `synop-hal` · `synop-compute` · `synop-tensor`)

> **Status**: Design Frozen (Baseline v1.0)
> **Diagrams**: [01-dtype-and-quantization.puml](diagrams/06-class/puml/01-dtype-and-quantization.puml) · [01-parallel-cpu-dispatch.puml](diagrams/05-sequence/puml/01-parallel-cpu-dispatch.puml) · [01-unified-processor-lifecycle.puml](diagrams/07-state-activity/puml/01-unified-processor-lifecycle.puml)

## 1. Foundation: `synop-dtype` (Pure Rust 수치 타입 & 블록 양자화 엔진)

외부 의존성 0(`no_std` 호환)의 단일 진실 원천(SSOT)으로서, 표준 Rust가 제공하지 않는 모든 저비트 부동소수점과 블록 양자화 스토리지를 정의한다.

### 1.1 수치 타입 및 스토리지 계약
- **`StorageFormat`**:
  - `Dense(ScalarDType)`: `Bool`, `U8/I8/I16/I32/I64/U32/U64`, `F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F16`, `BF16`, `TF32`, `F32`, `F64`, `CustomFloat(FloatSpec)`.
  - `BlockQuantized(QuantBlockSpec)`: `GgufQ4_0`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufQ8_0`, `GgufIq2Xxs`, `Mxfp4E2M1`, `Mxfp8E4M3`, `Nf4`, `AwqInt4`, `GptqInt4`, `BitNet158`.
- **일반화 소프트웨어 부동소수점 (`FloatSpec`)**: `(exp_bits, mantissa_bits, bias, has_inf, has_nan, supports_subnormal)` 기반으로 `BF16(8,7)`, `F16(5,10)`, `FP8_E4M3FN(4,3)`, `TF32(8,10)` 및 비표준 실험용 비트폭까지 비트-정확 `SoftFloat` 인코딩/디코딩/연산을 제공한다.
- **반올림·스케일링·누적 규약**:
  - `RoundingMode`: `NearestEven`, `TowardZero`, `Stochastic(PrngKey)`.
  - `ScaleGranularity`: `PerTensor`, `PerChannel(axis)`, `PerGroup(group_size)`, `MicroScaling(block_size)`.
  - 저비트 GEMM의 기본 누적 타입은 `F32`(명시적 오버라이드 가능).
- **블록 양자화 뷰 불변식 (Frozen Decision G1-Q1)**:
  - `BlockQuantized` 텐서는 **블록 경계에 정렬된 슬라이스**만 Zero-Copy로 허용한다. 블록 내부를 절단하는 비정렬 슬라이스는 암묵적 대량 역양자화 OOM을 막기 위해 명시적 오류 또는 `lazy_dequant` 옵트인을 요구한다.

---

## 2. Layer 0: `synop-hal` (독립 물리 프로세서 & 1급 Parallel-CPU)

### 2.1 물리 프로세서 독립성 계약
각 물리 프로세서 드라이버(`CpuDevice`, `CudaDevice`, `RocmDevice`, `MetalDevice`, `VulkanDevice`, `TpuDevice`, `NpuDevice`)는 상호 의존성 0인 독립 플러그인으로 `HardwareDevice` 트레이트를 구현한다.

```rust
pub trait HardwareDevice: Send + Sync + 'static {
    type Buffer: DeviceBuffer;
    type Stream: ExecutionStream;
    type Event: SyncEvent;
    type Kernel: CompiledKernel;

    fn descriptor(&self) -> &DeviceDescriptor;
    fn capabilities(&self) -> &DeviceCaps;
    fn allocate(&self, bytes: usize, align: usize, hint: AllocHint) -> HalResult<Self::Buffer>;
    fn create_stream(&self, priority: StreamPriority, partition: Option<PartitionId>) -> HalResult<Self::Stream>;
    fn record_event(&self, stream: &Self::Stream) -> HalResult<Self::Event>;
    fn wait_event(&self, stream: &Self::Stream, event: &Self::Event) -> HalResult<()>;
    fn compile_kernel(&self, spec: &KernelSpec) -> HalResult<Self::Kernel>;
    fn launch(&self, stream: &Self::Stream, kernel: &Self::Kernel, args: &KernelArgs) -> HalResult<()>;
    fn copy_async(&self, stream: &Self::Stream, src: CopyEndpoint, dst: CopyEndpoint, bytes: usize) -> HalResult<()>;
    fn synchronize(&self, stream: &Self::Stream) -> HalResult<()>;
}
```

- **Drop-Safe 비동기 해제**: 버퍼 drop 시 참조 스트림의 마지막 `Event` 완료 전까지 `DeferredFreeQueue`에 보관한다.
- **독립 `CollectiveDriver`**: `AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`, `Broadcast`, `P2P`를 `HardwareDevice`와 분리된 플러그인(NCCL/RCCL/PJRT/Gloo/Local Ring)으로 구현한다.

### 2.2 1급 Parallel-CPU 아키텍처 (Frozen Decision G1-Q2)
1. **격리 전용 쓰레드 풀**: 전역 풀(`rayon` 등) 사용을 금지하고 `CpuDevice`별 독립 Work-Stealing 풀을 소유한다. 기본 워커 수는 **물리 코어 수**(SMT 제외)이며 `CpuDeviceConfig`로 오버라이드 가능하다.
2. **코어 파티셔닝 (`CorePartition`) & OS Affinity 피닝**: 물리 코어를 논리 파티션(예: 서빙 추론용 `0..15`, 백그라운드 포렌식/SVD 분석용 `16..19`)으로 분리·피닝해 캐시 및 지연 간섭을 원천 차단한다.
3. **Adaptive Cost Dispatcher & Hybrid Spin-Park**: 소규모 연산(`< inline_threshold`)은 호출 쓰레드에서 즉시 실행하고, 중/대규모 연산만 필요한 워커 수 `k` 또는 전체 파티션을 활성화한다. 워커는 기본 `50 µs` 스핀 대기 후 OS 파킹(`futex`/`condvar`)으로 전환한다.
4. **64B 캐시라인 정렬 + NUMA First-Touch**: 모든 버퍼는 64바이트 이상 정렬되며, 병렬 워커의 First-Touch 초기화로 로컬 NUMA 노드에 페이지를 배치한다.
5. **BLIS 3중 캐시 타일링 + 런타임 SIMD + Fused Dequant Micro-Kernel**: L1/L2/L3 크기 기반 `(MC, KC, NC)` 타일링 + CPUID 런타임 디스패치(`AVX-512F/BF16/VNNI` → `AVX2+FMA` → `ARM NEON` → `Scalar`). `GGUF Q4_K/Q8_0` 및 `FP8` 가중치는 레지스터/L1 내에서 즉시 역양자화하며 FMA 누적한다.

---

## 3. Layer 1: `synop-compute` (`UnifiedProcessor`)

모든 물리 프로세서(CPU/GPU/TPU/NPU 단일·이종·분산 메쉬)를 하나의 가상 연산 컴포넌트로 통합한다.

- **MLX 스타일 Lazy Graph & Eval 경계**: 연산은 SSA `OpNode`로 지연 기록되며, 명시적 `eval(&[NodeId])`, 호스트 읽기, 제어 흐름 분기, 또는 그래프 깊이/메모리 임계치 도달 시 최소 의존 서브그래프(Minimal Backward Slice)만 컴파일·실행한다. 디버깅용 `ExecutionMode::Eager` 전환을 지원한다.
- **Fusion & Quantization Lowering**: 연속 Elementwise 체인 융합, `Dequant + MatMul → FusedQuantMatMul` 자동 치환, `FP8 ScaledMatMul` 매칭, Liveness + RefCount==1 증명 기반 자동 In-place 버퍼 재사용.
- **Unified & Paged Memory Pool**: UMA 장치 제로 카피 공유, Discrete 장치 Slab/Buddy Sub-allocator + 비동기 Pinned Ring + **고정 크기 Paged Block Allocator**(L5 Paged KV-Cache 기반). OOM 방어를 위해 `DeferredFree 회수 → 오프로드/Rematerialization → 재시도` 순으로 동작한다.
- **`DeviceMesh` & `ShardingSpec`**: N차원 프로세서 메쉬 위 텐서 샤딩 메타데이터 관리 및 자동 `CollectiveOp` 삽입.
- **`ExecutableProgram`**: L2 독립 행렬 파이프라인과 L3a JIT 컴파일러가 공통 소비하는 자족적 실행 프로그램.

---

## 4. Layer 2: `synop-tensor` (독립 행렬 · 텐서 · 선형대수 엔진)

- **Zero-NN-Dependency**: 의존성은 오직 `synop-dtype` + `synop-compute`뿐이며, 뉴럴넷·Autograd·모델에 대한 의존성 0을 컴파일러가 강제한다.
- **View / Matrix / Quant Ops**: Dense 0-copy `Strides/Offset` 변환, `matmul`/`bmm`/`scaled_matmul`/`quantized_matmul`/`einsum`, `quantize`/`dequantize`.
- **Standalone `linalg` (Frozen Decision G1-Q3)**: Exact 분해(`svd`, `qr`, `eigh`, `cholesky`, `solve`, `inv`, `norm`, `cond`)와 대형 파라미터·그래디언트 행렬의 실시간 분석용 고속 스펙트럼 연산(**`randomized_svd`, `top_singular_values`, `effective_rank`, `stable_rank`**)을 모두 1급 연산으로 제공한다.
