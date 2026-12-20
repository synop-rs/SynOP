# `DenseTensor`와 캐싱 할당자(Caching Allocator)란 무엇인가?

:::tldr
- **목표** | `ComputeContext`, `DenseTensor`, `CachingAllocator`, `PooledBuffer`가 스텝별 할당 병목을 제거하고 제로카피 뷰를 제공하는 원리를 이해합니다.
- **파이프라인** | `DenseTensor::allocate` -> `CachingAllocator::allocate` -> `PooledBuffer` (2의 거듭제곱 버킷) -> `Drop::drop` -> `recycle`
- **보장** | 최소 256바이트 버킷·정렬, 버킷당 상한(`MAX_CACHED_PER_BUCKET = 256`), 모든 `Arc<dyn HardwareDevice>` 대상 RAII 재사용, 락프리 `DeviceNumericStatus` 래치.
:::

---

## 1. `synop-compute`의 핵심 메모리 계층

학습·추론의 매 스텝은 수십 개의 단명 활성화 텐서를 생성하고 폐기합니다. 텐서마다 OS(`mmap`/`malloc`)나 GPU 드라이버(`cuMemAlloc`/`cuMemFree`)를 호출하면 메모리 관리가 곧 전체 병목이 됩니다.

SynOP은 디바이스 소유권, 블록 풀링, 텐서 메타데이터를 네 개의 타입으로 분리합니다. 이를 통해 CPU·CUDA·ROCm·Metal·Vulkan·TPU 전반의 핫 루프에서 드라이버 할당을 제거합니다.

:::cards
@card [컨텍스트] `ComputeContext`
디바이스 핸들, 전용 `ExecutionStream`, `CachingAllocator`, 멀티 IR `kernel_cache`, 락프리 `DeviceNumericStatus` 래치를 소유합니다. 벤더 서비스는 `TypeId` 키 기반 `ServiceInitMap`에 저장해 특정 벤더 필드에 종속되지 않습니다.

@card [풀] `CachingAllocator`
모든 `Arc<dyn HardwareDevice>` 위에서 2의 거듭제곱 크기 클래스 자유 리스트(`HashMap<usize, Vec<Box<dyn DeviceBuffer>>>`)를 유지합니다. `cache_hits`, `cache_misses`, `live_bytes`, `cached_bytes`를 `Relaxed` 원자 카운터로 추적합니다.

@card [RAII] `PooledBuffer`
`Box<dyn DeviceBuffer>`와 `logical_len`, 올림된 `bucket_len`, `Arc<CachingAllocator>`를 함께 감쌉니다. `Drop` 시 드라이버 해제 API를 호출하는 대신 물리 블록을 자유 리스트로 반환합니다.

@card [텐서] `DenseTensor`
`TensorMetaSpec`, 8레인 `strides: [i64; 8]`, `ScalarDType`, `StorageFormat`을 `storage: Arc<PooledBuffer>`와 짝짓습니다. `NVFP4`, `MXFP4`, `NF4`, `AWQ` 같은 블록 양자화 포맷을 위해 선택적 `quant_scales` 버퍼도 보관합니다.
:::

```mermaid
flowchart TD
    subgraph API["텐서 및 연산 계층 (synop-compute)"]
        CTX["ComputeContext<br/>stream + kernel_cache + ServiceInitMap"]:::copper
        TENS["DenseTensor<br/>meta + strides[8] + Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>제로카피 Arc::clone(&amp;storage)"]:::copper
    end

    subgraph POOL["L1 캐싱 블록 할당자 (allocator.rs)"]
        BUCKET["bucket_size(bytes)<br/>bytes.max(256).next_power_of_two()"]:::teal
        FREELIST["free_buckets HashMap&lt;usize, Vec&lt;Box&lt;dyn DeviceBuffer&gt;&gt;&gt;<br/>상한: 버킷당 256블록"]:::teal
        PB["PooledBuffer (RAII)<br/>logical_len + bucket_len + Drop 시 recycle"]:::teal
    end

    subgraph HAL["synop-hal 디바이스 경계"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU / CUDA / ROCm / Metal / Vulkan / TPU"]
        STAT["DeviceNumericStatus<br/>4B AtomicU32 NaN / +Inf / -Inf 래치"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"캐시 히트"| PB
    FREELIST -->|"캐시 미스"| DEV --> PB
    PB -->|"Drop::drop"| FREELIST
    CTX --> STAT
```

---

## 2. 왜 스텝별 `malloc`/`cudaMalloc`이 처리량을 떨어뜨리는가?

드라이버 할당자는 드물고 큰 요청에 맞춰 설계되어 있습니다. GPU에서 `cuMemAlloc`과 `cuMemFree`는 명령 스트림을 직렬화하거나 커널 모드 페이지 테이블 갱신을 유발합니다.

CPU에서도 스텝마다 수 MB 버퍼를 새로 할당하면 페이지 폴트와 TLB 교체가 쌓입니다. 2의 거듭제곱 캐싱 풀은 워밍업 때 드라이버 비용을 한 번만 치르고 이후 스텝은 버킷 pop 한 번으로 처리합니다.

:::compare
@col bad 스텝별 직접 `malloc` / `cuMemAlloc`
- 임시 활성화 텐서마다 OS 페이지 폴트나 GPU 드라이버 동기화가 발생합니다.
- 가변 텐서 크기가 장시간 실행 시 디바이스 메모리를 조각내 재사용을 막습니다.
- 텐서 드롭 즉시 VRAM을 드라이버에 반납해 다음 스텝에 다시 할당합니다.
- 특정 벤더 할당자를 직접 호출하면 텐서 코드가 단일 GPU SDK에 묶입니다.

@col good SynOP `CachingAllocator` + `PooledBuffer`
- 모든 요청을 `bytes.max(256).next_power_of_two()`로 올리고 `align.max(256)`을 보장합니다.
- 해제된 블록을 O(1) 해시 맵 pop으로 재사용하고 `Relaxed` 원자 카운터로 히트·미스를 집계합니다.
- `MAX_CACHED_PER_BUCKET = 256`으로 상한을 두고 `empty_cache()`로 필요 시 VRAM을 반납합니다.
- `DeviceBuffer` 트레이트를 통해 모든 `Arc<dyn HardwareDevice>`에서 동일하게 동작합니다.
:::

---

## 3. 수명 주기: 히트, 미스, 제로카피 뷰, 재활용

`DenseTensor::allocate`가 `bytes`를 요청하면 `CachingAllocator`는 버킷 크기를 계산하고 블록을 꺼낼 때만 `free_buckets` 락을 잡습니다. 버킷이 비어 있으면 `device.allocate(bucket, eff_align, AllocHint::device_local())`를 한 번 호출합니다.

`PooledBuffer`는 `byte_len()`, `as_host_slice()`, `as_host_slice_mut()`를 통해 호출자에게 `logical_len`만 노출합니다. 내부 `bucket_len`은 그대로 유지되어 `recycle()` 시 정확한 크기 클래스로 반납됩니다.

```mermaid
sequenceDiagram
    autonumber
    participant Op as 커널 / 레이어 연산
    participant Tensor as DenseTensor
    participant Alloc as CachingAllocator
    participant Pool as free_buckets[bucket]
    participant Dev as HardwareDevice

    Op->>Tensor: DenseTensor::allocate(ctx, dims, dtype)
    Tensor->>Alloc: allocate(byte_len, 256)
    Alloc->>Pool: pop(bytes.max(256).next_power_of_two())
    alt 캐시 미스 (워밍업)
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else 캐시 히트 (정상 상태)
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: Arc&lt;PooledBuffer&gt; 공유 새 DenseTensor (할당 0회)
    Note over Op,Pool: 마지막 Arc&lt;PooledBuffer&gt; 드롭 시:
    Op->>Alloc: PooledBuffer::drop() -&gt; recycle(bucket_len, buf)
    Alloc->>Pool: len &lt; 256이면 push(buf) (초과 시 드라이버 반납)
```

---

## 4. 스트라이드, 제로카피 뷰, 메모리 레이아웃

텐서의 논리 형상과 물리 버퍼는 서로 분리되어 있습니다. `DenseTensor`는 참조 카운트 기반 `storage: Arc<PooledBuffer>` 옆에 `meta: TensorMetaSpec`과 고정 길이 `strides: [i64; 8]` 배열을 저장합니다.

`reshape(&self, new_dims)`는 원소 수가 `self.numel`과 같은지 검증한 뒤 새 연속 스트라이드를 계산합니다. 이어서 `Arc::clone(&self.storage)`와 `quant_scales` 핸들을 공유한 새 `DenseTensor`를 반환해 디바이스 할당과 바이트 복사를 0회로 줄입니다.

:::steps
#### 1. 차원 및 바이트 크기 검증
`TensorShapeSpec::from_concrete(dims)`가 잘못된 형상을 거부하고, 체크드 곱셈이 `numel`과 `byte_len` 오버플로를 차단합니다.

#### 2. 2의 거듭제곱 버킷과 유효 정렬 계산
`CachingAllocator::bucket_size`는 모든 요청을 최소 `256`바이트 이상으로 두고 `next_power_of_two()`로 올리며 `eff_align = align.max(256)`을 적용합니다.

#### 3. 제로카피 뷰와 복제에서 스토리지 공유
`DenseTensor::clone()`과 `DenseTensor::reshape()` 모두 디바이스 메모리를 복제하지 않고 `Arc<PooledBuffer>` 참조 카운트만 증가시킵니다.

#### 4. RAII와 스텝 래치로 결정론적 회수
마지막 뷰가 드롭되면 실행을 멈추지 않고 블록을 자동 재활용합니다. 별도로 `DeviceNumericStatus`는 `NaN`/`+Inf`/`-Inf`를 4바이트 `AtomicU32` 래치에 기록하고 스텝 경계에서 `check_and_clear`로 한 번만 검사합니다.
:::

---

## 5. 핵심 상수 및 타입 레퍼런스

:::details `CachingAllocator`, `PooledBuffer`, `ComputeContext`, `DenseTensor` 매트릭스
| 심볼 | 위치 | 핵심 규칙 / 필드 |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | 모든 풀링 할당의 최소 크기 클래스(`256`바이트). |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | 2의 거듭제곱 버킷당 보관하는 유휴 버퍼 상한(`256`개). |
| `CachingAllocator::empty_cache()` | `allocator.rs` | `free_buckets`를 비우고 `cached_bytes`를 `0`으로 초기화해 드라이버에 메모리를 반납합니다. |
| `PooledBuffer` | `allocator.rs` | `DeviceBuffer` 구현체; `logical_len`을 노출하고 `Drop` 시 `bucket_len` 기준으로 재활용합니다. |
| `ComputeContext::init_services` | `tensor.rs` | 핫 패스 벤더/OOT 서비스를 무잠금 조회하는 불변 `TypeId` 키 `HashMap`. |
| `ComputeContext::kernel_cache` | `tensor.rs` | NVRTC·HIPRTC·MSL·SPIR-V용 `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>`. |
| `DeviceNumericStatus` | `tensor.rs` | 4바이트 `AtomicU32` 래치: 비트 31 `NaN`, 비트 30 `+Inf`, 비트 29 `-Inf`, 비트 0..28 `op_tag`. |
| `DenseTensor::reshape()` | `tensor.rs` | `numel == self.numel`을 검증하고 `Arc<PooledBuffer>`를 공유하는 제로카피 뷰. |
| `DenseTensor::quant_scales` | `tensor.rs` | 블록 양자화 포맷의 분리 스케일을 담는 선택적 `Option<Arc<PooledBuffer>>`. |
:::
