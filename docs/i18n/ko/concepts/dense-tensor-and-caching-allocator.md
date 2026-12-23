# `DenseTensor`와 캐싱 할당자(`CachingAllocator`)

:::tldr
- **해결하는 문제** | 스텝마다 반복되는 `malloc`/`cuMemAlloc` 호출의 드라이버 동기화·페이지 폴트 오버헤드와, 텐서 모양 변경 시 불필요한 메모리 복사 비용.
- **동작 경로** | `DenseTensor::allocate` -> `2`의 거듭제곱 버킷 조회 -> `PooledBuffer` (`RAII` 자동 반납) -> `reshape` 시 `Arc` 기반 제로카피 뷰
- **런타임 비용** | 버킷 최소 크기·정렬 `256 B`, 버킷당 보관 상한 `256`개; `reshape`/`clone`은 메모리 할당과 바이트 복사 `0`회.
:::

---

## 1. 먼저 알아둘 핵심 용어

이 문서에서 다루는 메모리·텐서 관련 용어의 정확한 뜻을 먼저 정리합니다.

- **메모리 할당자 (Allocator)**: 프로그램이 필요할 때 운영체제(`malloc`/`mmap`)나 GPU 드라이버(`cuMemAlloc`)에서 메모리를 빌려 오고, 사용이 끝나면 반납하는 계층입니다. GPU에서 직접 할당·해제를 반복하면 명령 스트림이 직렬화되어 처리량이 급감합니다.
- **버킷 풀링 (Bucket Pooling)**: 요청 크기를 그대로 빌리지 않고 정해진 크기 클래스(SynOP에서는 최소 `256 B` 이상의 `2`의 거듭제곱: `256`, `512`, `1024`, ...)로 올림해 크기별 목록에 보관·재사용하는 기법입니다.
- **메모리 단편화 (Fragmentation)**: 빈 메모리의 전체 합은 충분한데 크기가 들쭉날쭉하게 쪼개져 있어, 정작 큰 텐서가 들어갈 연속 공간을 찾지 못하는 현상입니다.
- **페이지 폴트 (Page Fault)와 `TLB`**: **페이지 폴트**는 새로 할당받은 가상 메모리 주소에 처음 쓸 때 운영체제가 실제 물리 메모리를 연결하느라 멈추는 비용입니다. **`TLB` (Translation Lookaside Buffer)**는 가상 주소 -> 물리 주소 변환을 캐싱하는 CPU 하드웨어이며, 매번 새 버퍼를 할당·해제하면 `TLB` 적중률이 떨어집니다.
- **메모리 정렬 (Alignment)**: 버퍼의 시작 주소를 `256`바이트 같은 배수에 맞추는 규칙입니다. GPU DMA와 SIMD/TensorCore 커널은 정렬이 맞을 때 최대 대역폭으로 동작합니다.
- **스트라이드 (Stride)와 제로카피 뷰 (Zero-Copy View)**: **스트라이드**는 텐서의 각 차원에서 다음 원소로 넘어갈 때 메모리를 몇 칸 건너뛰어야 하는지 나타내는 배열입니다. **제로카피 뷰**는 실제 데이터를 복사하지 않고 모양(`shape`)과 스트라이드만 새로 계산해 같은 물리 버퍼를 가리키는 텐서입니다.
- **`RAII`와 참조 카운트 (`Arc`)**: **`RAII`**는 객체가 수명을 다할 때(`Drop`) 자원을 자동으로 회수하는 패턴입니다. **`Arc` (Atomic Reference Counted)**는 여러 텐서가 같은 물리 버퍼를 공유하며 사용자 수를 스레드 안전하게 세고, 마지막 사용자가 해제될 때만 버퍼를 반납하도록 합니다.

---

## 2. 발생하는 문제와 SynOP의 해결 방향

> **텐서 체계와 확장 SPI**: 공개 체계는 **`Tensor`**(연산 충돌을 중재하는 최상위 추상화)와 **`TensorType`**(`Dense`, `Sparse(CSR/COO/CSC/BSR)`, 확장용 `Custom`) 두 가지로 단순화됩니다. 새 텐서 타입을 추가할 때는 128B 고정 ABI 구조체 **`TensorMeta`** 와 `TensorDescriptor`를 구현해 코어 수정 없이 확장합니다. 연산 계층은 `compute`(원자적 텐서 연산) → `nn.functional`(`compute` 승계) → `nn.Module`(`AnalysisEngine` 통제)을 따릅니다.

학습·추론의 한 스텝마다 수십 개의 임시 활성화 텐서가 만들어졌다가 사라집니다. 텐서마다 직접 운영체제나 GPU 드라이버에 할당·해제를 요청하면, 커널 실행 시간보다 메모리 관리 비용(페이지 폴트, `TLB` 교체, 드라이버 동기화, 단편화)이 더 커질 수 있습니다.

SynOP은 `synop-compute`에서 장치 소유권(`ComputeContext`), 메모리 풀링(`CachingAllocator`), 자동 재활용 래퍼(`PooledBuffer`), 텐서 메타데이터(`DenseTensor`) 네 계층을 분리합니다.

1. **워밍업 이후 드라이버 호출 제거**: `2`의 거듭제곱 버킷 자유 리스트에서 해제된 버퍼를 즉시 꺼내 재사용합니다.
2. **메모리 상한과 명시적 회수**: 버킷당 유휴 버퍼 수를 `256`개로 제한하고, 필요할 때 `empty_cache()`로 드라이버에 반납할 수 있습니다.
3. **모양 변경 시 복사 제거**: `DenseTensor`의 물리 버퍼(`Arc<PooledBuffer>`)와 논리 메타데이터(`shape`, `strides`)를 분리해 `reshape()`와 `clone()`에서 바이트 복사를 없앱니다.

---

## 3. 핵심 구조

:::cards
@card [컨텍스트] `ComputeContext`
디바이스 핸들, 전용 실행 스트림(`ExecutionStream`), `CachingAllocator`, 컴파일된 커널 캐시, `4 B` 결함 플래그(`DeviceNumericStatus`)를 소유합니다. 벤더별 서비스는 `TypeId` 키 맵에 분리해 텐서 코어가 특정 SDK에 종속되지 않게 합니다.

@card [메모리 풀] `CachingAllocator`
모든 `Arc<dyn HardwareDevice>` 위에서 `2`의 거듭제곱 크기별 자유 리스트를 관리합니다. `cache_hits`, `cache_misses`, `live_bytes`, `cached_bytes`를 원자 카운터로 집계합니다.

@card [자동 반납 래퍼] `PooledBuffer`
실제 `DeviceBuffer`와 호출자가 요청한 `logical_len`, 올림된 `bucket_len`을 함께 보관합니다. `Drop` 시 드라이버 해제 API를 부르는 대신 `bucket_len` 버킷으로 버퍼를 되돌립니다.

@card [텐서] `DenseTensor`
모양 정보, 고정 `8`차원 `strides: [i64; 8]`, 자료형(`ScalarDType`), 저장 포맷(`StorageFormat`)을 `storage: Arc<PooledBuffer>`와 짝짓습니다. `NVFP4`, `MXFP4`, `NF4`, `AWQ` 같은 양자화 포맷을 위한 선택적 `quant_scales` 버퍼도 보관합니다.
:::

```mermaid
flowchart TD
    subgraph API["텐서 및 연산 계층 (synop-compute)"]
        CTX["ComputeContext<br/>스트림 · 커널 캐시 · 서비스 맵"]:::copper
        TENS["DenseTensor<br/>shape · strides[8] · Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>제로카피 뷰 (버퍼 공유)"]:::copper
    end

    subgraph POOL["캐싱 블록 할당자 (allocator.rs)"]
        BUCKET["버킷 크기 계산<br/>max(bytes, 256)의 다음 2의 거듭제곱"]:::teal
        FREELIST["free_buckets 자유 리스트<br/>버킷당 상한 256개"]:::teal
        PB["PooledBuffer (RAII)<br/>logical_len / bucket_len · Drop 시 반납"]:::teal
    end

    subgraph HAL["synop-hal 디바이스 경계"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU · CUDA · ROCm · Metal · Vulkan · TPU"]
        STAT["DeviceNumericStatus<br/>4 B NaN / +Inf / -Inf 결함 플래그"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"히트 (재사용)"| PB
    FREELIST -->|"미스 (신규 할당)"| DEV --> PB
    PB -->|"Drop 시 자동 재활용"| FREELIST
    CTX --> STAT
```

---

## 4. 기존 방식과 차이

:::compare
@col bad 스텝별 직접 `malloc` / `cuMemAlloc`
- 임시 활성화 텐서마다 페이지 폴트나 GPU 드라이버 동기화가 반복됩니다.
- 들쭉날쭉한 요청 크기가 장시간 실행 시 메모리 단편화를 일으킵니다.
- 텐서를 해제하자마자 드라이버에 반납했다가 다음 스텝에 같은 크기를 다시 요청합니다.
- 특정 벤더 메모리 API에 직접 의존하면 다른 하드웨어 백엔드로 옮기기 어렵습니다.

@col good SynOP `CachingAllocator` + `PooledBuffer`
- 요청을 `bytes.max(256).next_power_of_two()`로 올리고 `align.max(256)` 정렬을 보장합니다.
- 해제된 블록을 해시 맵에서 O(1)로 꺼내 재사용하고 히트·미스를 원자 카운터로 추적합니다.
- 버킷당 `256`개 상한을 두고 필요할 때 `empty_cache()`로 유휴 메모리를 드라이버에 반납합니다.
- `DeviceBuffer` 공통 인터페이스 위에서 CPU·CUDA·ROCm·Metal·Vulkan·TPU가 동일하게 동작합니다.
:::

---

## 5. 버퍼 수명 주기와 제로카피 뷰 흐름

`DenseTensor::allocate`가 바이트 크기를 요청하면, `CachingAllocator`는 `bucket_size`를 계산하고 해당 버킷에서 꺼낼 때만 락을 잡습니다. 버킷이 비어 있으면 디바이스에 한 번 할당을 요청하고, 호출자에게는 실제 요청 길이(`logical_len`)만 노출하는 `PooledBuffer`를 반환합니다.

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
    Alloc->>Pool: pop(bucket_size)
    alt 캐시 미스 (초기 워밍업)
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else 캐시 히트 (정상 상태)
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: Arc 공유 새 DenseTensor (할당 · 복사 0회)
    Note over Op,Pool: 마지막 Arc&lt;PooledBuffer&gt; 드롭 시:
    Op->>Alloc: PooledBuffer::drop() -> recycle(bucket_len, buf)
    Alloc->>Pool: 보관 수 < 256이면 push (초과 시 드라이버 반납)
```

:::steps
#### 1. 차원과 바이트 크기 오버플로 검사
`TensorShapeSpec::from_concrete(dims)`로 유효하지 않은 형상을 거부하고, 체크드 곱셈으로 원소 수(`numel`)와 바이트 크기 계산 중 오버플로를 차단합니다.

#### 2. `2`의 거듭제곱 버킷과 `256 B` 정렬 계산
모든 요청을 최소 `256 B` 이상의 `2`의 거듭제곱으로 올림하고, 시작 주소 정렬도 `align.max(256)`으로 맞춥니다.

#### 3. 제로카피 뷰·복제에서 스토리지 공유
`reshape()`는 `numel`이 동일한지 검증한 뒤 새 연속 스트라이드만 계산하고, `Arc::clone(&self.storage)`와 `quant_scales`를 공유해 할당·복사를 `0`회로 유지합니다.

#### 4. 마지막 참조 해제 시 자동 재활용
`Arc` 참조 카운트가 `0`이 되면 `PooledBuffer::drop()`이 `bucket_len` 버킷으로 블록을 반납합니다.
:::

---

## 6. 현재 제약과 주의점

- **내부 단편화(Internal Fragmentation)**: 요청 크기를 `2`의 거듭제곱으로 올림하므로, 예를 들어 `1.1 MB`를 요청하면 `2 MB` 버킷을 차지합니다(최대 2배 미만 오버헤드).
- **유휴 메모리 반환 시점**: 해제된 버퍼는 버킷당 `256`개까지 풀에 남습니다. 다른 프로세스에 GPU 메모리를 즉시 양보해야 할 때는 `empty_cache()`를 명시적으로 호출해야 합니다.
- **최대 차원 수**: `DenseTensor`의 고정 길이 `strides` 배열은 `[i64; 8]`이므로 최대 `8`차원 텐서를 표현합니다.

---

:::details 구현 명세 (`CachingAllocator` · `PooledBuffer` · `ComputeContext` · `DenseTensor`)
| 심볼 | 위치 | 핵심 규칙 / 필드 |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | 최소 버킷 크기 클래스 및 정렬 기준(`256`바이트). |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | 크기 클래스당 유휴 버퍼 보관 상한(`256`개). |
| `CachingAllocator::empty_cache()` | `allocator.rs` | `free_buckets`를 비우고 `cached_bytes`를 `0`으로 초기화해 드라이버에 반납. |
| `PooledBuffer` | `allocator.rs` | `logical_len`을 외부에 노출하고 `Drop` 시 `bucket_len` 기준으로 재활용. |
| `ComputeContext::init_services` | `tensor.rs` | `TypeId` 키 기반 불변 `HashMap`으로 벤더/OOT 서비스를 무잠금 조회. |
| `ComputeContext::kernel_cache` | `tensor.rs` | NVRTC·HIPRTC·MSL·SPIR-V용 `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>`. |
| `DeviceNumericStatus` | `tensor.rs` | `4 B` `AtomicU32` 결함 플래그(비트 31 `NaN`, 비트 30 `+Inf`, 비트 29 `-Inf`, 비트 0..28 `op_tag`). |
| `DenseTensor::reshape()` | `tensor.rs` | `numel == self.numel` 검증 후 `Arc<PooledBuffer>`를 공유하는 제로카피 뷰 반환. |
| `DenseTensor::quant_scales` | `tensor.rs` | 블록 양자화 포맷의 분리 스케일 버퍼(`Option<Arc<PooledBuffer>>`). |
:::
