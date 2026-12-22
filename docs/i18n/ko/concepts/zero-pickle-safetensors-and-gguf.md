# 제로 피클 체크포인트: Safetensors v1 및 GGUF v3

:::tldr
- **해결하는 문제** | PyTorch의 `.pt`/`.bin` 체크포인트는 내부에 파이썬 `pickle` 가상 머신 바이트코드를 담고 있어, 모델 가중치를 불러오는 것만으로 임의 코드 실행(RCE) 보안 취약점이 발생합니다. 또한 수십 GB 가중치를 힙 메모리에 통째로 복사하면 로딩 시간과 RAM 사용량이 폭발합니다.
- **통합 설계** | `synop-io`는 외부 의존성과 스크립트 인터프리터를 전혀 쓰지 않고 순수 Rust로 **Safetensors v1**과 **GGUF v3** 파서·라이터를 구현합니다. 읽기 전용 POSIX `mmap`(`PROT_READ | MAP_PRIVATE`)으로 매핑한 뒤 헤더 경계·정렬·오프셋을 엄격히 검증합니다.
- **런타임·언어 지원** | 실행 가능한 역직렬화 옵코드 0개, 제로카피 `&[u8]` 슬라이스 노출(`GgufFile::tensor_bytes`), 포맷 검증 계층과 런타임 수치 안전(`DeviceNumericStatus`)의 분리, **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23** 6개 개발용 언어 동등 지원.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **`pickle` 역직렬화 공격 (Arbitrary Code Execution)**: 파이썬 `pickle`은 단순한 데이터 포맷이 아니라 스택 기반 가상 머신입니다. `torch.load()`가 신뢰할 수 없는 `.pt`/`.bin` 파일을 읽으면 가중치가 모델에 올라가기 전에 `REDUCE`, `GLOBAL` 같은 명령이 실행되어 셸 명령 호출 등 임의 코드를 실행할 수 있습니다.
- **메모리 매핑 (`mmap`)**: 디스크 파일을 힙 메모리에 `read()`로 통째로 복사하는 대신, OS 가상 메모리 주소 공간에 연결해 필요한 페이지만 온디맨드로 읽어 오는 기법입니다. `PROT_READ | MAP_PRIVATE` 플래그로 열면 파일 원본과 프로세스 간 의도치 않은 수정을 막고 OS 페이지 캐시를 그대로 공유할 수 있습니다.
- **제로카피 슬라이스 (`&[u8]`)**: 매핑된 파일 영역의 오프셋·길이만 검사해 바이트 뷰를 반환하는 방식입니다. 수 GB 가중치를 로드할 때 불필요한 임시 버퍼 복사를 없애 로딩 지연을 최소화합니다.
- **메모리 정렬 (`Alignment`, 예: 32바이트)**: SIMD(`AVX2`/`NEON`)나 GPU DMA가 효율적으로 읽을 수 있도록 텐서 데이터의 시작 오프셋을 일정 바이트 배수(GGUF 기본 `32`바이트)에 맞추는 규칙입니다.
- **양자화 슈퍼블록 (Super-block)**: GGUF의 `Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS` 포맷처럼 `256`개 원소를 한 묶음으로 스케일·영점과 함께 압축 저장하는 고정 크기 바이너리 레이아웃입니다.

---

## 2. 발생하는 문제와 SynOP의 해결 방향

모델 가중치 로더가 실무에서 실패하는 지점은 크게 3가지입니다.

1. **커뮤니티 체크포인트의 보안 위험**: Hugging Face 등에서 내려받은 `.pt`/`.bin` 파일에는 악성 `pickle` 페이로드가 숨겨질 수 있습니다. `weights_only=True` 같은 우회 옵션은 구버전이나 커스텀 클래스에서 깨지기 쉽습니다.
2. **악의적·손상된 바이너리 헤더에 의한 메모리 오염**: 잘린 파일, `u64` 길이 오버플로, 역전된 오프셋(`start > end`), 잘못된 UTF-8 문자열, `dtype` 바이트 배수에 맞지 않는 슬라이스(예: 5바이트짜리 `F32`)는 파서 크래시나 잘못된 비트 해석을 일으킵니다.
3. **로딩 단계와 수치 검증 단계의 혼선**: 파서가 임의로 `NaN`/`Inf`를 `0`으로 덮어써 버리면 원본 모델의 이상이나 양자화 손상을 숨겨 디버깅이 불가능해집니다.

SynOP은 이를 `synop-io`의 선언적 파싱 계층으로 해결합니다.
- **코드 실행 경로 원천 배제**: 헤더(이름·형상·dtype·오프셋)와 원시 수치 바이트만 담은 Safetensors v1과 GGUF v3만 네이티브로 파싱합니다.
- **제로-의존성 엄격 경계 검증**: 외부 JSON 크레이트 없이 자체 재귀 하강 `JsonCursor`(`safetensors.rs`)와 바이너리 리더(`gguf.rs`)로 모든 길이·오프셋·정렬·태그를 검증하고 위반 시 즉시 `IoError::InvalidFormat`을 반환합니다.
- **책임 계층 분리**: `synop-io`는 원시 비트를 보존한 채 포맷 무결성만 책임지고, 명시적 `is_finite()` 검사는 `synop-translate` 변환 파이프라인이, 실행 중 `NaN`/`Inf` 감시는 `synop-compute`의 4바이트 `DeviceNumericStatus` 래치가 담당합니다.

---

## 3. 핵심 구조

:::cards
- **`MmapFile` (`synop-io/src/mmap.rs`)** | 외부 크레이트 없는 POSIX `mmap(PROT_READ, MAP_PRIVATE)` 읽기 전용 매핑(비-Unix 환경에서는 파일 읽기 폴백). 수 GB 체크포인트를 힙 복사 없이 노출
- **Safetensors v1 (`safetensors.rs`)** | 8B LE `header_len` + UTF-8 JSON(`JsonCursor`) + 원시 페이로드 파싱 및 저장(`serialize_safetensors_with_metadata`, `load_safetensors`). `F32` `% 4`, `BF16`/`F16` `% 2` 바이트 배수 검증
- **GGUF v3 (`gguf.rs`)** | `b"GGUF"` 매직, 버전 `2`/`3`, KV 메타데이터 태그(`0`~`12`), `general.alignment`(기본 `32B`), 양자화 텐서(`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`) 파싱(`GgufFile`) 및 생성(`GgufWriter`)
- **수치 안전 경계 연동** | `synop-io`가 원시 비트를 그대로 보존 → `synop-translate`가 변환 시 `is_finite()` 검증 → `DeviceNumericStatus`(4B `AtomicU32`)가 런타임 `NaN`/`Inf`를 래치
:::

```mermaid
flowchart TD
    ST["Safetensors v1 (.safetensors): 8B 길이 + JSON + 페이로드"]:::copper
    GG["GGUF v3 (.gguf): GGUF 매직 + KV + 텐서 테이블 + 32B 정렬"]:::copper
    MM["MmapFile::open() (PROT_READ | MAP_PRIVATE)"]:::teal
    SC["deserialize_safetensors(): JsonCursor + 경계 및 정렬 검사"]:::teal
    GC["GgufFile::parse(): 매직/버전 + general.alignment(32B)"]:::teal
    DT["DenseTensor 업로드 (제로카피 슬라이스 뷰)"]:::copper
    TR["synop-translate: 설정·가중치 is_finite() 검사"]:::slate
    LAT["DeviceNumericStatus (4B): 런타임 NaN/Inf 래치"]:::slate

    ST --> MM
    GG --> MM
    MM --> SC
    MM --> GC
    SC --> DT
    GC --> DT
    DT --> TR
    DT --> LAT
```

---

## 4. 기존 방식과 차이

:::compare
- **파이썬 `pickle` / `torch.load`** | 로드 시 임의 코드를 실행할 수 있는 바이트코드 VM(`REDUCE`, `GLOBAL`)을 내장합니다. 파이썬 런타임과 불투명한 객체 재구성이 필요하고, 커뮤니티 체크포인트 로딩 시 보안 사고 위험이 큽니다.
- **순수 Rust `synop-io` (Safetensors v1 · GGUF v3)** | 실행 가능한 옵코드가 0개이며 외부 크레이트 의존성도 없습니다. `MmapFile` 읽기 전용 매핑 위에서 잘린 파일, UTF-8 오류, 오버플로, 역전 오프셋, 미정렬 슬라이스를 즉시 `IoError::InvalidFormat`으로 거부합니다.
:::

---

## 5. 실행 흐름과 6개 개발용 언어 매핑

:::steps
1. **읽기 전용 매핑**: `load_safetensors()` 또는 `MmapFile::open()`으로 파일을 열고 `PROT_READ | MAP_PRIVATE`로 OS 페이지 캐시에 연결합니다.
2. **Safetensors v1 헤더 검증**: 파일이 `8`바이트 이상인지, `8 + header_len <= bytes.len()`인지, 헤더가 유효한 UTF-8 JSON인지 확인한 뒤 각 텐서의 `dtype`·`shape`·`data_offsets`(`off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()`)와 바이트 배수를 검사합니다.
3. **GGUF v3 헤더 및 정렬 검증**: `b"GGUF"` 매직과 버전(`2` 또는 `3`), 메타데이터 태그(`0`~`12`), `saturating_mul` 기반 `numel`, `general.alignment`(기본 `32B`) 올림 오프셋(`data_section_offset <= raw.len()`)을 확인하고 `tensor_bytes()`로 제로카피 슬라이스를 반환합니다.
4. **양자화/정밀도 매핑 및 실행 계층 전달**: `ggml_type_to_storage_format()`으로 `Dense`(`F32`/`F16`/`BF16`) 또는 양자화 블록(`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`)을 판별해 디바이스에 올리고, 변환·런타임 단계에서 유한성 검사를 이어 갑니다.
5. **6개 개발용 언어 동등 호출**: 체크포인트 파싱·직렬화·데이터로더(`ParallelDataLoader`)는 C99 ABI(`synop_c_io.h`)를 통해 **Rust · Python(`synop.io`) · TypeScript(`synop-node`) · C99/C++20(`synop/io.hpp`) · C#/Unity(`SynOP.Io`) · Java 23(`rs.synop.io`)** 6개 언어에서 동일하게 호출할 수 있습니다.
:::

---

## 6. 현재 제약과 주의점

- **지원 포맷 범위**: `synop-io`의 제로-피클 파서는 공식 Safetensors v1과 GGUF v2/v3에 집중되어 있습니다. 레거시 PyTorch `.pt`/`.bin`(pickle) 파일은 직접 읽지 않으며, `synop-translate` 파이프라인에서 안전한 Safetensors로 변환한 뒤 로드하는 것을 기본 원칙으로 합니다.
- **비-Unix `mmap` 폴백**: Unix 계열에서는 `PROT_READ | MAP_PRIVATE` 네이티브 `mmap`을 사용하지만, 비-Unix 타깃에서는 표준 파일 읽기 버퍼로 폴백하므로 대용량 체크포인트 로딩 시 힙 메모리를 사용합니다.
- **원시 `F16` 처리**: Safetensors v1의 `F32`와 `BF16`은 네이티브 업로드 경로를 타며, `F16`은 플랫폼에 따라 `F16::from_bits().to_f32()` 디코드 경로를 거칠 수 있습니다.

---

:::details 구현 명세 (Safetensors v1 및 GGUF v3 바이너리 사양)

| 포맷 | 필드 / 타입 | 상수 / 검증 규칙 | SynOP 처리 |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | 헤더 접두부 | `8B` LE `u64` | `< 8B` 또는 `8 + header_len > bytes.len()` 시 즉시 거부 |
| Safetensors v1 | 헤더 본문 | UTF-8 JSON 객체 | 제로 의존성 `JsonCursor` 파싱 (`"__metadata__"` 생략) |
| Safetensors v1 | 텐서 엔트리 | `dtype`, `shape`, `data_offsets` | `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()` |
| Safetensors v1 | `F32` / `BF16` / `F16` | 길이 `% 4 == 0` / `% 2 == 0` | 바이트 배수 불일치 시 `IoError::InvalidFormat` |
| GGUF v3 | 매직 / 버전 | `b"GGUF"`, 버전 `2` 또는 `3` | 불일치 시 `IoError::InvalidFormat` |
| GGUF v3 | 정렬 | `general.alignment` (기본 `32B`) | `data_section_offset = r.pos.div_ceil(alignment) * alignment` |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | 태그 `0`, `1`, `30` | `StorageFormat::Dense` 매핑 |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | 태그 `2`, `8` (`32` 원소/블록) | 블록당 `18B` (`Q4_0`), `34B` (`Q8_0`) |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | 태그 `12`, `13`, `14` (`256` 원소/블록) | 슈퍼블록당 `144B` / `176B` / `210B` |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | 태그 `16` (`256` 원소/블록) | 슈퍼블록당 `66B`, `QuantScheme::GgufIq2Xxs` |
:::
