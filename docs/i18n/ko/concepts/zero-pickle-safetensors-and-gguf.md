# 제로 피클 체크포인트: Safetensors v1 및 GGUF v3

:::tldr
- **목표** | 파이썬 `pickle`/`torch.load`가 로드 시 임의 코드를 실행할 수 있는 이유와 `synop-io`가 순수 Rust로 Safetensors v1 및 GGUF v3 헤더의 경계·정렬을 엄격히 검증하는 원리를 이해합니다.
- **파이프라인** | `MmapFile::open` (`MAP_PRIVATE | PROT_READ`) -> 헤더 길이 / 매직 / 버전 검사 -> 경계 및 정렬 검증 -> 제로카피 슬라이스 또는 `DenseTensor` 업로드
- **보장** | `synop-io` 외부 의존성 0개, 실행 가능한 역직렬화 옵코드 0개, 읽기 전용 `mmap` 파싱, 포맷 경계 검사와 수치 유한성 검사의 명확한 계층 분리.
:::

---

## 1. 왜 `pickle`과 `torch.load`는 보안 취약점이 되는가?

표준 PyTorch `.pt`/`.bin` 체크포인트는 `pickle` 가상 머신으로 파이썬 객체를 직렬화합니다. 신뢰할 수 없는 파일을 로드하면 가중치 텐서가 모델에 닿기 전에 `REDUCE`, `GLOBAL` 같은 옵코드가 임의 파이썬 바이트코드를 실행합니다.

안전한 포맷은 정적 메타데이터와 원시 수치 바이트를 분리합니다. `synop-io`는 외부 크레이트와 스크립트 인터프리터 없이 순수 Rust로 공식 **Safetensors v1**과 **GGUF v3**를 모두 구현합니다.

:::cards
@card [MMAP] `MmapFile` (`synop-io/src/mmap.rs`)
외부 크레이트 없이 POSIX `mmap(PROT_READ, MAP_PRIVATE)`로 체크포인트 파일을 읽기 전용 매핑합니다. 수 GB 가중치를 힙에 복제하지 않고 OS 페이지 캐시의 불변 `&[u8]` 슬라이스를 직접 노출합니다.

@card [SAFETENSORS] `safetensors.rs` (v1)
8바이트 리틀엔디언 `header_len`을 읽고 UTF-8과 경계를 검증한 뒤 최소 재귀 하강 `JsonCursor`로 JSON 헤더를 파싱합니다. 오프셋 순서와 dtype 바이트 배수(`F32`는 `% 4`, `BF16`/`F16`은 `% 2`)를 확인합니다.

@card [GGUF] `gguf.rs` (v3)
`llama.cpp` GGUF 매직(`b"GGUF"`), 버전 `2`~`3`, 타입 지정 KV 메타데이터, 텐서 기술자, `general.alignment`(기본 `GGUF_DEFAULT_ALIGNMENT = 32`)를 파싱합니다. `GgufFile::tensor_bytes()`로 제로카피 `&[u8]` 뷰를 반환합니다.

@card [수치 안전] 유한성 검증 경계
`synop-io`는 원시 텐서 비트를 보존하면서 바이너리 포맷 경계·UTF-8·정렬을 엄격히 검증합니다. 명시적 `is_finite()` 검사는 `synop-translate` 설정·가중치 검증에서 수행하고, 런타임 `NaN`/`Inf`는 `DeviceNumericStatus`(`synop-compute`)에 래치됩니다.
:::

```mermaid
flowchart TD
    subgraph FILE["디스크의 체크포인트 파일"]
        ST["Safetensors v1 (.safetensors)<br/>8B u64 LE 길이 + UTF-8 JSON + 원시 페이로드"]:::copper
        GG["GGUF v3 (.gguf)<br/>'GGUF' + 버전 + KV + 텐서 테이블 + 정렬 블롭"]:::copper
    end

    subgraph IO["synop-io 순수 Rust 파서 (외부 의존성 0개)"]
        MM["MmapFile::open()<br/>PROT_READ | MAP_PRIVATE"]:::teal
        SC["deserialize_safetensors()<br/>JsonCursor + 경계 + % 4 / % 2 검사"]:::teal
        GC["GgufFile::parse()<br/>매직/버전 + general.alignment (32B) + 경계"]:::teal
    end

    subgraph VER["후속 실행 및 수치 안전"]
        DT["DenseTensor 업로드<br/>(F32 / BF16 / F16 -&gt; F32)"]
        TR["synop-translate 검증<br/>설정·가중치 is_finite() 검사"]
        LAT["DeviceNumericStatus (4B AtomicU32)<br/>런타임 NaN / +Inf / -Inf 래치"]
    end

    ST --> MM
    GG --> MM
    MM --> SC --> DT
    MM --> GC -->|"tensor_bytes() 제로카피 슬라이스"| DT
    DT --> TR
    DT --> LAT
```

---

## 2. 포맷 안전성 비교

체크포인트 로더는 디스크의 모든 바이트를 신뢰할 수 없는 입력으로 취급해야 합니다. 숨겨진 생성자 함수를 실행하는 대신 잘못된 오프셋이나 미지 태그를 즉시 거부하는 편이 항상 안전합니다.

:::compare
@col bad 파이썬 `pickle` / `torch.load`
- 로드 시 임의 코드를 실행하는 스택 기반 바이트코드 VM(`REDUCE`, `GLOBAL`)을 내장합니다.
- 텐서 바이트를 확인하기 전에 파이썬 런타임과 객체 재구성이 필요합니다.
- 전체 파일 힙 복사와 불투명한 중첩 객체 그래프를 유발합니다.
- 외부 샌드박스 없이는 커뮤니티 체크포인트를 안전하게 로드하기 어렵습니다.

@col good 순수 Rust Safetensors v1 및 GGUF v3 (`synop-io`)
- 선언적 바이너리 헤더에 이름·형상·dtype·바이트 오프셋만 담아 코드 실행이 없습니다.
- 잘린 파일, 잘못된 UTF-8, `u64` 파싱 오버플로, 역전·범위 초과 오프셋, 미정렬 dtype 슬라이스를 거부합니다.
- 외부 크레이트 없이 `MmapFile`(`MAP_PRIVATE | PROT_READ`)로 읽기 전용 매핑합니다.
- `GgufFile`에서 `general.alignment`(기본 `32`바이트)와 경계 검사된 `raw.get(start..end)` 읽기를 강제합니다.
:::

---

## 3. `synop-io`의 정확한 검증 규칙

두 파서 모두 텐서 핸들을 반환하기 전에 `IoError::InvalidFormat`으로 즉시 실패합니다.

:::steps
#### 1. 힙 복제 없는 읽기 전용 파일 매핑
`load_safetensors()`는 `MmapFile::open()`으로 체크포인트를 열어 Unix에서 `PROT_READ | MAP_PRIVATE`로 페이지를 매핑합니다(비-Unix 환경에서는 파일 읽기 폴백을 사용합니다).

#### 2. Safetensors v1 헤더, JSON 스키마, 바이트 배수 검증
`deserialize_safetensors()`는 `8`바이트 미만 파일을 거부하고 `8 + header_len <= bytes.len()` 및 UTF-8 유효성을 확인한 뒤 `JsonCursor`로 엔트리를 파싱합니다(`"__metadata__"`는 건너뜁니다). 각 텐서는 `dtype`, `shape`, `data_offsets`를 반드시 포함해야 하며 `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()`을 만족해야 합니다.

#### 3. GGUF v3 매직, 버전, 메타데이터 태그, 정렬 검증
`GgufFile::parse()`는 4바이트 `b"GGUF"` 매직을 확인하고 버전을 `2` 또는 `3`으로 제한합니다. 모든 메타데이터 타입 태그(`0`~`12`)를 검증하고 `saturating_mul`로 `numel`을 계산하며 `data_section_offset`을 `general.alignment`(기본 `32`) 배수로 올림해 `data_section_offset <= raw.len()`을 확인합니다.

#### 4. 적절한 계층에서 수치 유한성 검사 수행
`synop-io`는 원시 가중치 블롭 내부의 `NaN`이나 `Inf` 바이트를 임의로 변형하지 않습니다. 설정·변환 파이프라인은 `synop-translate`에서 명시적 `is_finite()` 검사를 실행하고, 실시간 실행은 `synop-compute`의 4바이트 `DeviceNumericStatus` 래치로 이상치를 감시합니다.
:::

---

## 4. 바이너리 레이아웃 및 지원 dtype 매트릭스

:::details Safetensors v1 및 GGUF v3 사양 (`safetensors.rs` / `gguf.rs`)
| 포맷 | 필드 / 타입 | 상수 / 규칙 | SynOP 처리 |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | 헤더 접두부 | `8`바이트 LE `u64` | `< 8`바이트 또는 `8 + header_len > bytes.len()`이면 거부합니다. |
| Safetensors v1 | 헤더 본문 | UTF-8 JSON 객체 | 외부 의존성 없는 `JsonCursor`로 파싱; `"__metadata__"`는 생략합니다. |
| Safetensors v1 | 텐서 엔트리 | `dtype`, `shape`, `data_offsets` | `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()`을 검사합니다. |
| Safetensors v1 | `F32` / `BF16` / `F16` | 바이트 길이 `% 4 == 0` / `% 2 == 0` | `F32`·`BF16`은 네이티브 업로드; `F16`은 `F16::from_bits().to_f32()`로 디코드합니다. |
| GGUF v3 | 매직 / 버전 | `b"GGUF"`, 버전 `2` 또는 `3` | 불일치 시 `IoError::InvalidFormat`으로 즉시 실패합니다. |
| GGUF v3 | 정렬 | `general.alignment` (기본 `32`B) | `data_section_offset = r.pos.div_ceil(alignment) * alignment`. |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | 태그 `0`, `1`, `30` | `StorageFormat::Dense` (`F32`, `F16`, `BF16`)으로 매핑합니다. |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | 태그 `2`, `8` (`32` 원소/블록) | 블록당 `18`바이트(`Q4_0`), `34`바이트(`Q8_0`). |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | 태그 `12`, `13`, `14` (`256` 원소/블록) | 슈퍼블록당 `144` / `176` / `210`바이트. |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | 태그 `16` (`256` 원소/블록) | 슈퍼블록당 `66`바이트; `QuantScheme::GgufIq2Xxs`로 매핑합니다. |
:::
