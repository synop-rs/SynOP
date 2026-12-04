# 06. Class Diagrams (10-Part · 206-View Implementation-Ready Rust/C99/4-Language Type Blueprint — v1.3)

> **Status**: **3 / 206 Complete (Part 1 Batch 1 `001`–`003` Done & Visually Verified · Batch 2 `004`–`006` In Deep Review)**
> **상세 명세**: [10-class-architecture.md](../../10-class-architecture.md)

각 클래스 다이어그램은 **1장 = 1개 구체 소스 모듈(`crates/*/src/*.rs` · `bindings/*` · `xtask/src/*`, 6~11개 구체 타입)** 원칙으로 설계하며, 소배치(2~3장) 단위로 모든 타입의 필드·레이아웃·`#[repr]`·메서드·에러 시그니처를 사전 검토한 뒤 순차 작성한다.

## Completed Atomic Class Diagrams (`3 / 206`)

### Part 1 — Foundation (`synop-dtype` · `001`–`003` Complete)
| # | 모듈 / 파일 | PlantUML | PNG | 타입 | 핵심 불변식 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **001** | `crates/synop-dtype/src/format.rs` | [puml](puml/001-dtype-storage-format-and-abi-tags.puml) | [png](rendered/001-dtype-storage-format-and-abi-tags.png) | 9 | 8B `StorageFormat`(5-variant) · 25종 `ScalarDType`(`U16` 포함) · 32b `CompactFloatSpec` · `F8E4M3FN=32` · `const fn` 승격 |
| **002** | `crates/synop-dtype/src/softfloat.rs` | [puml](puml/002-dtype-softfloat-engine-and-philox.puml) | [png](rendered/002-dtype-softfloat-engine-and-philox.png) | 10 | 10속성 순수 정수 `FloatSpec` · `GenericSoftFloatEngine`(`qNaN=0x7FC0_0000`, `round_to_odd`) · 16B `PhiloxKey` & `Philox4x32_10` |
| **003** | `crates/synop-dtype/src/scalar.rs` | [puml](puml/003-dtype-standard-floats-and-complex.puml) | [png](rendered/003-dtype-standard-floats-and-complex.png) | 8 | `ScalarCodec` ↔ `ComplexScalar` 분리 · `F16`/`BF16`/`TF32`(bits[12:0]==0) · Zero-Copy `Complex64`(align 4)/`Complex128`(align 8) |

## Legacy Baseline Views (Scheduled for Decomposition into Parts 1 & 8)

| 파일 | PlantUML | PNG | 승계 대상 |
| :--- | :---: | :---: | :--- |
| `01-dtype-and-quantization` | [puml](puml/01-dtype-and-quantization.puml) | [png](rendered/01-dtype-and-quantization.png) | Part 1 `001`–`009` (`synop-dtype` 9종)로 정밀 승격 교체 예정 |
| `02-inspect-platform-class` | [puml](puml/02-inspect-platform-class.puml) | [png](rendered/02-inspect-platform-class.png) | Part 8 `142`–`154` (`synop-inspect` 13종)로 정밀 승격 교체 예정 |

## 10-Part Master Class Roadmap (`001`–`206`, 1,870 Concrete Types)

- **Part 1 (`001`–`036`, 36장 · 303타입)**: Foundation (`synop-dtype`, `synop-opschema` 코어 + 14연산 도메인, `synop-opschema-macros`, `xtask/codegen` 4-언어 이미터) — *`3/36` 완료 (`001`–`003`) · Batch 2 (`004`–`006`) 검토 중*
- **Part 2 (`037`–`050`, 14장 · 131타입)**: L0 HAL Part 1 (`synop-hal::pal` 3-OS 방화벽 + `synop-hal::cpu` 1급 병렬 CPU)
- **Part 3 (`051`–`071`, 21장 · 198타입)**: L0 HAL Part 2 (`synop-hal::{core, sync, registry}` + 7개 독립 드라이버 + `coll` 집합/Symmetric/RDMA/Rendezvous)
- **Part 4 (`072`–`091`, 20장 · 191타입)**: L1 Compute (`synop-compute::{op_registry, graph, memory, mesh}`)
- **Part 5 (`092`–`105`, 14장 · 129타입)**: L2 Tensor (`synop-tensor` 독립 텐서·팩토리·인덱싱·BLAS·Linalg·Sparse·등변·FFT)
- **Part 6 (`106`–`121`, 16장 · 166타입)**: L3a NN Modules & State (`synop-nn::{state, module}` 전 레이어군·손실함수)
- **Part 7 (`122`–`141`, 20장 · 188타입)**: L3a Autograd & JIT/AOT (`synop-nn::{autograd, jit}` + 7타깃 백엔드 코드젠 이미터)
- **Part 8 (`142`–`154`, 13장 · 120타입)**: L3b Inspect (`synop-inspect::{session, param_grad, ext}`)
- **Part 9 (`155`–`186`, 32장 · 273타입)**: L4 `synop-model` · L5 `synop-serve` · L6 `synop-framework` · `synop` Facade
- **Part 10 (`187`–`206`, 20장 · 171타입)**: Interop-1 `synop-translate` · Interop-2 `synop-ffi` Core + 4-언어 개별 바인딩 + `synop-web` WASM

전체 206종 모듈 매핑 및 Gate 0 규칙은 [10-class-architecture.md](../../10-class-architecture.md)를 참조한다.
