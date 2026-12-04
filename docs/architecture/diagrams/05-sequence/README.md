# 05. Sequence Diagrams (62-View Atomic Interaction Protocol Suite — v1.3)

> **Status**: **Catalog Frozen & Ready for Wave 1** (`01`–`62` / 62 Atomic Sequence Views Planned across Parts A–D · 21 Waves; Baseline 4 Legacy Views Preserved Until Wave 1 Atomic Refactor)
> **상세 명세**: [09-sequence-architecture.md](../../09-sequence-architecture.md)

각 시퀀스 다이어그램은 **1장 = 1개 원자 실행 프로토콜(메시지 순서 · 락 순서 · `HalEventToken` 비동기 핸드셰이크 · `par` 다중 스트림 중첩 · `alt` 실패/롤백/경계 차단)** 원칙으로 `04-object/` 전 64종을 100% 추적 가능하게 4개 도메인 파트(Part A–D) · 62종으로 구성한다.

## Baseline Legacy Sequence Views (Pre-Wave 1 — Scheduled for Atomic Replacement)

| # | 기존 레거시 시퀀스 | PlantUML | PNG | 원자 승계 대상 (`01`–`62`) |
| :---: | :--- | :---: | :---: | :--- |
| **01** | Parallel CPU Dispatch | [puml](puml/01-parallel-cpu-dispatch.puml) | [png](rendered/01-parallel-cpu-dispatch.png) | `03`으로 정밀 승격 (Wave 1) |
| **02** | Realtime Grad/Param Inspection | [puml](puml/02-realtime-grad-param-inspection.puml) | [png](rendered/02-realtime-grad-param-inspection.png) | `26` + `27`로 2분할 (Wave 9) |
| **03** | ML Framework Translation | [puml](puml/03-ml-framework-translation.puml) | [png](rendered/03-ml-framework-translation.png) | `38` + `39` + `41`로 3분할 (Waves 13–14) |
| **04** | End-to-End Precision Control | [puml](puml/04-e2e-precision-control.puml) | [png](rendered/04-e2e-precision-control.png) | `46` + `47` + `40`–`45`로 분해 (Waves 14–16) |

## Frozen 4-Part Atomic Sequence Roadmap (`01`–`62`, Waves 1–21)

- **Part A — Compute Core (`01`–`16`, Waves 1–6 · `04-object` `01`–`18` 대응)**: Foundation(`01`–`02`) · L0 HAL(`03`–`07`, `14`) · L1 Compute(`08`–`13`) · L2 Tensor(`15`–`16`)
- **Part B — Compiler, Autograd, Inspect & Model (`17`–`31`, Waves 6–11 · `04-object` `19`–`33` 대응)**: L3a Compiler/Autograd/LLM(`17`–`25`) · L3b Inspect(`26`–`29`) · L4 Model(`30`–`31`)
- **Part C — Serving & 4-Language Interop (`32`–`45`, Waves 11–15 · `04-object` `34`–`47` 대응)**: L5 Serve(`32`–`37`) · Interop-1 Translate(`38`–`39`) · Interop-2 4-Language FFI(`40`–`45`)
- **Part D — L6 Framework & `ADR-018`/`ADR-019` (`46`–`62`, Waves 16–21 · `04-object` `48`–`64` 대응)**: L6 Control/DCP/StepAction/LossScaler/RL/Elastic/Resharding(`46`–`52`) · `ADR-018`/`ADR-019` 단일 패러다임(`53`–`62`)
