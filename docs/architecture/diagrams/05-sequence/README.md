# 05. Sequence Diagrams (62-View Atomic Interaction Protocol Suite — v1.3)

> **Status**: **Wave 1 Complete (`01`–`03` / 62 Atomic Sequence Views — Part A Foundation & L0 CPU Started)**
> **상세 명세**: [09-sequence-architecture.md](../../09-sequence-architecture.md)

각 시퀀스 다이어그램은 **1장 = 1개 원자 실행 프로토콜(메시지 순서 · 락 순서 · `HalEventToken` 비동기 핸드셰이크 · `par` 다중 스트림 중첩 · `alt` 실패/롤백/경계 차단)** 원칙으로 `04-object/` 전 64종을 100% 추적 가능하게 4개 도메인 파트(Part A–D) · 62종으로 구성한다.

## Completed Atomic Sequence Views (`01`–`03` — Wave 1: Foundation & L0 Parallel CPU)

| # | 계층 | 원자 시퀀스 프로토콜 | PlantUML | PNG | 대응 `04-object` | 핵심 검증 동적 흐름 (`par` / `alt` / `critical`) |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **01** | Foundation `01b` | **Static `CORE_OP_TABLE` 부트스트랩(`OnceLock`) & `synop_plugin_init()` `ArcSwap` RCU 등록** | [puml](puml/01-static-core-op-table-bootstrap-and-arcswap-oot-registration.puml) | [png](rendered/01-static-core-op-table-bootstrap-and-arcswap-oot-registration.png) | `02`, `03` | `OnceLock` 1회 `.rodata` 고정(0 `.init_array`) · 콜드 `Mutex` `OpNameCollision` 거부 · 무잠금 `ArcSwap::load(Acquire)` 및 `gen 1` 안전 회수 (`ADR-008`/`018`/`GATE-01`/`04`) |
| **02** | Foundation `01` | **`TensorMeta` 뷰 슬라이싱(`BlockAlignmentGuard`) & `O(1)` `Arc` CoW 쓰기 분기** | [puml](puml/02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.puml) | [png](rendered/02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.png) | `01` | `G1-Q1` 비정렬 `Q4_K` 슬라이스 즉시 거부 vs 정렬 Zero-Copy 뷰 · `strong_ref==2` CoW 신규 할당 vs `strong_ref==1` 제자리 재사용 (`INV-3`/`8`/`ADR-005`) |
| **03** | L0 `02::cpu` | **Parallel CPU 32-Core 2-NUMA 디스패치 (`wake_subset`, 스택 `SyncBarrier`, `DenormalGuard`, THP)** | [puml](puml/03-parallel-cpu-numa-sync-barrier-dispatch.puml) | [png](rendered/03-parallel-cpu-numa-sync-barrier-dispatch.png) | `04` | 무-OpenMP/무-Rayon `wake_subset(16)` · `par` NUMA First-Touch 2 MiB THP & `DenormalGuard` RAII · Spurious-Wakeup 안전 0B 스택 `SyncBarrier` (`INV-1`/`ADR-016`/`GATE-03`) |

## Scheduled Atomic Sequence Waves (`04`–`62` — Waves 2–21)

- **Part A Tail (`04`–`16`, Waves 2–6)**: L0 HAL(`04`–`07`, `14`) · L1 Compute(`08`–`13`) · L2 Tensor(`15`–`16`)
- **Part B (`17`–`31`, Waves 6–11)**: L3a Compiler/Autograd/LLM(`17`–`25`) · L3b Inspect(`26`–`29`) · L4 Model(`30`–`31`)
- **Part C (`32`–`45`, Waves 11–15)**: L5 Serve(`32`–`37`) · Interop-1 Translate(`38`–`39`) · Interop-2 4-Language FFI(`40`–`45`)
- **Part D (`46`–`62`, Waves 16–21)**: L6 Framework(`46`–`52`) · `ADR-018`/`ADR-019` 단일 패러다임(`53`–`62`)
