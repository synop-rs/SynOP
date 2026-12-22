# 양자화 코덱 심층 구조

:::tldr
- **해결하는 문제** | 가중치 저장 포맷(`GGUF`, `GPTQ`, `AWQ`, `NF4`), 하드웨어 가속 포맷(`MXFP4`, `NVFP4`, `FP8`), 실시간 KV 압축(`TurboQuant`)의 바이트 레이아웃과 오차 특성이 모두 다릅니다.
- **동작 경로** | `crates/synop-dtype/src/quant/`의 고정 바이트 블록 코덱 + `QuantBlockRegistry` / `CustomQuantRegistry` + `synop-dtype/src/turboquant.rs`
- **핵심 보증** | 모든 코덱이 고정 블록 크기와 명시적 디코드 경로를 가지며, 제로 스케일·비유한 값 가드를 내장합니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **대칭 vs 비대칭 양자화**: **대칭**은 `0`을 기준으로 `±scale`만 쓰며 연산이 단순합니다(`Q4_0`, `Q8_0`). **비대칭**은 영점(`zero-point`/`min`)을 추가로 저장해 치우친 분포에서도 범위를 아낍니다(`Q4_1`, `HQQ`).
- **슈퍼블록 K-quant**: `256`개 가중치를 큰 블록으로 묶고 내부 서브블록 스케일 자체를 다시 압축해 비트당 정밀도를 높이는 `GGUF` 설계(`Q4_K`, `Q5_K`, `Q6_K`)입니다.
- **2단계 스케일 (Two-Level Scaling)**: `NVFP4`처럼 작은 로컬 블록(`16`개 원소)에 `FP8` 스케일을 붙이고, 그 위에 텐서 전역 `f32` 스케일을 얹어 이상치와 전체 크기 범위를 동시에 잡습니다.
- **직교 회전 + Lloyd-Max + QJL**: `TurboQuant`는 `Philox4x32` 기반 고속 월시-하다마드 회전으로 이상치를 퍼뜨린 뒤 정규분포 최적 양자화기(`Lloyd-Max`)로 압축하고, 내적 편향을 없애기 위해 잔차에 1비트 `QJL` 부호 스케치를 덧붙입니다.

---

## 2. SynOP 양자화 코덱 카탈로그 (`crates/synop-dtype/src/quant/`)

| 계열 | 대표 타입 | 바이트 / 블록 특성 |
| :--- | :--- | :--- |
| **GGUF 기본** (`gguf/legacy_q.rs`) | `GgufQ4_0Block` (`18 B`), `GgufQ8_0Block` (`34 B`), `GgufIq4NlBlock` (`18 B`) | `32`개 원소 고정 블록, 범용 CPU·모바일 배포 |
| **GGUF K-quant / IQ** (`gguf/k_quants.rs`, `iq_quants.rs`) | `GgufQ4KBlock` (`144 B`), `GgufQ5KBlock` (`176 B`), `GgufQ6KBlock` (`210 B`), `GgufIq2XxsBlock` (`66 B`) | `256`개 원소 슈퍼블록, 저비트 고효율 저장 |
| **확장 LLM 코덱** (`extended_llm.rs`) | `GgufQ4_1Codec`, `GgufQ2KCodec`, `GgufQ3KCodec`, `GgufIq4XsCodec`, `GgufIq3XxsCodec`, `GgufIq1SCodec`, `BnbFp4Codec`, `HqqInt4Codec`, `HqqInt2Codec` | 초저비트(`1~3`비트) 및 `bitsandbytes`/`HQQ` 호환 |
| **가중치 전용** (`weight_only/`) | `Nf4DoubleQuantCodec`, `GptqInt4Codec`, `AwqInt4Codec`, `BitNet158Codec`, `QuantizedDotF32` | 정규분포 `LUT`(NF4), 활성화 인지(AWQ/GPTQ), 1.58비트(BitNet) |
| **마이크로 스케일** (`microscaling/`) | `Mxfp4Codec` (32원소 + `E8M0`), `NVFP4` (16원소 + `E4M3` + `f32`) | 최신 텐서 코어 친화 4비트 포맷 |
| **온라인 KV 압축** (`turboquant.rs`) | `TurboQuant_mse`, `TurboQuant_prod` | 블록 메타데이터 없는 데이터 비의존 2·3·4비트 압축 |
| **확장 레지스트리** (`custom.rs`, `weight_only/mod.rs`) | `QuantBlockRegistry`, `CustomQuantRegistry` | 내장·커스텀 코덱 메타데이터 등록 및 오류(`QuantCodecError`, `GgufCodecError`) 통합 |

---

## 3. 실전 선택 시 트레이드오프

1. **품질 vs 용량**: 같은 4비트라도 `Q4_K`/`AWQ`/`NVFP4`는 `Q4_0`보다 이상치 보존력이 좋습니다.
2. **하드웨어 가속 일치**: `NVFP4`는 Blackwell(`sm_100`/`sm_120`) + CUDA ≥ 12.8 조건을 충족할 때만 네이티브로 실행됩니다(`DTypeCompatibilityResolver::resolve_nvfp4`).
3. **캐시 오염 방지**: 서빙의 `PagedKvPool` / `PrefixRadixCache`는 `KvBlockQuantDesc`의 `quant_fingerprint`로 포맷이 다른 KV 블록 공유를 자동 차단합니다.

---

## 관련 문서

- [양자화와 Philox 결정론](quantization-and-philox-determinism.html)
- [양자화 포맷 선택 기준](../operations/quantization-selection-guide.html)
- [TurboQuant KV 압축](../tutorials/recipes/llm-turboquant-kv-compression.html)
