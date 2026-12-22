# 프로파일링과 벤치마킹 가이드

성능 수치는 첫 실행의 컴파일·캐시 적재 비용과 안정 상태(steady-state)의 실행 시간을 분리해야 신뢰할 수 있습니다.

---

## 핵심 측정 · 가속 컴포넌트

| 컴포넌트 | 역할 |
| :--- | :--- |
| `LockFreeHdrHistogram` | 뮤텍스와 핫패스 할당이 없는 256버킷 로그-선형 지연시간 히스토그램 (≤ 6.25% 상대 오차, 최대 약 4.77시간) |
| `TieredJitEngine` | 호출 횟수에 따라 4단계(`Tier0Eager` → `Tier1FusedJit` → `Tier2SpecializedCached` → `Tier3AotFrozen` / `SYNPAOT3`)로 실행 계층을 승격하고 `freeze_to_aot_v3_bytes` / `load_frozen_aot_v3`로 직렬화 지원 |
| `SymbolicJitExecutor` | 동적 형상 실행, 캐시 적중(`cache_hits()`), 재컴파일(`recompile_count()`) 추적 |
| `CompiledModelGraph` / `CompiledServingRunner` | 모델 그래프 컴파일과 서빙 스텝 실행 통합 |

---

## 신뢰할 수 있는 벤치마크 5단계

1. **백엔드·정밀도 고정**: `DTypeFallbackPolicy::StrictError`를 사용해 의도치 않은 자동 폴백이 측정에 섞이지 않게 합니다.
2. **워밍업 분리**: `TieredJitEngine`의 승격(`current_tier()`)과 `CachingAllocator` 버킷 예열이 끝날 때까지 초기 반복을 버리고 측정 구간을 시작합니다.
3. **평균 대신 분위수 기록**: `LockFreeHdrHistogram`으로 `p50`·`p95`·`p99`와 `min`/`max`를 함께 기록합니다.
4. **캐시·재컴파일 횟수 병기**: `SymbolicJitExecutor`의 `cache_hits()`와 `recompile_count()`를 확인해 동적 형상 재컴파일 스파이크를 배제합니다.
5. **메모리 지표 동시 확인**: `CachingAllocator::live_bytes()`와 `cached_bytes()`가 측정 도중 계속 늘어나지 않는지 확인합니다.

---

## AOT 고정(Freeze) 활용

- 서빙 콜드 스타트가 중요하다면 `TieredJitEngine::freeze_to_aot_v3_bytes()`로 컴파일 산출물을 저장하고, 기동 시 `load_frozen_aot_v3(...)`로 복원합니다.
- 정밀도 에포크나 어댑터 태그가 바뀌는 워크로드에서는 `update_precision_epoch()` / `update_adapter_tag()`로 stale 캐시 재사용을 방지합니다.

---

## 결과 보고 시 권장 항목

- 하드웨어 기종(`GpuArchFamily`), 드라이버·CUDA·NCCL 버전
- 요청 `DType`과 실제 확정 `DType` (폴백 여부 명시)
- 배치 크기, 시퀀스 길이, 워밍업 반복 수, 본 측정 반복 수
- `p50`/`p95`/`p99` 지연시간(ms) 및 처리량(tokens/s 또는 samples/s)
- 피크 `live_bytes`와 `cached_bytes`
