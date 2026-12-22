# 메모리 관리와 OOM 대응 가이드

SynOP은 GPU 메모리 단편화와 반복 할당 지연을 줄이기 위해 `CachingAllocator`, `CudaVmmService`, `PagedKvPool` 세 계층으로 메모리를 관리합니다.

---

## 메모리 계층 구조

| 컴포넌트 | 역할 | 주요 조회/제어 API |
| :--- | :--- | :--- |
| `CachingAllocator` | 장치 버퍼를 버킷 단위로 풀링·재사용 | `live_bytes()`, `cached_bytes()`, `cache_hits()`, `cache_misses()`, `empty_cache()` |
| `CudaVmmService` | CUDA 가상 주소 공간(`reserve_va`)과 물리 메모리(`create_physical`) 분리 매핑 | `reserve_va`, `create_physical`, `map_and_enable_rw`, `unmap`, `release_physical`, `release_va` |
| `PagedKvPool` | LLM 서빙의 KV 캐시를 고정 크기 페이지 블록으로 할당·회수 | `total_blocks` 설정 및 `PrefixRadixCache` 블록 공유 |

---

## 메모리 사용량 점검 순서

1. **실사용(`live_bytes`) vs 캐시 보유(`cached_bytes`) 구분**
   - `cached_bytes`가 큰 것은 재사용을 위한 정상 풀링 상태입니다.
   - `live_bytes`가 스텝마다 계속 증가하면 참조 해제 누락이나 핸들 미반환(C#/Unity `Dispose()`, C++ RAII 범위, Node.js `using`)을 의심합니다.
2. **유휴 캐시 회수**
   - 학습 페이즈 전환(예: 롤아웃 → 옵티마이저 스텝) 직전에 `empty_cache()`로 미사용 버킷을 반납합니다.
3. **VMM 매핑 대칭 점검**
   - `CudaVmmService`를 직접 다루는 코드는 `map_and_enable_rw` → `unmap` → `release_physical` → `release_va` 순서를 반드시 지킵니다.

---

## OOM 예방 및 대응 체크리스트

### 학습 시

- 배치 크기를 절반으로 줄이기 전에 **그래디언트 누적**과 **활성화 체크포인팅**을 우선 검토합니다.
- 옵티마이저 상태 메모리가 크다면 모델 샤딩(FSDP2) 또는 파라미터 정밀도 구성을 재점검합니다.
- `FP16`/`BF16` 혼합 정밀도 전환 시에는 GPU 호환성과 `GradScaler` 필요 여부를 `gpu-and-cuda-compatibility.md`에서 확인합니다.

### LLM 서빙 시

- `PagedKvPool`의 `total_blocks`를 실제 VRAM 여유량에서 모델 가중치와 활성화 피크를 뺀 예산 안으로 산정합니다.
- 반복 프롬프트 비중이 높다면 `PrefixRadixCache`로 중복 prefill과 KV 복제를 줄입니다.
- KV 캐시 자체가 병목이라면 `TurboQuant`(3/4-bit) 또는 `FP8` KV 압축으로 블록당 바이트 수를 낮춥니다.

### 다중 언어·게임 엔진 호스트

- Unity에서는 `MonoBehaviour.OnDestroy()`에서 네이티브 핸들에 `Dispose()`를 호출합니다.
- TypeScript / Node.js에서는 TC39 `using` 선언으로 요청 종료 시점에 네이티브 메모리가 즉시 반환되게 합니다.
- Android/iOS 모바일 환경에서는 백그라운드 전환 시 캐시를 비우고 양자화 모델(`Q4_0`/`GGUF`)을 기본값으로 둡니다.

---

## 관련 문서

- [오류 코드와 문제 해결 사전](error-codes-and-troubleshooting.html)
- [GPU · CUDA · 이종 백엔드 호환성](gpu-and-cuda-compatibility.html)
- [양자화 포맷 선택 기준](quantization-selection-guide.html)
