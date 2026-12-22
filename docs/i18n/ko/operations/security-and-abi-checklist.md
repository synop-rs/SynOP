# 보안과 C99 ABI 경계 체크리스트

모델 가중치 로딩과 다중 언어 바인딩은 외부 입력이 네이티브 메모리로 들어오는 주요 경계입니다. SynOP은 무피클 직렬화와 C99 ABI 방화벽으로 이 위험을 줄입니다.

---

## 1. 무피클(Zero-Pickle) 모델 입출력 원칙

- 가중치 저장·복원은 `Safetensors`와 `GGUF`를 기본으로 사용합니다.
- 임의 코드 실행 위험이 있는 pickle 기반 아티팩트를 프로덕션 서빙 경로에서 직접 로드하지 않습니다.
- 신뢰하지 않는 외부 가중치 파일은 파일 크기, 텐서 형상, `DType`, 비유한 값(`NaN`/`Inf`) 여부를 먼저 검증한 뒤 메모리에 올립니다.

---

## 2. C99 ABI 경계 안전성 (`crates/synop-ffi/src/firewall.rs`)

| 방어 장치 | 역할 | 점검 항목 |
| :--- | :--- | :--- |
| `ffi_guard` (`catch_unwind`) | Rust 패닉이 `extern "C"` 경계를 넘어 UB를 일으키는 것을 차단 | 모든 신규 `extern "C"` 함수가 `ffi_guard` 내부에서 실행되는가? |
| `ErrorSlot` (1,032B `Copy` TLS) | `dlclose` / `FreeLibrary` 이후에도 안전한 TLS 오류 저장소 | `!needs_drop::<ErrorSlot>()` 정적 단언 유지 여부 |
| `require_non_null` / `NonNull` | `NULL` 포인터 역참조를 `SYNOP_ERR_NULL_POINTER`로 변환 | 모든 입력/출력 포인터 인자에 null 검사가 있는가? |
| UTF-8 / 길이 검증 | 잘못된 문자열·버퍼 오버런 차단 | `c_char` 입력은 UTF-8 검증과 최대 길이 제한을 통과하는가? |
| `SYNOP_ERR_NON_FINITE` | 경계를 넘는 `NaN`/`Inf` 차단 | 수치 버퍼 입력 시 유한성 검사가 의도대로 켜져 있는가? |

---

## 3. 호스트 언어별 메모리·권한 점검

- **C / C++**: 예외 미사용(`-fno-exceptions -fno-rtti`) 래퍼에서 모든 실패 반환 코드를 RAII 소멸자와 함께 처리합니다.
- **C# / Unity**: `IDisposable` 구현을 `try/finally` 또는 `OnDestroy()`에서 호출해 해제 후 사용(use-after-free)과 누수를 막습니다.
- **TypeScript / Node.js**: TC39 `using`으로 네이티브 리소스 수명을 스코프에 묶습니다.
- **Java / Kotlin / Android**: JNI/FFM 경계에서 버퍼 수명이 네이티브 호출 종료 전까지 유지되는지 확인합니다.

---

## 4. 배포·공개 전 최종 점검

- 로그·진단 리포트·예제 코드에 개인 경로, API 키, 토큰, 내부 호스트명이 남아 있지 않은지 확인합니다.
- `receipt.json`이나 벤치마크 산출물에 환경 고유 사용자명이 포함되지 않도록 익명화합니다.
- 공개 저장소 커밋 전에 내부 실험 산출물이나 임시 대용량 파일이 스테이징되지 않았는지 `git status`로 확인합니다.
- C99 헤더(`crates/synop-ffi/include/`)와 실제 심볼 구현이 변경 후 일치하는지 확인합니다.
