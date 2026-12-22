# 오류 코드와 문제 해결 사전

SynOP은 C99 ABI 경계와 Rust 내부에서 발생한 오류를 프로세스 크래시나 조용한 `NaN` 전파 대신 구조화된 상태 코드와 진단 메시지로 반환합니다.

---

## C99 ABI 상태 코드 (`SynopStatus`)

`crates/synop-ffi/src/firewall.rs`의 `ErrorSlot`(1,032바이트 `Copy` TLS 버퍼)은 Rust 패닉이 `extern "C"` 경계를 넘어 전파되는 것을 차단합니다. 모든 실패 시 `synop_last_error_utf8`로 UTF-8 진단 메시지를 즉시 조회할 수 있습니다.

| 상수 | 코드 | 발생 원인 | 권장 조치 |
| :--- | :---: | :--- | :--- |
| `SYNOP_OK` | `0` | 정상 실행 | — |
| `SYNOP_ERR_NULL_POINTER` | `1` | C/C++/C#/Unity 등에서 `NULL` 핸들 또는 버퍼 포인터 전달 | 초기화 여부와 `Dispose()` 이후 재호출 여부를 확인 |
| `SYNOP_ERR_INVALID_ARG` | `2` | 형상 불일치, 잘못된 UTF-8, 미지원 enum 태그, `StrictError` 정책 위반 | 입력 텐서 `shape`, `dtype`, UTF-8 인코딩, enum 값을 점검 |
| `SYNOP_ERR_NON_FINITE` | `3` | `NaN` 또는 `±Inf`가 경계 또는 검증 단계에서 감지됨 | 학습률 축소, `GradScaler` 활성화, `DiagnosticsCallback`으로 최초 발생 레이어 추적 |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | 수학 연산 정의역 이탈(음수 로그, 확률 범위 이탈 등) | 입력 클램핑 및 epsilon(`1e-6` 등) 적용 여부 확인 |
| `SYNOP_ERR_COMPUTE` | `5` | 커널 실행 실패, OOM, 파일 입출력(`Safetensors`/`GGUF`) 오류 | GPU 메모리 여유량, 드라이버 버전, 파일 경로 권한 확인 |
| `SYNOP_ERR_RL` | `6` | 강화학습 트레이너·보상·롤아웃 상태 오류 | 그룹 크기, 보상 스케일, 어드밴티지 유한성 확인 |
| `SYNOP_ERR_PANIC` | `255` | Rust 내부 패닉을 `catch_unwind` 방화벽이 포착 | `synop_last_error_utf8` 메시지를 보관하고 재현 입력으로 이슈 보고 |

---

## 자주 만나는 상황별 해결 절차

### 1. Python에서 `NaN` / `Inf` 오류가 발생할 때

1. 문제가 발생한 직전 스텝의 입력 텐서에 비유한 값이 없는지 확인합니다.
2. 혼합 정밀도(`F16`) 사용 중이라면 손실 스케일러를 켜거나 `BF16`/`F32`로 비교 실행합니다.
3. `DiagnosticsCallback`을 연결해 기울기 노름 폭발, 출력 로짓 엔트로피 붕괴 여부를 스냅샷으로 확인합니다.

### 2. 드라이버·가속기 미감지 오류

- CUDA/ROCm/Metal/Vulkan 런타임 라이브러리는 `dlopen`으로 동적 탐색됩니다.
- 컨테이너나 가상환경에서 `LD_LIBRARY_PATH`와 드라이버 버전을 먼저 점검합니다.
- GPU가 없는 환경에서는 CPU 백엔드로 자동 폴백되므로, 의도적으로 GPU를 강제하는 테스트라면 `CUDA_VISIBLE_DEVICES` 설정을 확인합니다.

### 3. `DType` 불일치 및 `StrictError`

- `DTypeCompatibilityResolver::resolve_rank` 또는 `negotiate_cluster_dtype`가 `StrictError` 정책에서 실패하면 요청한 `DType`을 현재 GPU·CUDA·NCCL 조합이 지원하지 않는다는 뜻입니다.
- `AutoFallback`으로 안전한 공통 `DType`을 먼저 확인하거나, `gpu-and-cuda-compatibility.md`의 지원 표를 기준으로 설정을 조정합니다.

### 4. `cross_entropy_loss` 입력 타입 오류

- 정답 라벨 텐서는 부동소수점이 아니라 `U32` 타입이어야 합니다.
- Python에서는 `synop.Tensor.from_u32_list(...)`, Rust에서는 `DenseTensor::from_u32_slice(...)`를 사용합니다.

---

## 점검 체크리스트

- FFI 호출 반환값이 `0`(`SYNOP_OK`)이 아니면 같은 스레드에서 즉시 `synop_last_error_utf8`로 원인을 읽습니다.
- 오류 메시지를 로그로 남길 때는 사용자 입력 데이터나 인증 키가 섞이지 않도록 길이와 텐서 메타데이터 위주로 기록합니다.
- 비유한 값 문제가 반복되면 `diagnostics-playbook.md`의 진단 절차로 넘어갑니다.
