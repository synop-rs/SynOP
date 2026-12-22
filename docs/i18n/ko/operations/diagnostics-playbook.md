# 진단 플레이북 (기울기 · 노름 · 엔트로피 · 야코비안)

학습이 발산하거나 추론 품질이 갑자기 떨어졌을 때는 가중치만 들여다보는 것보다 기울기 노름, 로짓 엔트로피, 비유한 값 발생 위치를 먼저 확인하는 편이 빠릅니다.

---

## 진단 도구 구성

| 도구 | 위치 | 점검 대상 |
| :--- | :--- | :--- |
| `GradientChecker` | `crates/synop-inspect/src/grad_checker/` | 자동미분 기울기 정확도(유한차분 대조) 및 이상치 |
| `NormChecker` | `crates/synop-inspect/src/norm_checker/` | 파라미터·기울기 노름 폭발/소실, 비유한 값 감지 |
| `JacobianLens` | `crates/synop-inspect/src/jacobian_lens/` | 레이어 민감도·야코비안 스펙트럼·전파 병목 |
| `DiagnosticsCallback` | `crates/synop-framework/src/core/callback.rs` | 학습 루프 내 주기적 진단 스냅샷·경고 수집 |

`DiagnosticsCallback`은 `synop-ffi`(`SynopDiagnosticsCallbackHandle`)와 `synop-node`(`NativeDiagnosticsCallback`)에도 연결되어 있어 여러 호스트 언어에서 동일한 기준으로 학습 상태를 감시할 수 있습니다.

---

## 증상별 해석 표

| 관측 증상 | 의심 원인 | 우선 조치 |
| :--- | :--- | :--- |
| 기울기 노름 급등 후 `NaN` | 학습률 과다, `F16` 오버플로, 정규화 누락 | 학습률 축소, 클리핑 강도 점검, `GradScaler` 활성화 |
| 기울기 노름이 `0`에 수렴 | 기울기 소실, 죽은 활성화, 잘못된 손실 분리 | 초기화 스케일, 잔차 연결, 활성 함수 범위 점검 |
| LLM 출력 로짓 엔트로피 급락 | 모드 붕괴, 과적합, 과도한 KL 페널티/온도 | 온도·엔트로피 보너스·학습률·배치 구성 재조정 |
| LLM 출력 로짓 엔트로피 급증 | 학습률 과다, 잘못된 토큰 마스크/라벨 시프트 | 라벨 `U32` 정렬과 패딩 마스킹 확인 |
| 유한차분 대조(`GradientChecker`) 오차 큼 | 커스텀 역전파 수식 오류, 정밀도 부족 | `F64` 또는 `F32`로 격리 테스트해 수식과 수치 오차 분리 |
| 특정 레이어 야코비안 특잇값 폭주/소실 | 잔차 스케일 불균형, 정규화 배치 오류 | `JacobianLens` 결과에서 병목 블록을 좁혀 집중 수정 |

---

## 권장 진단 루틴

1. **초기 100스텝 기준선 기록**: `DiagnosticsCallback`으로 정상 구간에서의 손실·노름·엔트로피 범위를 저장합니다.
2. **비유한 값 최초 스텝 차단**: 이상 징후가 나오면 `SYNOP_ERR_NON_FINITE` 발생 직전 스냅샷으로 입력과 가중치를 분리 검사합니다.
3. **레이어 국소화**: `NormChecker`로 어느 블록에서 노름이 처음 튀는지 찾은 뒤, 필요할 때만 `JacobianLens`로 민감도를 확인합니다.
4. **기계·환경 교차 확인**: 동일 입력이 CPU `F32`에서는 정상인데 특정 GPU/`FP16`에서만 깨진다면 `gpu-and-cuda-compatibility.md`의 폴백·스케일러 규칙을 점검합니다.

---

## 관련 문서

- [오류 코드와 문제 해결 사전](error-codes-and-troubleshooting.html)
- [GPU · CUDA · 이종 백엔드 호환성](gpu-and-cuda-compatibility.html)
