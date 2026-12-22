# Rust 통합 가이드

SynOP 코어는 외부 C 라이브러리 SDK 없이 순수 Rust 워크스페이스로 빌드됩니다.

---

## 워크스페이스 크레이트 구성

필요한 계층만 골라 `Cargo.toml` 의존성에 추가할 수 있습니다.

| 계층 | 크레이트 | 용도 |
| :--- | :--- | :--- |
| 기초 | `synop-dtype`, `synop-opschema` | 자료형, 양자화 코덱, `Philox` 난수, 연산 스키마 |
| 하드웨어 | `synop-hal` | OS 드라이버 동적 로드, CPU/CUDA/ROCm/Metal/Vulkan/TPU |
| 연산 · 그래프 · 분산 | `synop-compute`, `synop-graph`, `synop-dist` | 텐서 연산, `TieredJitEngine`, `DeviceMesh`, DType 가드 |
| 학습 · 계층 | `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d` | 자동미분 테이프, 옵티마이저, 도메인 계층 |
| 모델 · 서빙 · 진단 | `synop-model`, `synop-serve`, `synop-inspect`, `synop-translate`, `synop-framework` | 추론 서빙, `CompiledModelGraph`, 진단, 변환, RL |

---

## 예제 실행

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop --example mnist_train
```

---

## 단위 테스트 실행

```bash
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal --lib
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib
CUDA_VISIBLE_DEVICES= cargo test -p synop-autograd --lib
CUDA_VISIBLE_DEVICES= cargo test -p synop-serve --lib
```

---

## Rust에서 권장하는 안전 패턴

1. 어텐션 마스크처럼 `-Inf`가 포함된 텐서는 `TypedTensor<MaskSafe>`로 구분합니다.
2. 기울기 검증과 클리핑은 `VerifiedGrads::clip_and_verify`로 한 번에 수행한 뒤 `optimizer.step_verified`에 넘겨 중복 스캔을 없앱니다.
3. GPU 기종이나 CUDA/NCCL 버전이 다른 클러스터에서는 `synop_dist::DTypeCompatibilityResolver::negotiate_cluster_dtype`로 안전한 공통 정밀도를 먼저 확정합니다.
