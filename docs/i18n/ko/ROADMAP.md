# SynOP 한국어 문서 및 설명집 전체 로드맵

이 문서는 **Docs(사전·명세)** 와 **설명집(실전 튜토리얼·통합 가이드·쿡북)** 을 분리해 단계별로 확충하는 전체 문서 목록입니다.

- 표기: `[x]` 작성 완료 · `[ ]` 신설 예정
- 원칙: Python 예제는 `from synop import nn`, `from synop import compute`, `from synop import translate`처럼 자연스러운 import 관례를 사용합니다.

---

## 1. 설명집 — 입문 튜토리얼 (`tutorials/basics/`)

처음 설치한 개발자가 MNIST 학습부터 저장·추론·안전 점검까지 순서대로 따라가는 실습 트랙입니다.

- [x] `01-install-and-verify.md` — 설치와 환경 점검 (`uv`, `cargo`, CPU/GPU 감지)
- [x] `02-tensor-fundamentals.md` — 텐서 생성, 형상, 브로드캐스트, 기본 연산
- [x] `03-mnist-from-scratch.md` — MNIST 손글씨 분류 (`examples/python/01_mnist_basics.py`, `.ipynb`, `examples/mnist_train.rs`)
- [x] `04-autograd-and-training-loop.md` — 자동미분 `Tape`, `AdamW`, 학습률 스케줄러, `step_verified`
- [x] `05-nan-inf-safety-lab.md` — NaN/Inf·오버플로 주입 실습과 차단·경고 확인
- [x] `06-dataset-and-dataloader.md` — 데이터셋, 미니배치, 셔플, 병렬 인덱스 파이프라인
- [x] `07-save-load-safetensors-gguf.md` — `Safetensors` / `GGUF` 저장·복원 및 `Philox` 시드 재현
- [x] `08-first-inference-and-eval.md` — 추론 모드 전환, 정확도 평가, 지연시간 측정

---

## 1-B. 설명집 — 수학 엔진 튜토리얼 (`tutorials/math/`)

대수 · 텐서 기하학 · 해석학 · 다양체 제약 신경망 통제까지 단방향 DAG 순서대로 실습하는 시리즈입니다.

- [x] `01-math-dag-and-tensor-taxonomy.md` — 수학 단방향 DAG와 `Tensor` / `TensorType` 분류 체계
- [x] `02-algebra-groups-rings-fields.md` — 유한체(`PrimeField`), 잉여환(`ModRing`), 3D 리 군(`SO3`, `SE3`) (`examples/python/03_algebra_and_geometry.py`)
- [x] `03-algebra-engine-and-equivariance.md` — `AlgebraEngine` 사상 합성 검증(`MorphismSpec`), 접기, $SO(3)$ 등변성
- [x] `04-tensor-geometry-and-curvature.md` — `MetricTensor`, 외적(`wedge_product`), 크리스토펠 기호, 구면 $S^2$ 곡률
- [x] `05-analysis-calculus-and-ode.md` — `Domain`, 구적법·몬테카를로 적분, RK4 ODE (`examples/python/02_integration_and_ode.py`, `examples/integration_and_ode.rs`)
- [x] `06-analysis-higher-order-and-pde.md` — 라플라시안·발산, Banach 고정점, Newton 구근, `model.integrate_output`
- [x] `07-space-aware-mhc-and-controller.md` — `SpaceSpec` 다양체 제약(mHC)과 `TensorController` 실시간 통제 (`examples/python/04_space_aware_controller.py`)

---

## 2. 설명집 — 언어별 · 플랫폼별 실전 통합서 (`tutorials/platforms/`)

`08-polyglot-interop-and-engines.md`에 통합돼 있던 내용을 개발 환경별로 분리해, 실제 앱·서비스에 붙이는 과정을 안내합니다.

- [x] `python.md` — Python 패키지 구조, Jupyter 연동, PyTorch 병행 운용
- [x] `rust.md` — `Cargo.toml` 의존성, 피처 플래그, `cargo run --example`, 순수 Rust 배포
- [x] `typescript-node.md` — Node.js / Bun / Deno 연동, `Float32Array`, HTTP 추론 API
- [x] `cpp-and-c99.md` — CMake 연동, `-fno-exceptions -fno-rtti`, RAII 수명 관리
- [x] `unity.md` — UPM 패키지, `MonoBehaviour` 추론 루프, `Texture2D` 변환, `Dispose()`, IL2CPP 빌드
- [x] `unreal-engine.md` — UE 5.3+ 플러그인, 워커 스레드 분리 추론, 패키징 주의점
- [x] `csharp-dotnet.md` — `.NET` 콘솔/ASP.NET Core, `Span<T>` 무복사 호출
- [x] `java-and-kotlin.md` — Java 23 Panama FFM 및 Kotlin Multiplatform 통합
- [x] `android.md` — Android AAR 빌드, JNI 브리지, 모바일 메모리·양자화 운용
- [x] `ios.md` — iOS XCFramework 구성, Swift/cinterop, Metal 백엔드 실행

---

## 3. 설명집 — 도메인별 실전 쿡북 (`tutorials/recipes/`)

- [x] `llm-inference-paged-kv.md` — LLM 로컬 서빙, Paged KV 캐시, Prefix 캐시
- [x] `llm-turboquant-kv-compression.md` — TurboQuant 3/4-bit KV 압축과 품질 검증
- [x] `llm-lora-and-multilora-serving.md` — LoRA 학습·병합 및 다중 테넌트 서빙
- [x] `llm-speculative-decoding.md` — 추측 디코딩(DFlash / DSpark / MTP) 구성 및 비교
- [x] `rl-grpo-dpo-post-training.md` — GRPO / DPO / PPO 선호도 정렬과 RLVR 보상 연결
- [x] `rl-distillation-opd-dmd.md` — OPD / DMD / sCM 증류 파이프라인
- [x] `vision-swin-and-deformable-detr.md` — Swin 윈도우 어텐션 및 Deformable DETR 탐지
- [x] `diffusion-and-video-generation.md` — `MMDiT`, `PatchEmbed3d` / `Unpatchify3d`, `cfg_combine`
- [x] `audio-conformer-and-codec-lm.md` — Log-Mel/MFCC, Conformer ASR, Audio-LM
- [x] `protein-3d-ipa-and-fape.md` — `Rigid3D`, `InvariantPointAttention`, `TriangleAttention`, `fape_loss`
- [x] `gnn-and-snn-workflows.md` — `GraphBatch` GNN 분류 및 스파이킹 신경망(LIF/Spikformer)
- [x] `migrate-from-pytorch.md` — PyTorch 모델 변환, 가중치 재배열, 오차 비교
- [x] `migrate-from-jax-flax.md` — JAX/Flax Linen·NNX 모델 상호 변환과 검증
- [x] `math-engines-algebra-geometry-analysis.md` — `AlgebraEngine` · `MetricTensor` · `AnalysisEngine` 실전 튜토리얼
- [x] `space-aware-mhc-and-tensor-controller.md` — 다양체 제약 학습(mHC)과 `TensorController` 실시간 통제

---

## 4. Docs — 운영 · 성능 · 디버깅 (`operations/`)

- [x] `error-codes-and-troubleshooting.md` — 오류 코드 원인·해결 사전
- [x] `memory-management-and-oom.md` — `CachingAllocator`, VMM, OOM 회수 및 누수 점검
- [x] `gpu-and-cuda-compatibility.md` — GPU/CUDA/ROCm/Metal/Vulkan/TPU 호환성 표
- [x] `multi-gpu-and-cluster-setup.md` — 다중 GPU·이종 클러스터·PD 분리 서빙
- [x] `diagnostics-playbook.md` — 기울기 폭발·소실, 엔트로피 붕괴 진단 리포트 해석
- [x] `profiling-and-benchmarking.md` — 지연시간·처리량 측정과 Tiered JIT 워밍업
- [x] `quantization-selection-guide.md` — FP8 / NVFP4 / MXFP4 / GGUF / NF4 / TurboQuant 선택 기준
- [x] `security-and-abi-checklist.md` — 무피클 원칙, C99 ABI 경계 안전성 체크리스트

---

## 5. Docs — 신설 예정 핵심 개념 (`concepts/` 보강)

기존 14편(`concepts/`)은 유지하며, 아래 6편을 추가합니다.

- [x] `optimizers-and-training-stability.md` — 옵티마이저 계보(12종), `VerifiedGrads`, `GradScaler`, `GradAccumulator`
- [x] `tokenizers-and-text-pipelines.md` — `ByteLevelBpeTokenizer`, `UnigramTokenizer`, `WordPieceTokenizer`, `SpecialTokenIds`
- [x] `lora-and-adapter-composition.md` — 저랭크 어댑터 합성, `SgmvBatchDescriptor`, `MultiLoraBatchDispatcher`
- [x] `speculative-decoding-internals.md` — `MtpModuleChain`, `DFlash`, `DSpark`, `SpeculativeDecodeCoordinator`
- [x] `rl-algorithms-and-advantages.md` — GRPO/Dr. GRPO, RLOO, GAE 어드밴티지 추정 및 20개 라이브 트레이너
- [x] `quantization-codecs-deep-dive.md` — GGUF/NF4/MXFP4/NVFP4/TurboQuant 코덱 바이트 레이아웃과 트레이드오프
- [x] `mathematical-tensor-control-architecture.md` — 대수 · 기하 · 해석학 단방향 DAG와 `SpaceSpec` · `TensorController` 아키텍처
