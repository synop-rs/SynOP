# TypeScript / Node.js 통합 가이드

`@synop-rs/synop`은 순수 C **Node-API v9** (`crates/synop-node`) 애드온으로 V8 C++ 헤더나 `node-gyp` 없이 Node.js 20+ / Bun / Deno에서 동작합니다.

---

## 1. 무종속성 원칙 검증 항목

| 검증 항목 | 계약 및 확인 근거 |
| :--- | :--- |
| **런타임 npm 의존성** | **0개** (`ts/package.json`에 `dependencies` 블록 없음 — `devDependencies`에 `typescript`와 `@types/node`만 포함) |
| **네이티브 ABI 안정성** | 순수 C Node-API v9 (`libsynop_node` -> `ts/synop_node.node`), V8 C++ 헤더·`node-gyp` 불필요 |
| **결정론적 메모리 해제** | 모든 네이티브 핸들이 TC39 `using` / `[Symbol.dispose]()`를 구현해 스코프 종료 즉시 Rust 메모리 해제 |
| **엄격 타입 검사** | `ts/tsconfig.json` 기준 `tsc --noEmit` 오류 0건, 20개 서브패스 `exports` 제공 |

---

## 2. 빌드 및 테스트

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
cd ts && npm run build && npm test
```

---

## 3. 최신 핵심 API 요약표

| 영역 | 모듈 · API (`@synop-rs/synop`) | 용도 |
| :--- | :--- | :--- |
| **텐서 · 수치 안전성** | `Tensor.fromFloat32Array`, `Tensor.zeros`, `Tensor.ones`, `compute.assertFinite`, `compute.causalMaskF32`, `compute.softmaxMaskSafe`, `compute.numericStatusSnapshot`, `dtype.finiteF32` | 무복사 `Float32Array` 입출력, `using` 즉시 해제, 인과 마스크 정화 |
| **양자화 · FP8 · 하이브리드 루프** | `compute.quantizeFp8E4m3`, `compute.fp8ScaledLinear`, `compute.fusedResidualRmsnorm`, `compute.fusedSiluMul`, `compute.ggufPackQ4K`, `compute.ggufLinear`, `compute.groupInt4Pack`, `compute.groupInt4Linear`, `compute.gatedDeltaProductRecurrence`, `compute.adalnRmsnorm`, `compute.adaptiveDeltaStateUpdate` | FP8/GGUF/INT4 추론 + Householder GDP·AdaLN-RMSNorm·Adaptive-Delta |
| **NAVER DLoop · `PerLoop`/`LastLoop` KV** | `nn.dloopStageConfidence` (`"sum_log_prob" \| "mean_log_prob" \| "product_prob"`), `serve.recurrentKvEffectiveSlots` (`"per_loop" \| "last_loop"`) | 추측 신뢰도 게이팅, 1-슬롯 `LastLoop` KV 정책 |
| **보정 의사결정 · 에스컬레이션** | `serve.fitTemperatureNewton`, `serve.scoreDecisionCandidates`, `serve.computeCalibrationMetrics`, `serve.evaluateEscalationGate` | Newton 온도 보정, ECE/MCE/Brier/NLL, System-1/2 에스컬레이션 |
| **RLCD · 탄력적 깊이 증류 · RL** | `rl.calibratedDecisionLoss`, `rl.rlcdReward`, `rl.ppoClipLossMasked`, `framework.depthLadderSchedule`, `framework.depthDistillationStep`, 20개 라이브 RL 트레이너 | 적정 점수 규칙 RLCD 손실·보상, Ladder/TopTeacher 탄력적 깊이 증류 |
| **6대 멀티모달 · 루프 디퓨전 · 스트리밍 ASR · 피지컬 AI (15심볼)** | `compute.{radialSpatiotemporalAttn, svg2SemanticBlockSparseAttn, sageSmoothQuantAttn, tdtTransducerForwardLoss, tdtGreedyDecode, fastDctActionEncode, fastDctActionDecode}`, `nn.{rtcBlendPrefixInpaint, latentCycleShiftFrames}`, `framework.{meanFlowStep, shortcutScfmStep}`, `rl.{grpoGuardRegulatedRatio, negativeWerReward, reinflowStepLoss, fqlStep}` | 비디오 희소·Sage 어텐션, TDT ASR·`-WER`, FAST DCT·RTC 인페인팅, MeanFlow/SCFM/GRPO-Guard/ReinFlow/FQL |
| **중앙 허브 트랜스파일러** | `SynopTranslateHub` (`supportedDialects`, `transpileHfConfig`, `weaveAll`, `verifyEquivalenceF32`, `certifyModelHub`, `translateSymbolThroughHub`) | 22개 N-API 심볼 중앙 허브 패리티 |

---

## 4. 복사·실행 가능한 End-to-End 예제 (`using` 자동 해제)

저장소의 실행 예제:
- 종합 예제(루프·DLoop·`LastLoop`·보정 의사결정·RLCD·깊이 증류): [`examples/typescript/looped_decision_dloop.ts`](https://github.com/synop-rs/SynOP/blob/main/examples/typescript/looped_decision_dloop.ts)
- 최소 추론 예제: [`examples/typescript/minimal_inference.ts`](https://github.com/synop-rs/SynOP/blob/main/examples/typescript/minimal_inference.ts)

```bash
# 네이티브 애드온 스테이징 + TypeScript 컴파일 후 예제 실행
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && npm run build:ts)
CUDA_VISIBLE_DEVICES= ./ts/node_modules/.bin/tsc --target ES2022 --module NodeNext \
    --moduleResolution NodeNext --lib ES2022,ESNext.Disposable --strict \
    --outDir /tmp/synop-ts-ex examples/typescript/looped_decision_dloop.ts
CUDA_VISIBLE_DEVICES= node /tmp/synop-ts-ex/examples/typescript/looped_decision_dloop.js
```

```ts
import {
  SynopTranslateHub,
  Tensor,
  compute,
  framework,
  nn,
  rl,
  serve,
} from "@synop-rs/synop";

function main(): void {
  // 1. 인과 마스크 수치 안전성 + TC39 `using` 결정론적 Rust 메모리 해제
  using scores = Tensor.fromFloat32Array(new Float32Array([1.0, 2.0, 0.5, 1.5]), [2, 2]);
  compute.assertFinite(scores);
  using mask = compute.causalMaskF32(2);
  using masked = scores.add(mask);
  using probs = compute.softmaxMaskSafe(masked);

  // 2. Layer 1 FP8 E4M3 양자화 및 ScaledLinear
  const wData = new Float32Array(64);
  for (let i = 0; i < wData.length; i += 1) wData[i] = ((i % 11) - 5) * 0.05;
  const xData = new Float32Array(32).fill(0.25);
  using w = Tensor.fromFloat32Array(wData, [2, 32]);
  using x = Tensor.fromFloat32Array(xData, [1, 32]);
  const fp8 = compute.quantizeFp8E4m3(w, true);
  using wFp8 = fp8.wFp8;
  using wScale = fp8.scale;
  using yFp8 = compute.fp8ScaledLinear(x, wFp8, wScale, false);

  // 3. NAVER DLoop 신뢰도 & LastLoop KV 슬롯
  const dloopConf = nn.dloopStageConfidence([0.92, 0.88, 0.95], "sum_log_prob");
  const kvSlots = serve.recurrentKvEffectiveSlots("last_loop", 4);

  // 4. Layer 5 온도 보정, 보정 의사결정 & 에스컬레이션 게이트
  const temp = serve.fitTemperatureNewton([2.5, -0.5, -0.2, 2.0], 2, 2, [0, 1], 64);
  const decision = serve.scoreDecisionCandidates([2.2, -0.3], temp);
  const gate = serve.evaluateEscalationGate(decision.probabilities, 0.70, 0.15, 0.65);

  // 5. Layer 6 RLCD 손실·보상 & 탄력적 깊이 증류
  const rlcd = rl.calibratedDecisionLoss([2.2, -0.3], 0, {
    rule: "hybrid",
    klCoef: 0.05,
    temperature: temp,
    refLogits: [1.9, -0.1],
  });
  const reward = rl.rlcdReward(rlcd.probs, 0, "brier");
  const dd = framework.depthDistillationStep([0.6, 1.4, -0.2], [0.5, 1.9, -0.4], {
    studentDepth: 1,
    teacherDepth: 2,
    maxLoops: 4,
    mode: "ladder",
    divergence: "forward_kl",
    ceWeight: 0.25,
    anchorKlWeight: 0.0,
    targetToken: 1,
  });

  // 6. 중앙 허브 심볼 변환
  const rule = SynopTranslateHub.translateSymbolThroughHub("pytorch", "F.silu", "jax_flax_linen");

  console.log({
    causalProbs: Array.from(probs.toFloat32Array()),
    fp8Out: Array.from(yFp8.toFloat32Array()),
    dloopConf,
    kvSlots,
    fastAccepted: gate.fastAccepted,
    confidence: decision.confidence,
    rlcdLoss: rlcd.totalLoss,
    reward,
    ddAccept: dd.selfSpecAcceptProb,
    hubTarget: rule?.target_expr ?? null,
  });
}

main();
```

---

## 5. HTTP 추론 API 서버로 붙일 때

- 요청 본문의 숫자 배열은 `Float32Array`로 받아 복사 횟수를 줄입니다.
- 핸들러 내부에서 생성한 임시 `Tensor`는 반드시 `using` 블록 안에 두어 장시간 실행 서버의 메모리 누적을 방지합니다.
- 이미 해제된 핸들을 다시 참조하면 즉시 `Error`가 발생하므로 `using` 스코프 밖으로 핸들을 반환하지 않습니다.
- 서브패스 임포트(`@synop-rs/synop/dtype`, `@synop-rs/synop/compute`, `@synop-rs/synop/dist`, `@synop-rs/synop/serve`, `@synop-rs/synop/rl`, `@synop-rs/synop/translate` 등)는 `ts/package.json`의 `exports`에 정의되어 있습니다.

---

## 관련 문서

- [08 — 다중 언어 네이티브 연동 및 게임·모바일 엔진](../../guides/08-polyglot-interop-and-engines.html)
- [보정 의사결정과 RLCD 핵심 개념](../../concepts/calibrated-decisions-and-rlcd.html)
- [루프 모델과 DLoop 가속 핵심 개념](../../concepts/looped-models-and-dloop-acceleration.html)
- [멀티모달 · 루프 디퓨전 · Intern-S2-Mobius 및 피지컬 AI 핵심 개념](../../concepts/multimodal-looped-diffusion-and-physical-ai.html)
- [오류 코드와 문제 해결 사전](../../operations/error-codes-and-troubleshooting.html)
