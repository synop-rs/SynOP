# Java 23 및 Kotlin Multiplatform 통합 가이드

JVM 백엔드 서비스와 Kotlin Multiplatform(KMP) 앱에서 Rust 네이티브 엔진을 부를 때, 전통적인 JNI는 C 글루 코드 작성과 데이터 복사 비용이 큽니다. SynOP은 Java 23의 **Panama Foreign Function & Memory (FFM)** API로 JNI 글루 없이 `synop-ffi`의 C99 심볼을 직접 호출하며, KMP 공용 모듈로 JVM·Android·iOS를 한 번에 묶습니다.

---

## 1. 무종속성 원칙 검증 항목

| 검증 항목 | 계약 및 확인 근거 |
| :--- | :--- |
| **런타임 JAR 의존성** | **0개** (`jvm/synop-java/build.gradle.kts`에 `implementation` 의존성 없음 — 테스트 전용 JUnit 5만 `testImplementation` 선언) |
| **네이티브 브리지** | JDK 23 내장 `java.lang.foreign` Panama FFM(`Linker`, `MethodHandle`, `MemorySegment`, `Arena`)으로 `libsynop_ffi` 직접 호출 (JNI C 글루 0줄) |
| **POD 레이아웃 검증** | 모든 C99 POD의 `StructLayout.byteSize()`를 JUnit 5 테스트에서 C99 헤더 크기와 1:1 단언 |
| **엄격 컴파일** | `javac -Xlint:all -Werror`, KMP `kotlinc -Werror` 통과 |

---

## 2. 먼저 알아둘 핵심 용어

- **Panama FFM (`java.lang.foreign`)**: Java 22/23에 정식 도입된 표준 네이티브 연동 API입니다. C 글루 코드 없이 `MethodHandle`과 `MemorySegment`로 C99 함수를 직접 호출합니다.
- **`Arena` (수명 스코프)**: 오프힙(off-heap) 네이티브 메모리의 할당과 해제를 `try (Arena arena = Arena.ofConfined())` 블록에 묶어, 블록 종료 시 결정론적으로 메모리를 반환하는 안전 장치입니다.
- **Kotlin Multiplatform (`commonMain`)**: 공통 비즈니스·추론 인터페이스를 한 번만 작성하고, 실제 네이티브 호출만 `jvmMain`(Panama FFM) · `androidMain`(JNI) · `iosMain`(`cinterop`)으로 위임하는 구조입니다.

---

## 3. 디렉터리 구조 (`jvm/`) 및 최신 핵심 API 요약표

| 모듈 | 대상 및 방식 |
| :--- | :--- |
| `jvm/synop-java/` | Java 23 Panama FFM 바인딩 (`rs.synop.core`, `compute`, `nn`, `serve`, `rl`, `translate`, `nativeabi`) |
| `jvm/synop-kmp/` | Kotlin Multiplatform 공용 인터페이스(`commonMain`) + 플랫폼별 구현 |
| `jvm/synop-android/` | Android AAR + 74개 JNI 브리지 + ProGuard 규칙 |

| 영역 | 주요 Java 23 API (`rs.synop.*`) | 용도 |
| :--- | :--- | :--- |
| **텐서 · 수치 안전성** | `Tensor.fromF32`, `TypedTensor.fromF32Finite`, `TypedTensor.causalMaskF32`, `TypedTensor.applyAdditiveMask`, `TypedTensor.softmaxMaskSafe` | `AutoCloseable` RAII, `FiniteState` / `MaskSafeState` 제네릭 안전성 |
| **양자화 · FP8 · 하이브리드 루프** | `Compute.quantizeFp8E4M3`, `Compute.fp8ScaledLinear`, `Compute.fusedResidualRmsNorm`, `Compute.fusedSiluMul`, `Compute.ggufPackQ4K`, `Compute.ggufLinear`, `Compute.groupInt4Pack`, `Compute.groupInt4Linear`, `Compute.gatedDeltaProductRecurrence`, `Compute.adalnRmsnorm`, `Compute.adaptiveDeltaStateUpdate` | FP8/GGUF/INT4 추론 + Householder GDP·AdaLN-RMSNorm·Adaptive-Delta |
| **NAVER DLoop · `PerLoop`/`LastLoop` KV** | `Nn.dloopStageConfidence` (`NnEnums.DLoopConfidenceMetric`), `Serve.recurrentKvEffectiveSlots` (`RecurrentKvCacheMode.PER_LOOP \| LAST_LOOP`) | 추측 신뢰도 게이팅, 1-슬롯 `LastLoop` KV 정책 |
| **보정 의사결정 · 에스컬레이션** | `Serve.fitTemperatureNewton`, `Serve.scoreDecisionCandidates`, `Serve.computeCalibrationMetrics`, `Serve.evaluateEscalationGate` | Newton 온도 보정, ECE/MCE/Brier/NLL, System-1/2 게이트 |
| **RLCD · 탄력적 깊이 증류 · RL** | `Rl.calibratedDecisionLoss`, `Rl.rlcdReward`, `Rl.ppoClipLossMasked`, `Rl.cispoLossMasked`, `Rl.gspoLossMasked`, `Rl.distillDepthStep`, 20개 `Linker.upcallStub` 트레이너 | 적정 점수 규칙 RLCD 손실·보상, Ladder/TopTeacher 탄력적 깊이 증류 |
| **6대 멀티모달 · 루프 디퓨전 · ASR · 피지컬 AI (15심볼)** | `Compute.{radialSpatiotemporalAttn, svg2SemanticBlockSparseAttn, sageSmoothQuantAttn, tdtTransducerForwardLoss, tdtGreedyDecode, fastDctActionEncode, fastDctActionDecode}`, `Nn.{rtcBlendPrefixInpaint, latentCycleShiftFrames}`, `Rl.{meanFlowStep, shortcutScfmStep, grpoGuardRegulatedRatio, negativeWerReward, reinFlowStepLoss, fqlStep}` | 비디오 희소·Sage 어텐션, TDT ASR·`-WER`, FAST DCT·RTC, MeanFlow/SCFM/GRPO-Guard/ReinFlow/FQL (0 JAR) |
| **중앙 허브 트랜스파일러 · 수학 엔진** | `SynopTranslate.supportedDialectsJson`, `SynopTranslate.symbolThroughHubJson`, `NativeMathEngines.SYNOP_ALGEBRA_SO3_EXP_MAP` | 20개 C99 심볼 중앙 허브 패리티 및 리 군·기하·해석 연산 |

---

## 4. 빌드 및 실행 절차

저장소의 실행 예제: [`examples/java/SynopQuickstart.java`](https://github.com/synop-rs/SynOP/blob/main/examples/java/SynopQuickstart.java)

### 1단계: `synop-ffi` 빌드 및 Gradle 검증

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cd jvm && CUDA_VISIBLE_DEVICES= ./gradlew :synop-java:test :synop-kmp:jvmTest
```

### 2단계: Java 23 실행 플래그와 퀵스타트 실행

Panama FFM 네이티브 호출을 허용하려면 JVM 옵션에 `--enable-native-access=ALL-UNNAMED`를 추가합니다.

```bash
cd jvm && CUDA_VISIBLE_DEVICES= ./gradlew :synop-java:compileJava
cd .. && CUDA_VISIBLE_DEVICES= javac -Xlint:all -Werror \
    -cp jvm/synop-java/build/classes/java/main -d /tmp/synop_java_ex \
    examples/java/SynopQuickstart.java
CUDA_VISIBLE_DEVICES= SYNOP_FFI_LIB_PATH=$PWD/target/release/libsynop_ffi.so \
    java --enable-native-access=ALL-UNNAMED \
    -cp /tmp/synop_java_ex:jvm/synop-java/build/classes/java/main \
    SynopQuickstart
```

### 3단계: 복사·실행 가능한 End-to-End 예제 (Java 23 Panama FFM)

```java
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import rs.synop.compute.Compute;
import rs.synop.compute.ComputeOutputs.Fp8QuantizedWeight;
import rs.synop.core.Tensor;
import rs.synop.core.TypedTensor;
import rs.synop.nativeabi.NativeMathEngines;
import rs.synop.nn.Nn;
import rs.synop.nn.NnEnums.DLoopConfidenceMetric;
import rs.synop.rl.Rl;
import rs.synop.rl.RlEnums.DepthDistillationDivergence;
import rs.synop.rl.RlEnums.DepthDistillationMode;
import rs.synop.rl.RlEnums.ProperScoringRule;
import rs.synop.serve.RecurrentKvCacheMode;
import rs.synop.serve.Serve;
import rs.synop.translate.SynopTranslate;

public final class SynopQuickstart {
    public static void main(String[] args) throws Throwable {
        // 1. 인과 마스크 수치 안전성 + AutoCloseable RAII
        float[] wData = new float[64];
        for (int i = 0; i < wData.length; i++) wData[i] = ((i % 11) - 5) * 0.05f;
        float[] xData = new float[32];
        Arrays.fill(xData, 0.25f);

        try (var fin = TypedTensor.fromF32Finite(new float[]{1.0f, 2.0f, 0.5f, 1.5f}, new long[]{2, 2}).unwrap();
             var mask = TypedTensor.causalMaskF32(2).unwrap();
             var masked = TypedTensor.applyAdditiveMask(fin, mask).unwrap();
             var probs = TypedTensor.softmaxMaskSafe(masked).unwrap();
             Tensor w = Tensor.fromF32(wData, new long[]{2, 32}).unwrap();
             Tensor x = Tensor.fromF32(xData, new long[]{1, 32}).unwrap();
             Fp8QuantizedWeight fp8 = Compute.quantizeFp8E4M3(w, true).unwrap();
             Tensor yFp8 = Compute.fp8ScaledLinear(x, fp8.weightFp8(), fp8.scale(), false, null).unwrap()) {

            // 2. NAVER DLoop 신뢰도 & LastLoop KV 슬롯
            float dloopConf = Nn.dloopStageConfidence(
                    new float[]{0.92f, 0.88f, 0.95f}, DLoopConfidenceMetric.SUM_LOG_PROB).unwrap();
            long kvSlots = Serve.recurrentKvEffectiveSlots(RecurrentKvCacheMode.LAST_LOOP, 4).unwrap();

            // 3. Layer 5 보정 의사결정 & 에스컬레이션 게이트
            double temp = Serve.fitTemperatureNewton(
                    new double[]{2.5, -0.5, -0.2, 2.0}, 2, 2, new long[]{0, 1}, 64).unwrap();
            var dec = Serve.scoreDecisionCandidates(new double[]{2.2, -0.3}, temp, null).unwrap();
            var gate = Serve.evaluateEscalationGate(dec.probabilities(), 0.70, 0.15, 0.65).unwrap();

            // 4. Layer 6 RLCD 손실·보상 & 탄력적 깊이 증류
            var rlcd = Rl.calibratedDecisionLoss(
                    new double[]{2.2, -0.3}, new double[]{1.9, -0.1},
                    0, ProperScoringRule.HYBRID, 0.05, temp).unwrap();
            double reward = Rl.rlcdReward(rlcd.probabilities(), 0, ProperScoringRule.BRIER).unwrap();
            var dd = Rl.distillDepthStep(
                    new double[]{0.6, 1.4, -0.2}, new double[]{0.5, 1.9, -0.4}, null,
                    1L, 1, 2, 4, 1.0,
                    DepthDistillationMode.LADDER, DepthDistillationDivergence.FORWARD_KL,
                    1.0, 0.25, 0.0).unwrap();

            // 5. 저수준 Panama FFM (SO(3) 지수 사상) & 중앙 허브 규칙
            double rot0;
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment omega = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, 0.2, -0.3, 0.4);
                MemorySegment rot = arena.allocate(ValueLayout.JAVA_DOUBLE, 9);
                int status = (int) NativeMathEngines.SYNOP_ALGEBRA_SO3_EXP_MAP.invokeExact(omega, rot);
                if (status != 0) throw new IllegalStateException("SO(3) failed: " + status);
                rot0 = rot.getAtIndex(ValueLayout.JAVA_DOUBLE, 0);
            }
            String hubRule = SynopTranslate.symbolThroughHubJson("pytorch", "F.silu", "jax_flax_linen").unwrap();

            System.out.printf("dloop=%.4f kvSlots=%d fastAccept=%b conf=%.3f rlcd=%.4f reward=%.4f ddAccept=%.3f rot0=%.4f hub=%s%n",
                    dloopConf, kvSlots, gate.fastAccepted(), dec.summary().confidence(),
                    rlcd.result().totalLoss(), reward, dd.result().selfSpecAcceptProb(), rot0, hubRule);
        }
    }
}
```

---

## 5. 주의 사항 및 체크리스트

- **스레드와 `Arena` 선택**: 단일 스레드 요청은 `Arena.ofConfined()`가 가장 빠르고 안전합니다. 여러 스레드가 공유해야 하는 읽기 전용 버퍼나 `SyncVecEnv` 업콜 스텁에만 `Arena.ofShared()`를 사용합니다.
- **스코프 탈출 금지**: `try (Arena ...)` 블록을 벗어나면 해당 `MemorySegment`는 즉시 해제됩니다. 네이티브 핸들이 참조하는 버퍼를 스코프 밖으로 넘기지 않습니다.
- **종료 순서**: `SyncVecEnv.close()`는 네이티브 핸들을 먼저 해제한 뒤 공유 콜백 `Arena`를 닫아야 합니다.
- **KMP 공용 경계 유지**: `commonMain`에는 플랫폼 종속 타입(`MemorySegment`, `ByteBuffer`)을 노출하지 않고 순수 Kotlin 배열·도메인 모델만 둡니다.

---

## 관련 문서

- [Android 통합 가이드](android.html)
- [iOS / macOS 통합 가이드](ios.html)
- [08 — 다중 언어 네이티브 연동 및 게임·모바일 엔진](../../guides/08-polyglot-interop-and-engines.html)
- [멀티모달 · 루프 디퓨전 · Intern-S2-Mobius 및 피지컬 AI 핵심 개념](../../concepts/multimodal-looped-diffusion-and-physical-ai.html)
- [오류 코드와 문제 해결 사전](../../operations/error-codes-and-troubleshooting.html)
