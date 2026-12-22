# 블록 양자화와 `Philox` 결정론적 난수

:::tldr
- **해결하는 문제** | `f32` 가중치·KV 벡터의 과도한 메모리·대역폭 비용, 이상치(outlier)로 인한 블록 스케일 낭비, 그리고 전역 난수 상태 공유로 인한 실험 재현 실패·모듈로 편향·`ln(0)` 오류.
- **동작 경로** | 고정 레이아웃 블록 양자화(`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`) + `Philox` 직교 회전 기반 온라인 **TurboQuant**(`RHT` + `Lloyd-Max` + `1비트 QJL`) + `(key, counter)` 무상태 `Philox4x32-10` · `13`개 `RngDomain` 격리
- **런타임 비용** | `4`워드 블록 캐시로 `Philox` 호출 횟수 4배 절감; 가중치당 `2.06`~`8.50`비트 압축 및 `TurboQuant` 3~4비트 온라인 KV 압축(FP16 대비 최대 `4.7×`).
:::

---

## 1. 먼저 알아둘 핵심 용어

이 문서에서 다루는 양자화·난수 관련 용어의 정확한 뜻을 먼저 정리합니다.

- **블록 양자화 (Block Quantization)**: 연속된 `N`개 실수(예: `32`, `64`, `256`)를 한 묶음(블록)으로 잡고, 원소마다 지수 비트를 두는 대신 블록당 **공유 스케일(배율) 하나**만 저장하는 압축 방식입니다. 블록 내부의 상대적인 크기 차이를 보존하면서 전체 용량과 메모리 대역폭을 크게 줄입니다.
- **니블 (Nibble)과 LUT (Lookup Table)**: **니블**은 `1바이트(8비트)`의 절반인 `4비트` 단위입니다(`1바이트`에 숫자 2개를 담아 저장). **LUT**는 자주 쓰는 실수 값들을 배열로 미리 적어 두고, 가중치에는 그 배열의 짧은 번호(인덱스)만 저장하는 표입니다.
- **`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`**:
  - **`FP8`**: `1바이트(8비트)` 부동소수점 규격(`E4M3`은 지수 4비트·가수 3비트로 정밀도 중심, `E5M2`는 범위 중심).
  - **`GGUF` K-quant**: `32`개 또는 `256`개 단위 고정 바이트 블록에 가중치와 스케일을 함께 담는 압축 포맷(`Q4_0`, `Q8_0`, `Q4_K`~`Q6_K`, `IQ2_XXS`).
  - **`NF4` (NormalFloat 4-bit)**: 정규분포를 따르는 가중치에 맞춘 `16`개 값 `LUT`를 쓰고, 스케일 값 자체도 한 번 더 압축(이중 양자화)하는 `QLoRA` 방식.
  - **`MXFP4`**: `OCP` 표준 마이크로 스케일링 규격으로, `32`개의 `4비트` 실수와 `2`의 거듭제곱 공유 스케일 `1바이트`(`F8E8M0FNU`)를 짝지어 저장.
  - **`NVFP4`**: NVIDIA Blackwell 세대에 맞춘 2단계 스케일 `4비트` 규격(`QuantScheme::Nvfp4E2M1`). `16`개의 `FP4 E2M1` 원소(`8 B`)마다 `1 B` 블록 스케일(`F8E4M3FN`)을 두고, 그 위에 텐서 단위 `f32` 전역 스케일을 한 겹 더 둡니다(`MXFP4`보다 블록이 절반 크기라 이상치 대응에 유리하며 `s_eff == 0.0`일 때 `NaN` 대신 `0.0`을 반환하는 제로 블록 가드 포함).
- **TurboQuant (`TurboQuant_mse` · `TurboQuant_prod`)**: Google Research가 제안한 **데이터 비의존(data-oblivious) 온라인 벡터·KV 캐시 양자화** 기법입니다. 사전 캘리브레이션이나 블록별 min/max 메타데이터 없이, ① `Philox4x32`로 결정론적 부호를 생성해 `O(d log d)` **랜덤 고속 월시-하다마드 직교 회전(RHT)**을 걸어 특정 좌표에 몰린 이상치 에너지를 전 좌표에 고르게 분산시키고, ② 정규분포 $\mathcal{N}(0, 1)$에 정보이론적으로 최적인 **Lloyd-Max 스칼라 중심점(`2`/`3`/`4`비트)**으로 압축(`TurboQuant_mse`)합니다. 어텐션 내적($\langle q, k \rangle$)처럼 편향이 치명적인 연산에서는 ③ `(b-1)`비트 MSE 잔차 $r = x - \hat{x}_{\text{mse}}$에 **1비트 QJL(Quantized Johnson-Lindenstrauss) 부호 스케치**를 붙여 수학적으로 **비편향(unbiased) 내적 추정량**(`TurboQuant_prod`)을 만듭니다.
- **`PRNG` (Pseudo-Random Number Generator, 의사난수 생성기)**: 시드(시작 번호)로부터 결정론적 수식으로 난수처럼 보이는 수열을 만드는 알고리즘입니다.
- **전역 상태형 RNG vs 카운터 기반 RNG**: **전역 상태형 RNG**(`torch.manual_seed` 등)는 프로세스 전체가 커서(내부 상태) 하나를 공유하며, 누가 한 번만 더 뽑아도 이후 모든 수열이 바뀝니다. **카운터 기반 RNG**(`Philox4x32-10`)는 내부 커서 없이 `(key, counter)` 입력을 수식에 넣는 순수 함수라서, 호출 순서·스레드 배치와 무관하게 항상 같은 좌표에서 같은 값이 나옵니다.
- **모듈로 편향 (Modulo Bias)**: 난수를 원하는 범위 `bound`로 자를 때 단순히 나머지 연산(`r % bound`)을 쓰면, `bound`가 `2^32`나 `2^64`의 약수가 아닐 때 앞쪽 나머지가 뒤쪽 나머지보다 더 자주 나오는 왜곡입니다.
- **개구간 `(0, 1)`과 `ln(0)`**: `0`과 `1`을 포함하지 않는 범위입니다. Gumbel-Max 샘플링이나 Box-Muller 변환은 `ln(u)`를 계산하므로 `u == 0.0`이 나오면 `-Inf`가 발생합니다.

---

## 2. 발생하는 문제와 SynOP의 해결 방향

수십~수백억 파라미터 모델을 `f32`(원소당 `4바이트`)로 저장하면 메모리 용량보다 **메모리에서 연산기로 가중치를 읽어 오는 대역폭**이 추론 속도를 제한합니다. 반대로 전역 난수 생성기를 공유하면 드롭아웃, 데이터 셔플, 디퓨전 노이즈, 토큰 샘플링이 서로 얽혀 로그용 난수 한 번만 추가해도 전체 실험 결과가 달라집니다.

SynOP은 `synop-dtype`에서 다음 두 가지 원칙으로 이 문제를 다룹니다.

1. **고정 레이아웃 블록 양자화 + 직교 회전 온라인 양자화(TurboQuant)**: 가중치 저장용 `FP8`, `GGUF`, `NF4`, `MXFP4`, `NVFP4` 계열을 컴파일 시점 고정 블록 크기로 구현하고(`FP8` `NaN` 검사는 8레인 `SWAR`), 실시간 KV 캐시·임베딩 벡터는 `Philox4x32` 직교 회전 + Lloyd-Max + 1비트 QJL 기반의 `#![no_std]` **TurboQuant**(`synop-dtype/src/turboquant.rs`)로 블록 메타데이터 없이 압축합니다.
2. **도메인 분리형 카운터 난수**: 단일 전역 시드 대신 `16바이트` `PhiloxKey`와 `u64` 카운터 조합, 그리고 `13`개의 고유 `RngDomain` 태그를 써서 서브시스템 간 난수 간섭을 차단합니다. TurboQuant의 직교 회전 부호와 QJL 투영 행렬도 이 `Philox4x32`를 직접 사용해 디바이스·언어 간 비트 일치를 보장합니다.

---

## 3. 핵심 구조

:::cards
@card [FP8 계열] `1 B` 래퍼 9종
`F8E4M3FN`, `F8E5M2`, `F8E3M4`, `F8E4M3`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E4M3B11FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`를 제공합니다. `DECODE_LUT[256]`과 분기 없는 8레인 `swar_has_nan_u64` 검사를 포함합니다.

@card [GGUF] K-quant 및 기본 블록
고정 바이트 블록: `Q4_0`(`18 B/32`), `Q8_0`(`34 B/32`), `IQ4_NL`(`18 B/32`), `Q4_K`(`144 B/256`), `Q5_K`(`176 B/256`), `Q6_K`(`210 B/256`), `IQ2_XXS`(`66 B/256`).

@card [NF4 · MXFP4 · NVFP4] 4비트 특화 코덱
`Nf4DoubleQuantCodec`(`8 B`)은 `block_size: 64`, `dq_group_size: 256`, `16`항목 `NF4_LUT`를 씁니다. `Mxfp4Codec`(`0 B`)은 `32`개 `FP4_E2M1FN`(`16 B`) + `F8E8M0FNU`(`1 B`)를, `Nvfp4TwoLevelCodec`(`0 B`)은 `16`개 `FP4 E2M1`(`8 B`) + `F8E4M3FN`(`1 B`) + `f32` 전역 스케일을 패킹합니다.

@card [TurboQuant] 직교 회전 + Lloyd-Max + 1비트 QJL
`synop-dtype/src/turboquant.rs`(`#![no_std]`, `#![forbid(unsafe_code)]`, `libm` 미사용). `Philox4x32` 2라운드 고속 월시-하다마드 회전(`rht_forward_inplace`)과 최적 `2`/`3`/`4`비트 Lloyd-Max 코드북(`TurboQuant_mse`), 잔차 1비트 QJL 비편향 내적(`TurboQuant_prod`)을 6개 언어(`Rust` · `Python` · `TypeScript` · `C99/C++20` · `C#` · `Java 23`)에서 동일하게 제공합니다.

@card [결정론 난수] `PhiloxRng` · `13`개 `RngDomain`
`Philox4x32-10`으로 `(key, counter)`에서 난수 4워드 블록을 계산하고 캐시합니다. Lemire 기각 샘플링으로 모듈로 편향을 제거하고, `53`비트 `f64` 개구간 `(0, 1)`로 `ln(0)` 위험을 차단합니다.
:::

```mermaid
flowchart TD
    subgraph SEED["루트 시드와 도메인 분리"]
        ROOT["사용자 시드 (u64)"]:::copper
        DOM["13개 RngDomain 64비트 태그<br/>초기화 · 드롭아웃 · 셔플 · 샘플링 · 진단"]:::teal
        FOLD["PhiloxKey::from_seed_domain_stream()<br/>10라운드 fold_in으로 도메인 · 스트림 분리"]:::teal
    end

    subgraph ENGINE["Philox4x32-10 카운터 엔진"]
        BLK["PhiloxRng (4워드 블록 캐시)<br/>호출 횟수 4배 절감"]:::teal
        OUT1["53비트 f64 개구간 (0, 1)<br/>ln(0) 방지 (Box-Muller / Gumbel-Max)"]
        OUT2["Lemire 기각 범위 샘플링<br/>모듈로 편향 없는 u32/u64 · Fisher-Yates 셔플"]
        OUT3["Rademacher {-1.0, +1.0}<br/>확률적 반올림 · TurboQuant RHT/QJL"]
    end

    ROOT --> FOLD
    DOM --> FOLD
    FOLD --> BLK
    BLK --> OUT1 & OUT2 & OUT3
```

---

## 4. 기존 방식과 차이

:::compare
@col bad 전역 상태형 난수 (`torch.manual_seed`)
- 드롭아웃, 데이터 셔플, 디퓨전 노이즈, 토큰 샘플링이 하나의 가변 커서를 공유합니다.
- 텔레메트리용 난수 1회 추가나 워커 수 변경만으로 이후 모든 텐서 결과가 달라집니다.
- `r % bound` 연산이 2의 거듭제곱이 아닌 어휘·데이터셋 크기에서 모듈로 편향을 만듭니다.
- `24`비트 `f32` 난수는 작은 확률을 뭉개고 Gumbel-Max의 `ln(0)` 위험을 남깁니다.

@col good SynOP `PhiloxRng` + `13`개 `RngDomain` 태그
- `16 B` `PhiloxKey`와 `u64` 카운터 조합이 디바이스·스레드 실행 순서와 무관하게 같은 결과를 냅니다.
- `13`개의 고유 64비트 `RngDomain` 태그를 10라운드 `fold_in`으로 분리해 서브시스템 간 간섭을 끊습니다.
- Lemire 곱셈-상위비트 기각 방식(`sample_bounded_u32` / `u64`)으로 모듈로 편향을 제거합니다.
- 엄격 개구간 `53`비트 `f64`(`sample_open01_f64`)로 정밀도 손실과 `ln(0)`을 동시에 방지합니다.
:::

---

## 5. 난수 파생 및 추출 흐름

:::steps
#### 1. 도메인 분리 `PhiloxKey` 생성
`PhiloxRng::from_seed(seed, RngDomain::DLM_SAMPLE)` 또는 `PhiloxKey::from_seed_domain_stream(seed, domain, stream_id)`로 키를 만듭니다. 다른 서브시스템이 같은 `(seed, counter)`를 써도 수열이 겹치지 않습니다.

#### 2. `fork(sub_tag)`로 독립 자식 스트림 분리
`PhiloxRng::fork`는 10라운드 `fold_in(sub_tag)`으로 상관없는 자식 생성기를 만듭니다. 레이어별·분산 랭크별 워커가 순서와 무관하게 비트 동일한 수열을 재현합니다.

#### 3. 4워드 블록 캐시로 호출 비용 절감
`PhiloxRng`는 `[u32; 4]` 출력 블록을 내부에 보관해 `u32` 4회 추출마다 암호화 라운드를 한 번만 실행합니다.

#### 4. 용도에 맞는 안전한 분포 함수 호출
`ln(u)` 변환에는 `next_open01_f64()`, 편향 없는 인덱스 선택에는 `next_bounded_u64(bound)`, 제자리 순열에는 `shuffle(slice)`를 사용합니다.
:::

---

## 6. 현재 제약과 주의점

- **블록 양자화는 손실 압축**: `f32`에서 `2`~`8`비트로 줄이면 반올림 오차가 필연적으로 생기므로, 민감한 계층은 `synop-inspect::QuantSensitivityForensics`(SQNR 측정)로 먼저 허용 오차를 확인하는 것이 안전합니다.
- **FP8 변형 호환성**: `FNUZ` 변형(AMD CDNA/MI300 등)과 `FN` 변형(NVIDIA Ada/Hopper 등)은 `NaN` 비트 인코딩과 스케일 바이어스가 다르므로 하드웨어에 맞는 래퍼를 선택해야 합니다.
- **`NVFP4` 하드웨어 실행 범위**: `Nvfp4TwoLevelCodec`과 `quant_matmul` CPU/범용 경로는 단위 테스트로 검증되어 있으며, `cuda_nvfp4_tensorcore_gemm_raw`의 실 TensorCore 가속 경로는 Blackwell(SM100/SM120) 하드웨어가 필요합니다.
- **TurboQuant 차원 제약과 QJL 분산**: 고속 월시-하다마드 변환(`FWHT`)은 벡터 차원 `d`가 2의 거듭제곱(`32`, `64`, `128`, `256` 등)일 때만 정확히 동작하며, 그 외 차원은 `TurboQuantError::DimNotPowerOfTwo`를 반환합니다. 또한 `TurboQuant_prod`의 1비트 QJL 보정은 기댓값 기준 비편향(`bias ≈ 0`)이지만 단일 시드 샘플에는 $O(\|q\|_2 \|r\|_2 / \sqrt{d})$ 분산이 존재하므로, 높은 정밀도가 필요한 헤드에는 `4`비트(`3b MSE + 1b QJL`) 사용을 권장합니다.

---

:::details 구현 명세 (블록 레이아웃 · `Philox` 상수 · 13개 `RngDomain` 태그)
`Philox4x32-10` 상수: `M0 = 0xD251_1F53`, `M1 = 0xCD9E_8D57`, `W0 = 0x9E37_79B9`, `W1 = 0xBB67_AE85`. `SWAR` (`SIMD Within A Register`): `64`비트 정수 한 개에 `FP8` `8`개를 담아 분기 없이 `NaN`을 동시에 검사하는 기법(`swar_has_nan_u64`).

| 포맷 / 구조체 | 블록 원소 수 | 패킹 바이트 | 가중치당 비트(근사) | 핵심 특징 |
| :--- | :---: | :---: | :---: | :--- |
| FP8 (`F8E4M3FN` .. `F8E5M3FNU`) | `1` | `1 B` | `8.00` | `9`개 래퍼; `DECODE_LUT[256]`; 8레인 SWAR `NaN` 검사 |
| `GgufQ8_0Block` | `32` | `34 B` | `8.50` | `32 × i8` + `2 B` 스케일 |
| `GgufQ4_0Block` / `GgufIq4NlBlock` | `32` | `18 B` | `4.50` | `16 B` 패킹 니블 + `2 B` 스케일 |
| `GgufQ4KBlock` | `256` | `144 B` | `4.50` | 서브블록 스케일 포함 K-quant 슈퍼블록 |
| `GgufQ5KBlock` | `256` | `176 B` | `5.50` | 5비트 K-quant 슈퍼블록 |
| `GgufQ6KBlock` | `256` | `210 B` | `6.56` | 6비트 K-quant 슈퍼블록 |
| `GgufIq2XxsBlock` | `256` | `66 B` | `2.06` | 초저비트 중요도 양자화 블록 |
| `Mxfp4Codec` (`0 B` ZST) | `32` | `16 B` + `1 B` 스케일 | `4.25` | `FP4_E2M1FN` + 공유 `F8E8M0FNU`(`2^-127..=2^127`, `0xFF`=`NaN`) |
| `Nvfp4TwoLevelCodec` (`0 B` ZST) | `16` | `8 B` + `1 B` + 전역 `f32` | `~4.50` (+전역 `4 B`) | `FP4 E2M1` + `F8E4M3FN` 블록 스케일 + `f32` 전역 스케일; 제로 블록 가드; GPU 융합 GEMM 진입점(`cuda_nvfp4_tensorcore_gemm_raw`) |
| `Nf4DoubleQuantCodec` (`8 B`) | `64` (`dq=256`) | `32 B` 니블 + dq 스케일 | `~4.13` | `[-1.0, +1.0]` `16`항목 `NF4_LUT`, MSB 우선 니블 |
| `TurboQuantCodec` (`MSE` 2/3/4b) | `d` (`2^k`, 예: `128`) | `d·b/8` + `4 B` 노름 | `2.25` / `3.25` / `4.25` | `Philox4x32` 2라운드 FWHT 직교 회전 + $\mathcal{N}(0,1)$ Lloyd-Max 중심점, 블록별 min/max 0B |
| `TurboQuantCodec` (`Prod` 3/4b) | `d` (`2^k`, 예: `128`) | `d·(b-1)/8` + `d/8` QJL + `8 B` | `3.50` / `4.50` | `(b-1)`비트 MSE + 1비트 QJL 잔차 부호 스케치; 비편향 내적 추정 $\widehat{\langle q, k\rangle}$; 6개 언어 FFI/바인딩 노출 |

| `RngDomain` 상수 | 16진 태그 | 격리 서브시스템 |
| :--- | :--- | :--- |
| `WEIGHT_INIT` | `0x5749_4E49_5400_0001` | 파라미터 초기화 |
| `DROPOUT` | `0x4452_4F50_4F55_5402` | 드롭아웃 마스크 |
| `DIFFUSION_INIT` | `0x4449_4646_494E_4903` | 디퓨전 초기 잠재 노이즈 |
| `DIFFUSION_STEP` | `0x4449_4646_5354_4504` | 디노이징 스텝 노이즈 주입 |
| `DIFFUSION_TIMESTEP` | `0x4449_4646_5449_4D05` | 학습 타임스텝 샘플링 |
| `DLM_CORRUPT` | `0x444C_4D43_4F52_5206` | 디퓨전 LM 토큰 마스킹 / 손상 |
| `DLM_SAMPLE` | `0x444C_4D53_414D_5007` | 디퓨전 LM 역샘플링 |
| `DLM_REMASK` | `0x444C_4D52_454D_4108` | 디퓨전 LM 신뢰도 리마스킹 |
| `TOKEN_SAMPLE` | `0x544F_4B53_414D_5009` | 자기회귀 토큰 샘플링 |
| `SPEC_VERIFY` | `0x5350_4543_5645_520A` | 투기적 디코딩 검증 |
| `DATA_SHUFFLE` | `0x4441_5441_5348_550B` | 데이터셋 / 배치 Fisher-Yates 셔플 |
| `SKETCH_LINALG` | `0x534B_4554_4348_4C0C` | 확률적 선형대수 스케칭 |
| `TELEMETRY` | `0x5445_4C45_4D45_540D` | 샘플링 / 진단 텔레메트리 |
:::
