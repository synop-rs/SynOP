# 오디오 전처리, Conformer ASR, 코덱 LM

외부 C 오디오 라이브러리(`libsndfile`, `ffmpeg` 등)에 의존하지 않고, 순수 Rust 기반 `synop.audio` 모듈만으로 **파형 전처리(STFT/Mel/MFCC) → 스트리밍 음성 인식(Conformer + RNN-T) → 신경 오디오 코덱 양자화(RVQ/FSQ)**까지 구성하는 레시피입니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **STFT / ISTFT** | 짧은 시간 창(window, 예: Hann)을 이동시키며 파형을 주파수 스펙트럼으로 바꾸는 단시간 푸리에 변환(STFT)과, 스펙트럼을 다시 파형으로 복원하는 역변환(ISTFT)입니다. |
| **Mel / MFCC** | 사람의 청각 민감도(저주파는 세밀하게, 고주파는 넓게)를 반영한 Mel 필터뱅크 스펙트로그램과, 이를 이산 코사인 변환(DCT)으로 압축한 음성 특징(MFCC)입니다. |
| **Conformer** | 전역 문맥을 잡는 Transformer 어텐션과 국소 음향 패턴을 잡는 합성곱(Convolution)을 결합한 현대 음성 인식(ASR) 표준 백본입니다. |
| **RNN-T (Transducer)** | 입력 음성 프레임과 출력 텍스트 토큰의 길이가 달라도 정렬을 자동으로 학습해 실시간 스트리밍 음성 인식을 가능하게 하는 모델 구조입니다. |
| **RVQ / FSQ (오디오 코덱 양자화)** | 연속 오디오 잠재 벡터를 이산 토큰 시퀀스로 바꿔 오디오 LM이 처리할 수 있게 만드는 양자화기입니다. RVQ는 잔차를 여러 코드북으로 다단계 양자화하고, FSQ는 코드북 없이 유한 스칼라 격자로 단순화합니다. |

---

## 2. SynOP 오디오 파이프라인 구성 요소

```text
[원시 PCM 파형 (16kHz / 24kHz)]
        │
        ├──▶ audio.stft / audio.istft / audio.mfcc  (순수 Rust 스펙트럼 전처리)
        ├──▶ audio.MuLawCodec                        (8-bit μ-law 파형 압축·복원)
        │
        ▼
  모델 백본 선택
  ├── ASR 경로: audio.ConformerBlock → audio.RnntTransducerModel
  ├── 코덱 LM 경로: audio.ResidualVectorQuantizer / audio.FsqQuantizer → Audio LM
  └── 멀티모달 경로: nn.AudioVisualSyncBlock (영상 프레임과 시간축 정렬)
```

---

## 3. 실전 코드 예제

### STFT → ISTFT 복원 및 MFCC 특징 추출

```python
import math
from synop import audio

# 1. 16kHz 샘플링, 440Hz 사인파 테스트 신호 생성
sample_rate = 16000.0
waveform = [math.sin(2.0 * math.pi * 440.0 * i / sample_rate) for i in range(1024)]

# 2. STFT 변환 후 ISTFT로 파형 복원
n_frames, n_bins, real, imag = audio.stft(
    waveform,
    n_fft=256,
    hop_length=64,
    window="hann",
)
recon = audio.istft(real, imag, n_frames, n_fft=256, hop_length=64, window="hann")

# 3. ASR 입력용 13차원 MFCC 추출
mfcc_feats, mfcc_frames = audio.mfcc(
    waveform,
    sample_rate=sample_rate,
    n_fft=256,
    hop_length=128,
    n_mels=24,
    n_mfcc=13,
)

print(f"stft=({n_frames}, {n_bins}), recon_len={len(recon)}, mfcc_frames={mfcc_frames}")
print(f"mfcc_feats_len={len(mfcc_feats)}")
```

### 음성 인식 · 코덱 LM 조립 흐름

1. **전처리 일관성 유지**: 학습과 모바일/엣지 추론이 동일한 순수 Rust `audio.stft`·`audio.mfcc` 구현을 공유하므로, Python `librosa`와 C++ 추론 서버 간의 부동소수점 전처리 불일치를 방지합니다.
2. **스트리밍 ASR**: `audio.ConformerBlock`을 쌓아 음향 인코더를 구성하고 `audio.RnntTransducerModel`로 실시간 디코딩합니다.
3. **오디오 LM 증류**: 코덱 토큰을 예측하는 음성 언어 모델은 [OPD · DMD · sCM 증류 파이프라인](rl-distillation-opd-dmd.html)의 `rl.AudioLmOpdTrainer`와 연결해 소형화할 수 있습니다.

---

## 4. 자주 만나는 함정과 체크리스트

- **샘플레이트 불일치**: 16kHz로 학습한 Conformer에 44.1kHz 또는 48kHz 마이크 입력을 그대로 넣으면 주파수 축이 왜곡되어 인식률이 급락합니다. `audio.mfcc` 호출 전 목표 `sample_rate`로 리샘플링합니다.
- **ISTFT 완벽 복원 조건(COLA)**: `n_fft=256`, `hop_length=64`, `window="hann"`처럼 창 함수 중첩 합(Constant Overlap-Add) 조건을 만족하는 `hop_length`를 써야 복원 파형에 주기적 진폭 리플이 생기지 않습니다.
- **무음(0.0) 구간 로그 안정성**: 완전 무음 프레임에서 로그 Mel 에너지를 계산할 때 `log(0)`으로 `-inf`가 생기지 않도록 바닥값(epsilon) 클램핑이 적용되어 있는지 확인합니다.
- **RVQ 코드북 붕괴**: 일부 코드북 항목만 반복 선택되면 음질이 급격히 떨어집니다. 코드북 사용률(perplexity)이 낮다면 코드북 학습이 필요 없는 `audio.FsqQuantizer`로 전환하는 편이 안정적입니다.

---

## 관련 문서

- [멀티모달 및 도메인 특화 아키텍처](../../concepts/multimodal-and-domain-architectures.html)
- [OPD · DMD · sCM 증류 파이프라인](rl-distillation-opd-dmd.html)
- [NaN/Inf 안전성 실험실](../basics/05-nan-inf-safety-lab.html)
- [Android / iOS 온디바이스 통합](../platforms/android.html)
