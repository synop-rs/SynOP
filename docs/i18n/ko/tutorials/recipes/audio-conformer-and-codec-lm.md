# 오디오 전처리, Conformer ASR, 코덱 LM

`synop.audio`는 외부 C 오디오 라이브러리 없이 순수 Rust로 STFT/ISTFT, Mel/MFCC, Mu-Law 코덱, Warp-RNNT, Conformer, RVQ/FSQ 양자화기를 제공합니다.

---

## STFT → ISTFT 및 MFCC 추출

```python
import math
from synop import audio

sample_rate = 16000.0
waveform = [math.sin(2.0 * math.pi * 440.0 * i / sample_rate) for i in range(1024)]

n_frames, n_bins, real, imag = audio.stft(waveform, n_fft=256, hop_length=64, window="hann")
recon = audio.istft(real, imag, n_frames, n_fft=256, hop_length=64, window="hann")

mfcc_feats, mfcc_frames = audio.mfcc(
    waveform, sample_rate=sample_rate, n_fft=256, hop_length=128, n_mels=24, n_mfcc=13
)
print(f"stft=({n_frames}, {n_bins}), recon_len={len(recon)}, mfcc_frames={mfcc_frames}")
```

---

## 음성 인식 · 코덱 LM 계층

- `audio.ConformerBlock` / `audio.RnntTransducerModel` — 스트리밍 음성 인식(ASR)
- `audio.ResidualVectorQuantizer` / `audio.FsqQuantizer` — 음성 토큰 양자화
- `audio.MuLawCodec` — PCM 파형 압축·복원
- `nn.AudioVisualSyncBlock` — 오디오-비디오 시간축 동기화
