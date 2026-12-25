"""SynOP Layer 3 (`synop-audio`): Spectral DSP, Frontends & Speech/Codec Models."""

from synop._core import audio as _audio

stft = _audio.stft
istft = _audio.istft
stft_ex = _audio.stft_ex
istft_ex = _audio.istft_ex
mel_filterbank = _audio.mel_filterbank
log_mel_spectrogram = _audio.log_mel_spectrogram
amplitude_to_db = _audio.amplitude_to_db
dct_ii_matrix = _audio.dct_ii_matrix
mfcc = _audio.mfcc
compute_deltas = _audio.compute_deltas
griffin_lim = _audio.griffin_lim
resample_sinc = _audio.resample_sinc
preemphasis = _audio.preemphasis
mu_law_encode = _audio.mu_law_encode
mu_law_decode = _audio.mu_law_decode
spec_augment = _audio.spec_augment
cmvn_normalize = _audio.cmvn_normalize
pitch_shift_waveform = _audio.pitch_shift_waveform
time_stretch_complex = _audio.time_stretch_complex
rnnt_loss_fwd_bwd = _audio.rnnt_loss_fwd_bwd
mel_filterbank_matrix = _audio.mel_filterbank_matrix
stft_batch = _audio.stft_batch
istft_batch = _audio.istft_batch
spec_augment_batch = _audio.spec_augment_batch
LogMelFrontend = _audio.LogMelFrontend
MfccFrontend = _audio.MfccFrontend
SpectrogramController = _audio.SpectrogramController
SpecAugmentTransform = _audio.SpecAugmentTransform
GriffinLimVocoder = _audio.GriffinLimVocoder
SincResampler = _audio.SincResampler
MuLawCodec = _audio.MuLawCodec
CmvnTransform = _audio.CmvnTransform
PitchShiftTransform = _audio.PitchShiftTransform
TimeStretchTransform = _audio.TimeStretchTransform
ConformerBlock = _audio.ConformerBlock
RnntTransducerModel = _audio.RnntTransducerModel
ResidualVectorQuantizer = _audio.ResidualVectorQuantizer
FsqQuantizer = _audio.FsqQuantizer

__all__ = [
    "stft",
    "istft",
    "stft_ex",
    "istft_ex",
    "mel_filterbank",
    "log_mel_spectrogram",
    "amplitude_to_db",
    "dct_ii_matrix",
    "mfcc",
    "compute_deltas",
    "griffin_lim",
    "resample_sinc",
    "preemphasis",
    "mu_law_encode",
    "mu_law_decode",
    "spec_augment",
    "cmvn_normalize",
    "pitch_shift_waveform",
    "time_stretch_complex",
    "rnnt_loss_fwd_bwd",
    "mel_filterbank_matrix",
    "stft_batch",
    "istft_batch",
    "spec_augment_batch",
    "LogMelFrontend",
    "MfccFrontend",
    "SpectrogramController",
    "SpecAugmentTransform",
    "GriffinLimVocoder",
    "SincResampler",
    "MuLawCodec",
    "CmvnTransform",
    "PitchShiftTransform",
    "TimeStretchTransform",
    "ConformerBlock",
    "RnntTransducerModel",
    "ResidualVectorQuantizer",
    "FsqQuantizer",
]
