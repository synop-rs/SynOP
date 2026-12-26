//! # `synop-audio`
//!
//! SynOP Audio Ecosystem (`torchaudio` equivalent, zero external crates):
//! - [`dsp`]: STFT/ISTFT, Slaney/HTK Mel filterbanks, dB, DCT-II, MFCC+Δ+ΔΔ, Griffin-Lim,
//!   Kaiser SincResample, Preemphasis, MuLaw, SpecAugment, Warp-RNNT loss
//! - [`frontend`]: `LogMelFrontend`, `MfccFrontend`, `SpecAugmentTransform`, `GriffinLimVocoder`,
//!   `SincResampler`, `MuLawCodec`
//! - [`models`]: `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer`, `FsqQuantizer`
//! - [`streaming_tdt`]: `TdtTransducerHead` (Parakeet-TDT), `ErgodicSlidingWindowEncoder`
//!   (Moonshine v2), `DelayedStreamsCodecAdapter` (Moshi / Kyutai STT)

#![forbid(unsafe_code)]

pub mod dsp;
pub mod frontend;
pub mod models;
pub mod streaming_tdt;

pub use dsp::{
    amplitude_to_db, cmvn_normalize, compute_deltas, dct_ii_matrix, griffin_lim, istft,
    istft_batch, istft_ex, log_mel_spectrogram, mel_filterbank_ex, mel_filterbank_matrix, mfcc,
    mu_law_decode, mu_law_encode, pitch_shift_waveform, preemphasis, resample_sinc,
    rnnt_loss_fwd_bwd, spec_augment, spec_augment_batch, stft, stft_batch, stft_ex,
    time_stretch_complex, DbScaleKind, MelScaleKind, StftConfig, StftPadMode,
};
pub use frontend::{
    CmvnTransform, GriffinLimVocoder, LogMelFrontend, MfccFrontend, MuLawCodec,
    PitchShiftTransform, SincResampler, SpecAugmentTransform, SpectrogramController,
    TimeStretchTransform,
};
pub use models::{ConformerBlock, FsqQuantizer, ResidualVectorQuantizer, RnntTransducerModel};
pub use streaming_tdt::{
    AlignedDuplexStreams, DelayedStreamsCodecAdapter, ErgodicEncoderState,
    ErgodicSlidingWindowEncoder, TdtTransducerHead,
};
