//! Layer 3 (`synop-audio`) Node-API v9 bindings (100.0% `synop-audio` 42 `pub use` & Python parity):
//! - Spectral DSP: `audio_stft`, `audio_istft`, `audio_stft_ex`, `audio_istft_ex`,
//!   `audio_stft_batch`, `audio_istft_batch`, `audio_mel_filterbank`,
//!   `audio_mel_filterbank_matrix`, `audio_log_mel_spectrogram`, `audio_amplitude_to_db`,
//!   `audio_dct_ii_matrix`, `audio_mfcc`, `audio_compute_deltas`, `audio_griffin_lim`,
//!   `audio_resample_sinc`, `audio_preemphasis`, `audio_mu_law_encode`, `audio_mu_law_decode`,
//!   `audio_spec_augment`, `audio_spec_augment_batch`, `audio_cmvn_normalize`,
//!   `audio_pitch_shift_waveform`, `audio_time_stretch_complex`, `audio_rnnt_loss_fwd_bwd`
//! - Frontends & Transforms: `NativeLogMelFrontend`, `NativeMfccFrontend`,
//!   `NativeSpectrogramController`, `NativeSpecAugmentTransform`, `NativeGriffinLimVocoder`,
//!   `NativeSincResampler`, `NativeMuLawCodec`, `NativeCmvnTransform`,
//!   `NativePitchShiftTransform`, `NativeTimeStretchTransform`
//! - Speech & Audio Codec Models: `NativeConformerBlock`, `NativeRnntTransducerModel`,
//!   `NativeResidualVectorQuantizer`, `NativeFsqQuantizer`

mod dsp;
mod frontends;
mod models;

pub use dsp::{
    StftResult,
    audio_stft,
    audio_istft,
    audio_mel_filterbank,
    audio_log_mel_spectrogram,
    audio_amplitude_to_db,
    MfccResult,
    audio_mfcc,
    audio_compute_deltas,
    audio_griffin_lim,
    audio_resample_sinc,
    audio_mu_law_encode,
    audio_mu_law_decode,
    audio_stft_ex,
    audio_istft_ex,
    audio_stft_batch,
    audio_istft_batch,
    audio_mel_filterbank_matrix,
    audio_dct_ii_matrix,
    audio_preemphasis,
    audio_spec_augment,
    audio_spec_augment_batch,
    audio_cmvn_normalize,
    audio_pitch_shift_waveform,
    TimeStretchResult,
    audio_time_stretch_complex,
};
pub use frontends::{
    NativeLogMelFrontend,
    NativeMfccFrontend,
    NativeSpecAugmentTransform,
    NativeGriffinLimVocoder,
    NativeSincResampler,
    NativeMuLawCodec,
    NativeCmvnTransform,
    NativePitchShiftTransform,
    NativeTimeStretchTransform,
    NativeSpectrogramController,
};
pub use models::{
    NativeRnntLossResult,
    audio_rnnt_loss_fwd_bwd,
    NativeConformerBlock,
    NativeRnntTransducerModel,
    NativeRvqResult,
    NativeResidualVectorQuantizer,
    NativeFsqResult,
    NativeFsqQuantizer,
    AudioRuntimeCatalog,
    audio_runtime_catalog,
};
