//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 3 Audio Ecosystem
//! (`synop-audio`, 42/42 `pub use` parity).
//!
//! Exposes all 24 spectral & waveform DSP kernels (`stft`, `istft`, `stft_ex`, `istft_ex`,
//! `stft_batch`, `istft_batch`, `mel_filterbank_ex`, `mel_filterbank_matrix`,
//! `log_mel_spectrogram`, `amplitude_to_db`, `dct_ii_matrix`, `mfcc`, `compute_deltas`,
//! `griffin_lim`, `resample_sinc`, `preemphasis`, `mu_law_encode`, `mu_law_decode`,
//! `spec_augment`, `spec_augment_batch`, `cmvn_normalize`, `pitch_shift_waveform`,
//! `time_stretch_complex`, `rnnt_loss_fwd_bwd`), all 10 acoustic frontends/transforms,
//! and all 4 speech/codec neural models (`ConformerBlock`, `RnntTransducerModel`,
//! `ResidualVectorQuantizer`, `FsqQuantizer`).

mod types;
mod dsp;
mod frontends;
mod models_catalog;

pub use self::types::{
    SYNOP_AUDIO_DB_MAGNITUDE, SYNOP_AUDIO_DB_POWER, SYNOP_AUDIO_MEL_HTK, SYNOP_AUDIO_MEL_SLANEY,
    SYNOP_AUDIO_STFT_PAD_CONSTANT_ZERO, SYNOP_AUDIO_STFT_PAD_REFLECT, SYNOP_AUDIO_WINDOW_BLACKMAN,
    SYNOP_AUDIO_WINDOW_HAMMING, SYNOP_AUDIO_WINDOW_HANN, SYNOP_AUDIO_WINDOW_RECTANGULAR,
    SynopAudioCatalog, SynopAudioCmvnTransformHandle, SynopAudioConformerBlockHandle,
    SynopAudioFsqHandle, SynopAudioGriffinLimVocoderHandle, SynopAudioLogMelFrontendHandle,
    SynopAudioMfccFrontendHandle, SynopAudioMuLawCodecHandle, SynopAudioPitchShiftTransformHandle,
    SynopAudioRnntModelHandle, SynopAudioRvqHandle, SynopAudioSincResamplerHandle,
    SynopAudioSpecAugmentTransformHandle, SynopAudioSpectrogramControllerHandle,
    SynopAudioStftConfig, SynopAudioTimeStretchTransformHandle,
};
pub use self::dsp::{
    synop_audio_amplitude_to_db, synop_audio_cmvn_normalize, synop_audio_compute_deltas,
    synop_audio_dct_ii_matrix, synop_audio_griffin_lim, synop_audio_istft, synop_audio_istft_batch,
    synop_audio_istft_ex, synop_audio_log_mel_spectrogram, synop_audio_mel_filterbank_ex,
    synop_audio_mel_filterbank_matrix, synop_audio_mfcc, synop_audio_mu_law_decode,
    synop_audio_mu_law_encode, synop_audio_pitch_shift_waveform, synop_audio_preemphasis,
    synop_audio_resample_sinc, synop_audio_rnnt_loss_fwd_bwd, synop_audio_spec_augment,
    synop_audio_spec_augment_batch, synop_audio_stft, synop_audio_stft_batch, synop_audio_stft_ex,
    synop_audio_time_stretch_complex,
};
pub use self::frontends::{
    synop_audio_cmvn_transform_apply, synop_audio_cmvn_transform_free,
    synop_audio_cmvn_transform_new, synop_audio_griffin_lim_vocoder_free,
    synop_audio_griffin_lim_vocoder_new, synop_audio_griffin_lim_vocoder_synthesize,
    synop_audio_log_mel_frontend_extract, synop_audio_log_mel_frontend_free,
    synop_audio_log_mel_frontend_new, synop_audio_log_mel_frontend_whisper_default,
    synop_audio_mfcc_frontend_extract, synop_audio_mfcc_frontend_free,
    synop_audio_mfcc_frontend_out_dim, synop_audio_mfcc_frontend_speech_16k,
    synop_audio_mu_law_codec_decode, synop_audio_mu_law_codec_encode,
    synop_audio_mu_law_codec_free, synop_audio_mu_law_codec_new,
    synop_audio_pitch_shift_transform_free, synop_audio_pitch_shift_transform_new,
    synop_audio_pitch_shift_transform_shift, synop_audio_sinc_resampler_free,
    synop_audio_sinc_resampler_new, synop_audio_sinc_resampler_resample,
    synop_audio_spec_augment_transform_apply, synop_audio_spec_augment_transform_free,
    synop_audio_spec_augment_transform_new, synop_audio_spectrogram_controller_batch,
    synop_audio_spectrogram_controller_free, synop_audio_spectrogram_controller_new,
    synop_audio_time_stretch_transform_free, synop_audio_time_stretch_transform_new,
    synop_audio_time_stretch_transform_stretch,
};
pub use self::models_catalog::{
    synop_audio_catalog, synop_audio_conformer_block_forward, synop_audio_conformer_block_free,
    synop_audio_conformer_block_new, synop_audio_fsq_codebook_size, synop_audio_fsq_decode_codes,
    synop_audio_fsq_free, synop_audio_fsq_new, synop_audio_fsq_quantize,
    synop_audio_rnnt_model_forward_joint, synop_audio_rnnt_model_free,
    synop_audio_rnnt_model_greedy_decode, synop_audio_rnnt_model_new, synop_audio_rvq_decode_codes,
    synop_audio_rvq_free, synop_audio_rvq_new, synop_audio_rvq_num_quantizers,
    synop_audio_rvq_quantize,
};
