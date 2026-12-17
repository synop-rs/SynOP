/* Pure ISO C99 ABI subheader for SynOP Layer 3 Audio Ecosystem
 * (`synop-audio`, 42/42 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `SynopTensorHandle` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_AUDIO_H_
#define SYNOP_C_AUDIO_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* WindowKind tags */
#define SYNOP_AUDIO_WINDOW_HANN        0u
#define SYNOP_AUDIO_WINDOW_HAMMING     1u
#define SYNOP_AUDIO_WINDOW_BLACKMAN    2u
#define SYNOP_AUDIO_WINDOW_RECTANGULAR 3u

/* MelScaleKind tags */
#define SYNOP_AUDIO_MEL_HTK    0u
#define SYNOP_AUDIO_MEL_SLANEY 1u

/* DbScaleKind tags */
#define SYNOP_AUDIO_DB_POWER     0u
#define SYNOP_AUDIO_DB_MAGNITUDE 1u

/* StftPadMode tags */
#define SYNOP_AUDIO_STFT_PAD_REFLECT       0u
#define SYNOP_AUDIO_STFT_PAD_CONSTANT_ZERO 1u

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopAudioLogMelFrontendHandle SynopAudioLogMelFrontendHandle;
typedef struct SynopAudioMfccFrontendHandle SynopAudioMfccFrontendHandle;
typedef struct SynopAudioSpectrogramControllerHandle SynopAudioSpectrogramControllerHandle;
typedef struct SynopAudioSpecAugmentTransformHandle SynopAudioSpecAugmentTransformHandle;
typedef struct SynopAudioGriffinLimVocoderHandle SynopAudioGriffinLimVocoderHandle;
typedef struct SynopAudioSincResamplerHandle SynopAudioSincResamplerHandle;
typedef struct SynopAudioMuLawCodecHandle SynopAudioMuLawCodecHandle;
typedef struct SynopAudioCmvnTransformHandle SynopAudioCmvnTransformHandle;
typedef struct SynopAudioPitchShiftTransformHandle SynopAudioPitchShiftTransformHandle;
typedef struct SynopAudioTimeStretchTransformHandle SynopAudioTimeStretchTransformHandle;
typedef struct SynopAudioConformerBlockHandle SynopAudioConformerBlockHandle;
typedef struct SynopAudioRnntModelHandle SynopAudioRnntModelHandle;
typedef struct SynopAudioRvqHandle SynopAudioRvqHandle;
typedef struct SynopAudioFsqHandle SynopAudioFsqHandle;

/* Fixed-layout POD structs matching `crates/synop-ffi/src/audio.rs` `#[repr(C)]` exact sizes. */

typedef struct SynopAudioStftConfig {
    uint32_t n_fft;
    uint32_t hop_length;
    uint32_t window_kind;
    uint32_t pad_mode;
    uint8_t center;
    uint8_t normalized;
    uint8_t _pad0[2];
} SynopAudioStftConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopAudioStftConfig) == 20, "SynopAudioStftConfig size");

typedef struct SynopAudioCatalog {
    uint32_t pub_use_symbol_count;
    uint32_t dsp_fn_count;
    uint32_t frontend_count;
    uint32_t model_count;
    uint32_t cmvn_transform_bytes;
    uint32_t griffin_lim_vocoder_bytes;
    uint32_t log_mel_frontend_bytes;
    uint32_t mfcc_frontend_bytes;
    uint32_t mu_law_codec_bytes;
    uint32_t pitch_shift_transform_bytes;
    uint32_t sinc_resampler_bytes;
    uint32_t spec_augment_transform_bytes;
    uint32_t spectrogram_controller_bytes;
    uint32_t time_stretch_transform_bytes;
    uint32_t conformer_block_bytes;
    uint32_t fsq_quantizer_bytes;
    uint32_t rvq_bytes;
    uint32_t rnnt_model_bytes;
} SynopAudioCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopAudioCatalog) == 72, "SynopAudioCatalog size");

/* 1. Spectral & Waveform DSP (24 functions) */
SynopStatus synop_audio_stft(
    const float* signal,
    size_t sig_len,
    uint32_t n_fft,
    uint32_t hop_length,
    uint32_t window_kind,
    double* out_real,
    double* out_imag,
    size_t cap,
    size_t* out_len,
    uint32_t* out_num_frames,
    uint32_t* out_num_bins
);
SynopStatus synop_audio_istft(
    const double* real,
    const double* imag,
    size_t spec_len,
    uint32_t num_frames,
    uint32_t n_fft,
    uint32_t hop_length,
    uint32_t window_kind,
    float* out_signal,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_stft_ex(
    const float* signal,
    size_t sig_len,
    const SynopAudioStftConfig* cfg,
    double* out_real,
    double* out_imag,
    size_t cap,
    size_t* out_len,
    uint32_t* out_num_frames,
    uint32_t* out_num_bins
);
SynopStatus synop_audio_istft_ex(
    const double* real,
    const double* imag,
    size_t spec_len,
    uint32_t num_frames,
    const SynopAudioStftConfig* cfg,
    bool has_orig_len,
    uint32_t orig_len,
    float* out_signal,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_stft_batch(
    const float* signals,
    size_t total_len,
    uint32_t batch,
    uint32_t sig_len,
    const SynopAudioStftConfig* cfg,
    double* out_real,
    double* out_imag,
    size_t cap,
    size_t* out_len,
    uint32_t* out_num_frames,
    uint32_t* out_num_bins
);
SynopStatus synop_audio_istft_batch(
    const double* real,
    const double* imag,
    size_t spec_len,
    uint32_t batch,
    uint32_t n_frames,
    const SynopAudioStftConfig* cfg,
    bool has_orig_len,
    uint32_t orig_len,
    float* out_signals,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_mel_filterbank_ex(
    float sample_rate,
    uint32_t n_fft,
    uint32_t n_mels,
    float f_min,
    float f_max,
    uint32_t mel_scale,
    bool slaney_norm,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_mel_filterbank_matrix(
    double sample_rate,
    uint32_t n_fft,
    uint32_t n_mels,
    double f_min,
    double f_max,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_log_mel_spectrogram(
    const float* signal,
    size_t sig_len,
    double sample_rate,
    uint32_t n_fft,
    uint32_t hop_length,
    uint32_t n_mels,
    float eps,
    SynopTensorHandle** out_handle
);
SynopStatus synop_audio_amplitude_to_db(
    const float* data,
    size_t len,
    uint32_t db_scale,
    float amin,
    bool has_top_db,
    float top_db,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_dct_ii_matrix(
    uint32_t n_mfcc,
    uint32_t n_mels,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_mfcc(
    const float* signal,
    size_t sig_len,
    float sample_rate,
    uint32_t n_fft,
    uint32_t hop_length,
    uint32_t n_mels,
    uint32_t n_mfcc,
    float f_min,
    float f_max,
    uint32_t mel_scale,
    bool has_top_db,
    float top_db,
    float* out_buf,
    size_t cap,
    size_t* out_len,
    uint32_t* out_num_frames
);
SynopStatus synop_audio_compute_deltas(
    const float* feats,
    size_t len,
    uint32_t n_frames,
    uint32_t feat_dim,
    uint32_t win_length,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_griffin_lim(
    const float* magnitude,
    size_t mag_len,
    uint32_t n_frames,
    uint32_t n_fft,
    uint32_t hop_length,
    uint32_t n_iter,
    float momentum,
    uint64_t seed,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_resample_sinc(
    const float* signal,
    size_t sig_len,
    uint32_t orig_freq,
    uint32_t new_freq,
    uint32_t lowpass_filter_width,
    float rolloff,
    float kaiser_beta,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_preemphasis(
    const float* signal,
    size_t sig_len,
    float coeff,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_mu_law_encode(
    const float* signal,
    size_t sig_len,
    uint32_t quantization_channels,
    uint32_t* out_codes,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_mu_law_decode(
    const uint32_t* codes,
    size_t codes_len,
    uint32_t quantization_channels,
    float* out_signal,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_spec_augment(
    const float* spec,
    size_t spec_len,
    uint32_t n_frames,
    uint32_t n_bins,
    uint32_t freq_mask_param,
    uint32_t num_freq_masks,
    uint32_t time_mask_param,
    uint32_t num_time_masks,
    float mask_value,
    uint64_t seed,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_spec_augment_batch(
    const float* specs,
    size_t specs_len,
    uint32_t batch,
    uint32_t n_frames,
    uint32_t n_bins,
    uint32_t time_warp_w,
    uint32_t freq_mask_param,
    uint32_t num_freq_masks,
    uint32_t time_mask_param,
    uint32_t num_time_masks,
    float mask_value,
    uint64_t seed,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_cmvn_normalize(
    const float* feats,
    size_t feats_len,
    uint32_t batch,
    uint32_t n_frames,
    uint32_t feat_dim,
    bool norm_var,
    float eps,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_pitch_shift_waveform(
    const float* signal,
    size_t sig_len,
    uint32_t sample_rate,
    float n_steps,
    const SynopAudioStftConfig* cfg,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_time_stretch_complex(
    const double* real,
    const double* imag,
    size_t spec_len,
    uint32_t n_frames,
    uint32_t n_bins,
    uint32_t hop_length,
    float rate,
    double* out_real,
    double* out_imag,
    size_t cap,
    size_t* out_len,
    uint32_t* out_num_frames
);
SynopStatus synop_audio_rnnt_loss_fwd_bwd(
    const SynopTensorHandle* logits,
    const int32_t* targets,
    size_t targets_len,
    const int32_t* logit_lens,
    size_t batch,
    const int32_t* target_lens,
    int32_t blank_id,
    float* out_loss,
    SynopTensorHandle** out_grad
);

/* 2. Acoustic Frontends & Transforms (10 handles) */
SynopStatus synop_audio_log_mel_frontend_new(
    double sample_rate,
    uint32_t n_fft,
    uint32_t hop_length,
    uint32_t n_mels,
    float eps,
    SynopAudioLogMelFrontendHandle** out_handle
);
SynopStatus synop_audio_log_mel_frontend_whisper_default(
    SynopAudioLogMelFrontendHandle** out_handle
);
void synop_audio_log_mel_frontend_free(SynopAudioLogMelFrontendHandle* handle);
SynopStatus synop_audio_log_mel_frontend_extract(
    const SynopAudioLogMelFrontendHandle* handle,
    const float* pcm,
    size_t pcm_len,
    SynopTensorHandle** out_handle
);

SynopStatus synop_audio_mfcc_frontend_speech_16k(
    SynopAudioMfccFrontendHandle** out_handle
);
void synop_audio_mfcc_frontend_free(SynopAudioMfccFrontendHandle* handle);
SynopStatus synop_audio_mfcc_frontend_out_dim(
    const SynopAudioMfccFrontendHandle* handle,
    uint32_t* out_dim
);
SynopStatus synop_audio_mfcc_frontend_extract(
    const SynopAudioMfccFrontendHandle* handle,
    const float* waveform,
    size_t len,
    SynopTensorHandle** out_handle
);

SynopStatus synop_audio_spectrogram_controller_new(
    const SynopAudioStftConfig* cfg,
    float power,
    SynopAudioSpectrogramControllerHandle** out_handle
);
void synop_audio_spectrogram_controller_free(SynopAudioSpectrogramControllerHandle* handle);
SynopStatus synop_audio_spectrogram_controller_batch(
    const SynopAudioSpectrogramControllerHandle* handle,
    const float* waveforms,
    size_t total_len,
    uint32_t batch,
    uint32_t sig_len,
    SynopTensorHandle** out_handle
);

SynopStatus synop_audio_spec_augment_transform_new(
    uint32_t freq_mask_param,
    uint32_t num_freq_masks,
    uint32_t time_mask_param,
    uint32_t num_time_masks,
    float mask_value,
    SynopAudioSpecAugmentTransformHandle** out_handle
);
void synop_audio_spec_augment_transform_free(SynopAudioSpecAugmentTransformHandle* handle);
SynopStatus synop_audio_spec_augment_transform_apply(
    const SynopAudioSpecAugmentTransformHandle* handle,
    const SynopTensorHandle* spec,
    uint64_t seed,
    SynopTensorHandle** out_handle
);

SynopStatus synop_audio_griffin_lim_vocoder_new(
    uint32_t n_fft,
    uint32_t hop_length,
    uint32_t n_iter,
    float momentum,
    SynopAudioGriffinLimVocoderHandle** out_handle
);
void synop_audio_griffin_lim_vocoder_free(SynopAudioGriffinLimVocoderHandle* handle);
SynopStatus synop_audio_griffin_lim_vocoder_synthesize(
    const SynopAudioGriffinLimVocoderHandle* handle,
    const float* magnitude,
    size_t mag_len,
    uint32_t n_frames,
    uint64_t seed,
    float* out_buf,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_audio_sinc_resampler_new(
    uint32_t orig_freq,
    uint32_t new_freq,
    SynopAudioSincResamplerHandle** out_handle
);
void synop_audio_sinc_resampler_free(SynopAudioSincResamplerHandle* handle);
SynopStatus synop_audio_sinc_resampler_resample(
    const SynopAudioSincResamplerHandle* handle,
    const float* signal,
    size_t sig_len,
    float* out_buf,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_audio_mu_law_codec_new(
    uint32_t quantization_channels,
    SynopAudioMuLawCodecHandle** out_handle
);
void synop_audio_mu_law_codec_free(SynopAudioMuLawCodecHandle* handle);
SynopStatus synop_audio_mu_law_codec_encode(
    const SynopAudioMuLawCodecHandle* handle,
    const float* signal,
    size_t sig_len,
    uint32_t* out_codes,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_audio_mu_law_codec_decode(
    const SynopAudioMuLawCodecHandle* handle,
    const uint32_t* codes,
    size_t codes_len,
    float* out_signal,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_audio_cmvn_transform_new(
    bool norm_var,
    float eps,
    SynopAudioCmvnTransformHandle** out_handle
);
void synop_audio_cmvn_transform_free(SynopAudioCmvnTransformHandle* handle);
SynopStatus synop_audio_cmvn_transform_apply(
    const SynopAudioCmvnTransformHandle* handle,
    const SynopTensorHandle* feats,
    SynopTensorHandle** out_handle
);

SynopStatus synop_audio_pitch_shift_transform_new(
    uint32_t sample_rate,
    const SynopAudioStftConfig* cfg,
    SynopAudioPitchShiftTransformHandle** out_handle
);
void synop_audio_pitch_shift_transform_free(SynopAudioPitchShiftTransformHandle* handle);
SynopStatus synop_audio_pitch_shift_transform_shift(
    const SynopAudioPitchShiftTransformHandle* handle,
    const float* waveform,
    size_t len,
    float n_steps,
    float* out_buf,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_audio_time_stretch_transform_new(
    uint32_t hop_length,
    SynopAudioTimeStretchTransformHandle** out_handle
);
void synop_audio_time_stretch_transform_free(SynopAudioTimeStretchTransformHandle* handle);
SynopStatus synop_audio_time_stretch_transform_stretch(
    const SynopAudioTimeStretchTransformHandle* handle,
    const double* real,
    const double* imag,
    size_t spec_len,
    uint32_t n_frames,
    uint32_t n_bins,
    float rate,
    double* out_real,
    double* out_imag,
    size_t cap,
    size_t* out_len,
    uint32_t* out_num_frames
);

/* 3. Speech & Audio Codec Models (4 handles) */
SynopStatus synop_audio_conformer_block_new(
    uint32_t d_model,
    uint32_t num_heads,
    uint32_t ffn_hidden,
    uint32_t conv_kernel,
    uint64_t seed,
    SynopAudioConformerBlockHandle** out_handle
);
void synop_audio_conformer_block_free(SynopAudioConformerBlockHandle* handle);
SynopStatus synop_audio_conformer_block_forward(
    const SynopAudioConformerBlockHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);

SynopStatus synop_audio_rnnt_model_new(
    uint32_t d_model,
    uint32_t joint_dim,
    uint32_t vocab_size,
    uint32_t blank_id,
    uint64_t seed,
    SynopAudioRnntModelHandle** out_handle
);
void synop_audio_rnnt_model_free(SynopAudioRnntModelHandle* handle);
SynopStatus synop_audio_rnnt_model_forward_joint(
    const SynopAudioRnntModelHandle* handle,
    const SynopTensorHandle* enc_frames,
    const uint32_t* pred_tokens,
    size_t pred_tokens_len,
    uint32_t batch,
    uint32_t u_len,
    SynopTensorHandle** out_handle
);
SynopStatus synop_audio_rnnt_model_greedy_decode(
    const SynopAudioRnntModelHandle* handle,
    const SynopTensorHandle* enc_frames,
    uint32_t max_symbols_per_step,
    uint32_t* out_tokens,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_audio_rvq_new(
    uint32_t num_quantizers,
    uint32_t codebook_size,
    uint32_t dim,
    float ema_decay,
    uint64_t seed,
    SynopAudioRvqHandle** out_handle
);
void synop_audio_rvq_free(SynopAudioRvqHandle* handle);
SynopStatus synop_audio_rvq_num_quantizers(
    const SynopAudioRvqHandle* handle,
    uint32_t* out_num_quantizers
);
SynopStatus synop_audio_rvq_quantize(
    SynopAudioRvqHandle* handle,
    const SynopTensorHandle* x,
    bool update_ema,
    SynopTensorHandle** out_quantized,
    uint32_t* out_codes,
    size_t codes_cap,
    uint32_t* out_num_quantizers,
    uint32_t* out_num_tokens,
    float* out_commitment_loss
);
SynopStatus synop_audio_rvq_decode_codes(
    const SynopAudioRvqHandle* handle,
    const uint32_t* codes_flat,
    uint32_t num_quantizers,
    uint32_t num_tokens,
    SynopTensorHandle** out_handle
);

SynopStatus synop_audio_fsq_new(
    const uint32_t* levels,
    size_t num_levels,
    SynopAudioFsqHandle** out_handle
);
void synop_audio_fsq_free(SynopAudioFsqHandle* handle);
SynopStatus synop_audio_fsq_codebook_size(
    const SynopAudioFsqHandle* handle,
    size_t* out_size
);
SynopStatus synop_audio_fsq_quantize(
    const SynopAudioFsqHandle* handle,
    const SynopTensorHandle* z,
    SynopTensorHandle** out_quantized,
    uint32_t* out_codes,
    size_t codes_cap,
    size_t* out_codes_len
);
SynopStatus synop_audio_fsq_decode_codes(
    const SynopAudioFsqHandle* handle,
    const uint32_t* codes,
    size_t codes_len,
    SynopTensorHandle** out_handle
);

/* 4. Full 42-Symbol Audio Catalog */
SynopStatus synop_audio_catalog(SynopAudioCatalog* out);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_AUDIO_H_ */
