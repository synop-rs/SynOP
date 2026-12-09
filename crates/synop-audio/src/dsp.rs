//! Audio DSP, Spectral & Speech Alignment Kernels (`synop-audio::dsp`).

pub use synop_compute::domains::audio::{
    amplitude_to_db, cmvn_normalize, compute_deltas, dct_ii_matrix, griffin_lim, istft_batch,
    istft_ex, mel_filterbank_ex, mfcc, mu_law_decode, mu_law_encode, pitch_shift_waveform,
    preemphasis, resample_sinc, rnnt_loss_fwd_bwd, spec_augment, spec_augment_batch, stft_batch,
    stft_ex, time_stretch_complex, DbScaleKind, MelScaleKind, StftConfig, StftPadMode,
};
pub use synop_compute::special_domain_ops::{istft, log_mel_spectrogram, mel_filterbank_matrix, stft};
