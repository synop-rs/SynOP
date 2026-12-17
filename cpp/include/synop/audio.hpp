#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_audio.h"
#include "synop/tensor.hpp"

namespace synop::audio {

enum class WindowKind : uint32_t {
    Hann = SYNOP_AUDIO_WINDOW_HANN,
    Hamming = SYNOP_AUDIO_WINDOW_HAMMING,
    Blackman = SYNOP_AUDIO_WINDOW_BLACKMAN,
    Rectangular = SYNOP_AUDIO_WINDOW_RECTANGULAR,
};

enum class MelScaleKind : uint32_t {
    Htk = SYNOP_AUDIO_MEL_HTK,
    Slaney = SYNOP_AUDIO_MEL_SLANEY,
};

enum class DbScaleKind : uint32_t {
    Power = SYNOP_AUDIO_DB_POWER,
    Magnitude = SYNOP_AUDIO_DB_MAGNITUDE,
};

enum class StftPadMode : uint32_t {
    Reflect = SYNOP_AUDIO_STFT_PAD_REFLECT,
    ConstantZero = SYNOP_AUDIO_STFT_PAD_CONSTANT_ZERO,
};

[[nodiscard]] inline SynopAudioStftConfig make_stft_config(
    uint32_t n_fft = 400,
    uint32_t hop_length = 160,
    WindowKind window = WindowKind::Hann,
    bool center = true,
    StftPadMode pad_mode = StftPadMode::Reflect,
    bool normalized = false
) noexcept {
    SynopAudioStftConfig cfg{};
    cfg.n_fft = n_fft;
    cfg.hop_length = hop_length;
    cfg.window_kind = static_cast<uint32_t>(window);
    cfg.pad_mode = static_cast<uint32_t>(pad_mode);
    cfg.center = center ? 1 : 0;
    cfg.normalized = normalized ? 1 : 0;
    return cfg;
}

struct ComplexSpec {
    uint32_t num_frames{0};
    uint32_t num_bins{0};
    std::vector<double> real;
    std::vector<double> imag;
};

struct MfccResult {
    uint32_t num_frames{0};
    std::vector<float> data;
};

struct RnntLossResult {
    float loss{0.0f};
    Tensor grad;
};

struct RvqResult {
    Tensor quantized;
    uint32_t num_quantizers{0};
    uint32_t num_tokens{0};
    std::vector<uint32_t> codes_flat;
    float commitment_loss{0.0f};
};

struct FsqResult {
    Tensor quantized;
    std::vector<uint32_t> codes;
};

// ============================================================================
// 1. Spectral & Waveform DSP Free Functions
// ============================================================================

[[nodiscard]] inline Expected<ComplexSpec> stft(
    std::span<const float> signal,
    uint32_t n_fft,
    uint32_t hop_length,
    WindowKind window = WindowKind::Hann
) {
    size_t needed = 0;
    uint32_t nf = 0;
    uint32_t nb = 0;
    SynopStatus st = synop_audio_stft(
        signal.data(),
        signal.size(),
        n_fft,
        hop_length,
        static_cast<uint32_t>(window),
        nullptr,
        nullptr,
        0,
        &needed,
        &nf,
        &nb
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    ComplexSpec out{nf, nb, std::vector<double>(needed, 0.0), std::vector<double>(needed, 0.0)};
    if (needed > 0) {
        st = synop_audio_stft(
            signal.data(),
            signal.size(),
            n_fft,
            hop_length,
            static_cast<uint32_t>(window),
            out.real.data(),
            out.imag.data(),
            needed,
            &needed,
            &out.num_frames,
            &out.num_bins
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.real.resize(needed);
        out.imag.resize(needed);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> istft(
    std::span<const double> real,
    std::span<const double> imag,
    uint32_t num_frames,
    uint32_t n_fft,
    uint32_t hop_length,
    WindowKind window = WindowKind::Hann
) {
    if (real.size() != imag.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "real and imag length mismatch");
    }
    size_t needed = 0;
    SynopStatus st = synop_audio_istft(
        real.data(),
        imag.data(),
        real.size(),
        num_frames,
        n_fft,
        hop_length,
        static_cast<uint32_t>(window),
        nullptr,
        0,
        &needed
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<float> out(needed, 0.0f);
    if (needed > 0) {
        st = synop_audio_istft(
            real.data(),
            imag.data(),
            real.size(),
            num_frames,
            n_fft,
            hop_length,
            static_cast<uint32_t>(window),
            out.data(),
            out.size(),
            &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(needed);
    }
    return out;
}

[[nodiscard]] inline Expected<ComplexSpec> stft_ex(
    std::span<const float> signal,
    const SynopAudioStftConfig& cfg
) {
    size_t needed = 0;
    uint32_t nf = 0;
    uint32_t nb = 0;
    SynopStatus st = synop_audio_stft_ex(
        signal.data(), signal.size(), &cfg, nullptr, nullptr, 0, &needed, &nf, &nb
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    ComplexSpec out{nf, nb, std::vector<double>(needed, 0.0), std::vector<double>(needed, 0.0)};
    if (needed > 0) {
        st = synop_audio_stft_ex(
            signal.data(),
            signal.size(),
            &cfg,
            out.real.data(),
            out.imag.data(),
            needed,
            &needed,
            &out.num_frames,
            &out.num_bins
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.real.resize(needed);
        out.imag.resize(needed);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> istft_ex(
    std::span<const double> real,
    std::span<const double> imag,
    uint32_t num_frames,
    const SynopAudioStftConfig& cfg,
    std::optional<uint32_t> orig_len = std::nullopt
) {
    if (real.size() != imag.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "real and imag length mismatch");
    }
    size_t needed = 0;
    SynopStatus st = synop_audio_istft_ex(
        real.data(),
        imag.data(),
        real.size(),
        num_frames,
        &cfg,
        orig_len.has_value(),
        orig_len.value_or(0),
        nullptr,
        0,
        &needed
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<float> out(needed, 0.0f);
    if (needed > 0) {
        st = synop_audio_istft_ex(
            real.data(),
            imag.data(),
            real.size(),
            num_frames,
            &cfg,
            orig_len.has_value(),
            orig_len.value_or(0),
            out.data(),
            out.size(),
            &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(needed);
    }
    return out;
}

[[nodiscard]] inline Expected<ComplexSpec> stft_batch(
    std::span<const float> signals,
    uint32_t batch,
    uint32_t sig_len,
    const SynopAudioStftConfig& cfg
) {
    size_t needed = 0;
    uint32_t nf = 0;
    uint32_t nb = 0;
    SynopStatus st = synop_audio_stft_batch(
        signals.data(), signals.size(), batch, sig_len, &cfg, nullptr, nullptr, 0, &needed, &nf, &nb
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    ComplexSpec out{nf, nb, std::vector<double>(needed, 0.0), std::vector<double>(needed, 0.0)};
    if (needed > 0) {
        st = synop_audio_stft_batch(
            signals.data(),
            signals.size(),
            batch,
            sig_len,
            &cfg,
            out.real.data(),
            out.imag.data(),
            needed,
            &needed,
            &out.num_frames,
            &out.num_bins
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.real.resize(needed);
        out.imag.resize(needed);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> istft_batch(
    std::span<const double> real,
    std::span<const double> imag,
    uint32_t batch,
    uint32_t n_frames,
    const SynopAudioStftConfig& cfg,
    std::optional<uint32_t> orig_len = std::nullopt
) {
    if (real.size() != imag.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "real and imag length mismatch");
    }
    size_t needed = 0;
    SynopStatus st = synop_audio_istft_batch(
        real.data(),
        imag.data(),
        real.size(),
        batch,
        n_frames,
        &cfg,
        orig_len.has_value(),
        orig_len.value_or(0),
        nullptr,
        0,
        &needed
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<float> out(needed, 0.0f);
    if (needed > 0) {
        st = synop_audio_istft_batch(
            real.data(),
            imag.data(),
            real.size(),
            batch,
            n_frames,
            &cfg,
            orig_len.has_value(),
            orig_len.value_or(0),
            out.data(),
            out.size(),
            &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(needed);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> mel_filterbank_ex(
    float sample_rate,
    uint32_t n_fft,
    uint32_t n_mels,
    float f_min = 0.0f,
    float f_max = 0.0f,
    MelScaleKind scale = MelScaleKind::Htk,
    bool slaney_norm = false
) {
    const size_t expected = static_cast<size_t>(n_mels) * (static_cast<size_t>(n_fft) / 2 + 1);
    std::vector<float> out(expected, 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_audio_mel_filterbank_ex(
        sample_rate,
        n_fft,
        n_mels,
        f_min,
        f_max,
        static_cast<uint32_t>(scale),
        slaney_norm,
        out.data(),
        out.size(),
        &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> mel_filterbank_matrix(
    double sample_rate,
    uint32_t n_fft,
    uint32_t n_mels,
    double f_min = 0.0,
    double f_max = 0.0
) {
    const double eff_fmax = f_max > 0.0 ? f_max : (sample_rate * 0.5);
    const size_t expected = static_cast<size_t>(n_mels) * (static_cast<size_t>(n_fft) / 2 + 1);
    std::vector<float> out(expected, 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_audio_mel_filterbank_matrix(
        sample_rate, n_fft, n_mels, f_min, eff_fmax, out.data(), out.size(), &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<Tensor> log_mel_spectrogram(
    std::span<const float> signal,
    double sample_rate = 16000.0,
    uint32_t n_fft = 400,
    uint32_t hop_length = 160,
    uint32_t n_mels = 80,
    float eps = 1e-10f
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_audio_log_mel_spectrogram(
        signal.data(), signal.size(), sample_rate, n_fft, hop_length, n_mels, eps, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<std::vector<float>> amplitude_to_db(
    std::span<const float> data,
    DbScaleKind kind = DbScaleKind::Power,
    float amin = 1e-10f,
    std::optional<float> top_db = std::nullopt
) {
    std::vector<float> out(data.size(), 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_audio_amplitude_to_db(
        data.data(),
        data.size(),
        static_cast<uint32_t>(kind),
        amin,
        top_db.has_value(),
        top_db.value_or(0.0f),
        out.data(),
        out.size(),
        &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> dct_ii_matrix(
    uint32_t n_mfcc,
    uint32_t n_mels
) {
    std::vector<float> out(static_cast<size_t>(n_mfcc) * static_cast<size_t>(n_mels), 0.0f);
    size_t written = 0;
    const SynopStatus st =
        synop_audio_dct_ii_matrix(n_mfcc, n_mels, out.data(), out.size(), &written);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<MfccResult> mfcc(
    std::span<const float> signal,
    float sample_rate = 16000.0f,
    uint32_t n_fft = 400,
    uint32_t hop_length = 160,
    uint32_t n_mels = 40,
    uint32_t n_mfcc = 13,
    float f_min = 0.0f,
    float f_max = 0.0f,
    MelScaleKind scale = MelScaleKind::Slaney,
    std::optional<float> top_db = 80.0f
) {
    size_t needed = 0;
    uint32_t nf = 0;
    SynopStatus st = synop_audio_mfcc(
        signal.data(),
        signal.size(),
        sample_rate,
        n_fft,
        hop_length,
        n_mels,
        n_mfcc,
        f_min,
        f_max,
        static_cast<uint32_t>(scale),
        top_db.has_value(),
        top_db.value_or(0.0f),
        nullptr,
        0,
        &needed,
        &nf
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    MfccResult out{nf, std::vector<float>(needed, 0.0f)};
    if (needed > 0) {
        st = synop_audio_mfcc(
            signal.data(),
            signal.size(),
            sample_rate,
            n_fft,
            hop_length,
            n_mels,
            n_mfcc,
            f_min,
            f_max,
            static_cast<uint32_t>(scale),
            top_db.has_value(),
            top_db.value_or(0.0f),
            out.data.data(),
            out.data.size(),
            &needed,
            &out.num_frames
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.data.resize(needed);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> compute_deltas(
    std::span<const float> feats,
    uint32_t n_frames,
    uint32_t feat_dim,
    uint32_t win_length = 5
) {
    std::vector<float> out(feats.size(), 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_audio_compute_deltas(
        feats.data(), feats.size(), n_frames, feat_dim, win_length, out.data(), out.size(), &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> griffin_lim(
    std::span<const float> magnitude,
    uint32_t n_frames,
    uint32_t n_fft,
    uint32_t hop_length,
    uint32_t n_iter = 32,
    float momentum = 0.99f,
    uint64_t seed = 42
) {
    const size_t est_len = n_frames > 0
        ? static_cast<size_t>(n_frames - 1) * static_cast<size_t>(hop_length) +
              static_cast<size_t>(n_fft)
        : 0;
    std::vector<float> out(est_len, 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_audio_griffin_lim(
        magnitude.data(),
        magnitude.size(),
        n_frames,
        n_fft,
        hop_length,
        n_iter,
        momentum,
        seed,
        out.data(),
        out.size(),
        &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> resample_sinc(
    std::span<const float> signal,
    uint32_t orig_freq,
    uint32_t new_freq,
    uint32_t lowpass_filter_width = 6,
    float rolloff = 0.99f,
    float kaiser_beta = 14.769656f
) {
    size_t needed = 0;
    SynopStatus st = synop_audio_resample_sinc(
        signal.data(),
        signal.size(),
        orig_freq,
        new_freq,
        lowpass_filter_width,
        rolloff,
        kaiser_beta,
        nullptr,
        0,
        &needed
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<float> out(needed, 0.0f);
    if (needed > 0) {
        st = synop_audio_resample_sinc(
            signal.data(),
            signal.size(),
            orig_freq,
            new_freq,
            lowpass_filter_width,
            rolloff,
            kaiser_beta,
            out.data(),
            out.size(),
            &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(needed);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> preemphasis(
    std::span<const float> signal,
    float coeff = 0.97f
) {
    std::vector<float> out(signal.size(), 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_audio_preemphasis(
        signal.data(), signal.size(), coeff, out.data(), out.size(), &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<std::vector<uint32_t>> mu_law_encode(
    std::span<const float> signal,
    uint32_t quantization_channels = 256
) {
    std::vector<uint32_t> out(signal.size(), 0);
    size_t written = 0;
    const SynopStatus st = synop_audio_mu_law_encode(
        signal.data(), signal.size(), quantization_channels, out.data(), out.size(), &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> mu_law_decode(
    std::span<const uint32_t> codes,
    uint32_t quantization_channels = 256
) {
    std::vector<float> out(codes.size(), 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_audio_mu_law_decode(
        codes.data(), codes.size(), quantization_channels, out.data(), out.size(), &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> spec_augment(
    std::span<const float> spec,
    uint32_t n_frames,
    uint32_t n_bins,
    uint32_t freq_mask_param,
    uint32_t num_freq_masks,
    uint32_t time_mask_param,
    uint32_t num_time_masks,
    float mask_value = 0.0f,
    uint64_t seed = 42
) {
    std::vector<float> out(spec.size(), 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_audio_spec_augment(
        spec.data(),
        spec.size(),
        n_frames,
        n_bins,
        freq_mask_param,
        num_freq_masks,
        time_mask_param,
        num_time_masks,
        mask_value,
        seed,
        out.data(),
        out.size(),
        &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> spec_augment_batch(
    std::span<const float> specs,
    uint32_t batch,
    uint32_t n_frames,
    uint32_t n_bins,
    uint32_t freq_mask_param,
    uint32_t num_freq_masks,
    uint32_t time_mask_param,
    uint32_t num_time_masks,
    float mask_value = 0.0f,
    uint64_t seed = 42,
    uint32_t time_warp_w = 0
) {
    std::vector<float> out(specs.size(), 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_audio_spec_augment_batch(
        specs.data(),
        specs.size(),
        batch,
        n_frames,
        n_bins,
        time_warp_w,
        freq_mask_param,
        num_freq_masks,
        time_mask_param,
        num_time_masks,
        mask_value,
        seed,
        out.data(),
        out.size(),
        &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> cmvn_normalize(
    std::span<const float> feats,
    uint32_t batch,
    uint32_t n_frames,
    uint32_t feat_dim,
    bool norm_var = true,
    float eps = 1e-5f
) {
    std::vector<float> out(feats.size(), 0.0f);
    size_t written = 0;
    const SynopStatus st = synop_audio_cmvn_normalize(
        feats.data(), feats.size(), batch, n_frames, feat_dim, norm_var, eps, out.data(), out.size(), &written
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(written);
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> pitch_shift_waveform(
    std::span<const float> signal,
    uint32_t sample_rate,
    float n_steps,
    const SynopAudioStftConfig& cfg = make_stft_config(512, 128)
) {
    size_t needed = 0;
    SynopStatus st = synop_audio_pitch_shift_waveform(
        signal.data(), signal.size(), sample_rate, n_steps, &cfg, nullptr, 0, &needed
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<float> out(needed, 0.0f);
    if (needed > 0) {
        st = synop_audio_pitch_shift_waveform(
            signal.data(), signal.size(), sample_rate, n_steps, &cfg, out.data(), out.size(), &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(needed);
    }
    return out;
}

[[nodiscard]] inline Expected<ComplexSpec> time_stretch_complex(
    std::span<const double> real,
    std::span<const double> imag,
    uint32_t n_frames,
    uint32_t n_bins,
    uint32_t hop_length,
    float rate
) {
    if (real.size() != imag.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "real and imag length mismatch");
    }
    size_t needed = 0;
    uint32_t out_nf = 0;
    SynopStatus st = synop_audio_time_stretch_complex(
        real.data(),
        imag.data(),
        real.size(),
        n_frames,
        n_bins,
        hop_length,
        rate,
        nullptr,
        nullptr,
        0,
        &needed,
        &out_nf
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    ComplexSpec out{out_nf, n_bins, std::vector<double>(needed, 0.0), std::vector<double>(needed, 0.0)};
    if (needed > 0) {
        st = synop_audio_time_stretch_complex(
            real.data(),
            imag.data(),
            real.size(),
            n_frames,
            n_bins,
            hop_length,
            rate,
            out.real.data(),
            out.imag.data(),
            needed,
            &needed,
            &out.num_frames
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.real.resize(needed);
        out.imag.resize(needed);
    }
    return out;
}

[[nodiscard]] inline Expected<RnntLossResult> rnnt_loss_fwd_bwd(
    const Tensor& logits,
    std::span<const int32_t> targets,
    std::span<const int32_t> logit_lens,
    std::span<const int32_t> target_lens,
    int32_t blank_id = 0
) noexcept {
    if (logit_lens.size() != target_lens.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "logit_lens and target_lens size mismatch");
    }
    float loss = 0.0f;
    SynopTensorHandle* grad = nullptr;
    const SynopStatus st = synop_audio_rnnt_loss_fwd_bwd(
        logits.raw_handle(),
        targets.data(),
        targets.size(),
        logit_lens.data(),
        logit_lens.size(),
        target_lens.data(),
        blank_id,
        &loss,
        &grad
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return RnntLossResult{loss, Tensor(grad)};
}

// ============================================================================
// 2. Acoustic Frontends & Transforms (10 × 8B Move-Only RAII Handles)
// ============================================================================

class LogMelFrontend {
public:
    LogMelFrontend() noexcept : handle_(nullptr) {}
    explicit LogMelFrontend(SynopAudioLogMelFrontendHandle* raw) noexcept : handle_(raw) {}
    LogMelFrontend(LogMelFrontend&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    LogMelFrontend& operator=(LogMelFrontend&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    LogMelFrontend(const LogMelFrontend&) = delete;
    LogMelFrontend& operator=(const LogMelFrontend&) = delete;
    ~LogMelFrontend() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_log_mel_frontend_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioLogMelFrontendHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioLogMelFrontendHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<LogMelFrontend> create(
        double sample_rate = 16000.0,
        uint32_t n_fft = 400,
        uint32_t hop_length = 160,
        uint32_t n_mels = 80,
        float eps = 1e-10f
    ) noexcept {
        SynopAudioLogMelFrontendHandle* raw = nullptr;
        const SynopStatus st = synop_audio_log_mel_frontend_new(
            sample_rate, n_fft, hop_length, n_mels, eps, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return LogMelFrontend(raw);
    }

    [[nodiscard]] static Expected<LogMelFrontend> whisper_default() noexcept {
        SynopAudioLogMelFrontendHandle* raw = nullptr;
        const SynopStatus st = synop_audio_log_mel_frontend_whisper_default(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return LogMelFrontend(raw);
    }

    [[nodiscard]] Expected<Tensor> extract(std::span<const float> pcm) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_audio_log_mel_frontend_extract(handle_, pcm.data(), pcm.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopAudioLogMelFrontendHandle* handle_;
};
static_assert(sizeof(LogMelFrontend) == sizeof(void*), "LogMelFrontend must be 8-byte RAII handle");

class MfccFrontend {
public:
    MfccFrontend() noexcept : handle_(nullptr) {}
    explicit MfccFrontend(SynopAudioMfccFrontendHandle* raw) noexcept : handle_(raw) {}
    MfccFrontend(MfccFrontend&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    MfccFrontend& operator=(MfccFrontend&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    MfccFrontend(const MfccFrontend&) = delete;
    MfccFrontend& operator=(const MfccFrontend&) = delete;
    ~MfccFrontend() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_mfcc_frontend_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioMfccFrontendHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioMfccFrontendHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<MfccFrontend> speech_16k() noexcept {
        SynopAudioMfccFrontendHandle* raw = nullptr;
        const SynopStatus st = synop_audio_mfcc_frontend_speech_16k(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return MfccFrontend(raw);
    }

    [[nodiscard]] Expected<uint32_t> out_dim() const noexcept {
        uint32_t d = 0;
        const SynopStatus st = synop_audio_mfcc_frontend_out_dim(handle_, &d);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return d;
    }

    [[nodiscard]] Expected<Tensor> extract(std::span<const float> waveform) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_audio_mfcc_frontend_extract(handle_, waveform.data(), waveform.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopAudioMfccFrontendHandle* handle_;
};
static_assert(sizeof(MfccFrontend) == sizeof(void*), "MfccFrontend must be 8-byte RAII handle");

class SpectrogramController {
public:
    SpectrogramController() noexcept : handle_(nullptr) {}
    explicit SpectrogramController(SynopAudioSpectrogramControllerHandle* raw) noexcept
        : handle_(raw) {}
    SpectrogramController(SpectrogramController&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    SpectrogramController& operator=(SpectrogramController&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    SpectrogramController(const SpectrogramController&) = delete;
    SpectrogramController& operator=(const SpectrogramController&) = delete;
    ~SpectrogramController() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_spectrogram_controller_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioSpectrogramControllerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioSpectrogramControllerHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<SpectrogramController> create(
        const SynopAudioStftConfig& cfg = make_stft_config(),
        float power = 2.0f
    ) noexcept {
        SynopAudioSpectrogramControllerHandle* raw = nullptr;
        const SynopStatus st = synop_audio_spectrogram_controller_new(&cfg, power, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SpectrogramController(raw);
    }

    [[nodiscard]] Expected<Tensor> spectrogram_batch(
        std::span<const float> waveforms,
        uint32_t batch,
        uint32_t sig_len
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_audio_spectrogram_controller_batch(
            handle_, waveforms.data(), waveforms.size(), batch, sig_len, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopAudioSpectrogramControllerHandle* handle_;
};
static_assert(
    sizeof(SpectrogramController) == sizeof(void*),
    "SpectrogramController must be 8-byte RAII handle"
);

class SpecAugmentTransform {
public:
    SpecAugmentTransform() noexcept : handle_(nullptr) {}
    explicit SpecAugmentTransform(SynopAudioSpecAugmentTransformHandle* raw) noexcept
        : handle_(raw) {}
    SpecAugmentTransform(SpecAugmentTransform&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    SpecAugmentTransform& operator=(SpecAugmentTransform&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    SpecAugmentTransform(const SpecAugmentTransform&) = delete;
    SpecAugmentTransform& operator=(const SpecAugmentTransform&) = delete;
    ~SpecAugmentTransform() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_spec_augment_transform_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioSpecAugmentTransformHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioSpecAugmentTransformHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<SpecAugmentTransform> create(
        uint32_t freq_mask_param = 15,
        uint32_t num_freq_masks = 2,
        uint32_t time_mask_param = 25,
        uint32_t num_time_masks = 2,
        float mask_value = 0.0f
    ) noexcept {
        SynopAudioSpecAugmentTransformHandle* raw = nullptr;
        const SynopStatus st = synop_audio_spec_augment_transform_new(
            freq_mask_param, num_freq_masks, time_mask_param, num_time_masks, mask_value, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SpecAugmentTransform(raw);
    }

    [[nodiscard]] Expected<Tensor> apply(const Tensor& spec, uint64_t seed = 42) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_audio_spec_augment_transform_apply(handle_, spec.raw_handle(), seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopAudioSpecAugmentTransformHandle* handle_;
};
static_assert(
    sizeof(SpecAugmentTransform) == sizeof(void*),
    "SpecAugmentTransform must be 8-byte RAII handle"
);

class GriffinLimVocoder {
public:
    GriffinLimVocoder() noexcept : handle_(nullptr) {}
    explicit GriffinLimVocoder(SynopAudioGriffinLimVocoderHandle* raw) noexcept : handle_(raw) {}
    GriffinLimVocoder(GriffinLimVocoder&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    GriffinLimVocoder& operator=(GriffinLimVocoder&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    GriffinLimVocoder(const GriffinLimVocoder&) = delete;
    GriffinLimVocoder& operator=(const GriffinLimVocoder&) = delete;
    ~GriffinLimVocoder() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_griffin_lim_vocoder_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioGriffinLimVocoderHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioGriffinLimVocoderHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<GriffinLimVocoder> create(
        uint32_t n_fft = 400,
        uint32_t hop_length = 160,
        uint32_t n_iter = 32,
        float momentum = 0.99f
    ) noexcept {
        SynopAudioGriffinLimVocoderHandle* raw = nullptr;
        const SynopStatus st =
            synop_audio_griffin_lim_vocoder_new(n_fft, hop_length, n_iter, momentum, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GriffinLimVocoder(raw);
    }

    [[nodiscard]] Expected<std::vector<float>> synthesize(
        std::span<const float> magnitude,
        uint32_t n_frames,
        uint64_t seed = 42
    ) const {
        size_t needed = 0;
        SynopStatus st = synop_audio_griffin_lim_vocoder_synthesize(
            handle_, magnitude.data(), magnitude.size(), n_frames, seed, nullptr, 0, &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<float> out(needed, 0.0f);
        if (needed > 0) {
            st = synop_audio_griffin_lim_vocoder_synthesize(
                handle_,
                magnitude.data(),
                magnitude.size(),
                n_frames,
                seed,
                out.data(),
                out.size(),
                &needed
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            out.resize(needed);
        }
        return out;
    }

private:
    SynopAudioGriffinLimVocoderHandle* handle_;
};
static_assert(
    sizeof(GriffinLimVocoder) == sizeof(void*),
    "GriffinLimVocoder must be 8-byte RAII handle"
);

class SincResampler {
public:
    SincResampler() noexcept : handle_(nullptr) {}
    explicit SincResampler(SynopAudioSincResamplerHandle* raw) noexcept : handle_(raw) {}
    SincResampler(SincResampler&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    SincResampler& operator=(SincResampler&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    SincResampler(const SincResampler&) = delete;
    SincResampler& operator=(const SincResampler&) = delete;
    ~SincResampler() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_sinc_resampler_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioSincResamplerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioSincResamplerHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<SincResampler> create(
        uint32_t orig_freq,
        uint32_t new_freq
    ) noexcept {
        SynopAudioSincResamplerHandle* raw = nullptr;
        const SynopStatus st = synop_audio_sinc_resampler_new(orig_freq, new_freq, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SincResampler(raw);
    }

    [[nodiscard]] Expected<std::vector<float>> resample(std::span<const float> signal) const {
        size_t needed = 0;
        SynopStatus st = synop_audio_sinc_resampler_resample(
            handle_, signal.data(), signal.size(), nullptr, 0, &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<float> out(needed, 0.0f);
        if (needed > 0) {
            st = synop_audio_sinc_resampler_resample(
                handle_, signal.data(), signal.size(), out.data(), out.size(), &needed
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            out.resize(needed);
        }
        return out;
    }

private:
    SynopAudioSincResamplerHandle* handle_;
};
static_assert(sizeof(SincResampler) == sizeof(void*), "SincResampler must be 8-byte RAII handle");

class MuLawCodec {
public:
    MuLawCodec() noexcept : handle_(nullptr) {}
    explicit MuLawCodec(SynopAudioMuLawCodecHandle* raw) noexcept : handle_(raw) {}
    MuLawCodec(MuLawCodec&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    MuLawCodec& operator=(MuLawCodec&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    MuLawCodec(const MuLawCodec&) = delete;
    MuLawCodec& operator=(const MuLawCodec&) = delete;
    ~MuLawCodec() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_mu_law_codec_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioMuLawCodecHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioMuLawCodecHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<MuLawCodec> create(uint32_t quantization_channels = 256) noexcept {
        SynopAudioMuLawCodecHandle* raw = nullptr;
        const SynopStatus st = synop_audio_mu_law_codec_new(quantization_channels, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return MuLawCodec(raw);
    }

    [[nodiscard]] Expected<std::vector<uint32_t>> encode(std::span<const float> signal) const {
        std::vector<uint32_t> out(signal.size(), 0);
        size_t written = 0;
        const SynopStatus st = synop_audio_mu_law_codec_encode(
            handle_, signal.data(), signal.size(), out.data(), out.size(), &written
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(written);
        return out;
    }

    [[nodiscard]] Expected<std::vector<float>> decode(std::span<const uint32_t> codes) const {
        std::vector<float> out(codes.size(), 0.0f);
        size_t written = 0;
        const SynopStatus st = synop_audio_mu_law_codec_decode(
            handle_, codes.data(), codes.size(), out.data(), out.size(), &written
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(written);
        return out;
    }

private:
    SynopAudioMuLawCodecHandle* handle_;
};
static_assert(sizeof(MuLawCodec) == sizeof(void*), "MuLawCodec must be 8-byte RAII handle");

class CmvnTransform {
public:
    CmvnTransform() noexcept : handle_(nullptr) {}
    explicit CmvnTransform(SynopAudioCmvnTransformHandle* raw) noexcept : handle_(raw) {}
    CmvnTransform(CmvnTransform&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    CmvnTransform& operator=(CmvnTransform&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    CmvnTransform(const CmvnTransform&) = delete;
    CmvnTransform& operator=(const CmvnTransform&) = delete;
    ~CmvnTransform() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_cmvn_transform_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioCmvnTransformHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioCmvnTransformHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<CmvnTransform> create(
        bool norm_var = true,
        float eps = 1e-5f
    ) noexcept {
        SynopAudioCmvnTransformHandle* raw = nullptr;
        const SynopStatus st = synop_audio_cmvn_transform_new(norm_var, eps, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return CmvnTransform(raw);
    }

    [[nodiscard]] Expected<Tensor> apply(const Tensor& feats) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_audio_cmvn_transform_apply(handle_, feats.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopAudioCmvnTransformHandle* handle_;
};
static_assert(sizeof(CmvnTransform) == sizeof(void*), "CmvnTransform must be 8-byte RAII handle");

class PitchShiftTransform {
public:
    PitchShiftTransform() noexcept : handle_(nullptr) {}
    explicit PitchShiftTransform(SynopAudioPitchShiftTransformHandle* raw) noexcept : handle_(raw) {}
    PitchShiftTransform(PitchShiftTransform&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    PitchShiftTransform& operator=(PitchShiftTransform&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    PitchShiftTransform(const PitchShiftTransform&) = delete;
    PitchShiftTransform& operator=(const PitchShiftTransform&) = delete;
    ~PitchShiftTransform() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_pitch_shift_transform_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioPitchShiftTransformHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioPitchShiftTransformHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<PitchShiftTransform> create(
        uint32_t sample_rate = 16000,
        const SynopAudioStftConfig& cfg = make_stft_config(512, 128)
    ) noexcept {
        SynopAudioPitchShiftTransformHandle* raw = nullptr;
        const SynopStatus st = synop_audio_pitch_shift_transform_new(sample_rate, &cfg, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PitchShiftTransform(raw);
    }

    [[nodiscard]] Expected<std::vector<float>> shift(
        std::span<const float> waveform,
        float n_steps
    ) const {
        size_t needed = 0;
        SynopStatus st = synop_audio_pitch_shift_transform_shift(
            handle_, waveform.data(), waveform.size(), n_steps, nullptr, 0, &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<float> out(needed, 0.0f);
        if (needed > 0) {
            st = synop_audio_pitch_shift_transform_shift(
                handle_, waveform.data(), waveform.size(), n_steps, out.data(), out.size(), &needed
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            out.resize(needed);
        }
        return out;
    }

private:
    SynopAudioPitchShiftTransformHandle* handle_;
};
static_assert(
    sizeof(PitchShiftTransform) == sizeof(void*),
    "PitchShiftTransform must be 8-byte RAII handle"
);

class TimeStretchTransform {
public:
    TimeStretchTransform() noexcept : handle_(nullptr) {}
    explicit TimeStretchTransform(SynopAudioTimeStretchTransformHandle* raw) noexcept
        : handle_(raw) {}
    TimeStretchTransform(TimeStretchTransform&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    TimeStretchTransform& operator=(TimeStretchTransform&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    TimeStretchTransform(const TimeStretchTransform&) = delete;
    TimeStretchTransform& operator=(const TimeStretchTransform&) = delete;
    ~TimeStretchTransform() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_time_stretch_transform_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioTimeStretchTransformHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioTimeStretchTransformHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<TimeStretchTransform> create(uint32_t hop_length = 128) noexcept {
        SynopAudioTimeStretchTransformHandle* raw = nullptr;
        const SynopStatus st = synop_audio_time_stretch_transform_new(hop_length, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TimeStretchTransform(raw);
    }

    [[nodiscard]] Expected<ComplexSpec> stretch(
        std::span<const double> real,
        std::span<const double> imag,
        uint32_t n_frames,
        uint32_t n_bins,
        float rate
    ) const {
        if (real.size() != imag.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "real and imag length mismatch");
        }
        size_t needed = 0;
        uint32_t out_nf = 0;
        SynopStatus st = synop_audio_time_stretch_transform_stretch(
            handle_,
            real.data(),
            imag.data(),
            real.size(),
            n_frames,
            n_bins,
            rate,
            nullptr,
            nullptr,
            0,
            &needed,
            &out_nf
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        ComplexSpec out{
            out_nf, n_bins, std::vector<double>(needed, 0.0), std::vector<double>(needed, 0.0)
        };
        if (needed > 0) {
            st = synop_audio_time_stretch_transform_stretch(
                handle_,
                real.data(),
                imag.data(),
                real.size(),
                n_frames,
                n_bins,
                rate,
                out.real.data(),
                out.imag.data(),
                needed,
                &needed,
                &out.num_frames
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            out.real.resize(needed);
            out.imag.resize(needed);
        }
        return out;
    }

private:
    SynopAudioTimeStretchTransformHandle* handle_;
};
static_assert(
    sizeof(TimeStretchTransform) == sizeof(void*),
    "TimeStretchTransform must be 8-byte RAII handle"
);

// ============================================================================
// 3. Speech & Audio Codec Models (4 × 8B Move-Only RAII Handles)
// ============================================================================

class ConformerBlock {
public:
    ConformerBlock() noexcept : handle_(nullptr) {}
    explicit ConformerBlock(SynopAudioConformerBlockHandle* raw) noexcept : handle_(raw) {}
    ConformerBlock(ConformerBlock&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ConformerBlock& operator=(ConformerBlock&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    ConformerBlock(const ConformerBlock&) = delete;
    ConformerBlock& operator=(const ConformerBlock&) = delete;
    ~ConformerBlock() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_conformer_block_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioConformerBlockHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioConformerBlockHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ConformerBlock> create(
        uint32_t d_model,
        uint32_t num_heads,
        uint32_t ffn_hidden,
        uint32_t conv_kernel = 7,
        uint64_t seed = 42
    ) noexcept {
        SynopAudioConformerBlockHandle* raw = nullptr;
        const SynopStatus st = synop_audio_conformer_block_new(
            d_model, num_heads, ffn_hidden, conv_kernel, seed, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ConformerBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_audio_conformer_block_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopAudioConformerBlockHandle* handle_;
};
static_assert(sizeof(ConformerBlock) == sizeof(void*), "ConformerBlock must be 8-byte RAII handle");

class RnntTransducerModel {
public:
    RnntTransducerModel() noexcept : handle_(nullptr) {}
    explicit RnntTransducerModel(SynopAudioRnntModelHandle* raw) noexcept : handle_(raw) {}
    RnntTransducerModel(RnntTransducerModel&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    RnntTransducerModel& operator=(RnntTransducerModel&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    RnntTransducerModel(const RnntTransducerModel&) = delete;
    RnntTransducerModel& operator=(const RnntTransducerModel&) = delete;
    ~RnntTransducerModel() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_rnnt_model_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioRnntModelHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioRnntModelHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<RnntTransducerModel> create(
        uint32_t d_model,
        uint32_t joint_dim,
        uint32_t vocab_size,
        uint32_t blank_id = 0,
        uint64_t seed = 42
    ) noexcept {
        SynopAudioRnntModelHandle* raw = nullptr;
        const SynopStatus st =
            synop_audio_rnnt_model_new(d_model, joint_dim, vocab_size, blank_id, seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return RnntTransducerModel(raw);
    }

    [[nodiscard]] Expected<Tensor> forward_joint(
        const Tensor& enc_frames,
        std::span<const uint32_t> pred_tokens,
        uint32_t batch,
        uint32_t u_len
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_audio_rnnt_model_forward_joint(
            handle_,
            enc_frames.raw_handle(),
            pred_tokens.data(),
            pred_tokens.size(),
            batch,
            u_len,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<std::vector<uint32_t>> greedy_decode(
        const Tensor& enc_frames,
        uint32_t max_symbols_per_step = 4
    ) const {
        size_t needed = 0;
        SynopStatus st = synop_audio_rnnt_model_greedy_decode(
            handle_, enc_frames.raw_handle(), max_symbols_per_step, nullptr, 0, &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<uint32_t> out(needed, 0);
        if (needed > 0) {
            st = synop_audio_rnnt_model_greedy_decode(
                handle_,
                enc_frames.raw_handle(),
                max_symbols_per_step,
                out.data(),
                out.size(),
                &needed
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            out.resize(needed);
        }
        return out;
    }

private:
    SynopAudioRnntModelHandle* handle_;
};
static_assert(
    sizeof(RnntTransducerModel) == sizeof(void*),
    "RnntTransducerModel must be 8-byte RAII handle"
);

class ResidualVectorQuantizer {
public:
    ResidualVectorQuantizer() noexcept : handle_(nullptr) {}
    explicit ResidualVectorQuantizer(SynopAudioRvqHandle* raw) noexcept : handle_(raw) {}
    ResidualVectorQuantizer(ResidualVectorQuantizer&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ResidualVectorQuantizer& operator=(ResidualVectorQuantizer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    ResidualVectorQuantizer(const ResidualVectorQuantizer&) = delete;
    ResidualVectorQuantizer& operator=(const ResidualVectorQuantizer&) = delete;
    ~ResidualVectorQuantizer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_rvq_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioRvqHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioRvqHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<ResidualVectorQuantizer> create(
        uint32_t num_quantizers,
        uint32_t codebook_size,
        uint32_t dim,
        float ema_decay = 0.99f,
        uint64_t seed = 42
    ) noexcept {
        SynopAudioRvqHandle* raw = nullptr;
        const SynopStatus st =
            synop_audio_rvq_new(num_quantizers, codebook_size, dim, ema_decay, seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ResidualVectorQuantizer(raw);
    }

    [[nodiscard]] Expected<uint32_t> num_quantizers() const noexcept {
        uint32_t nq = 0;
        const SynopStatus st = synop_audio_rvq_num_quantizers(handle_, &nq);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return nq;
    }

    [[nodiscard]] Expected<RvqResult> quantize(const Tensor& x, bool update_ema = false) {
        auto shape = x.shape();
        if (!shape) {
            return shape.error();
        }
        auto nq_res = num_quantizers();
        if (!nq_res) {
            return nq_res.error();
        }
        const size_t n_tokens =
            (!shape.value().empty() && shape.value()[0] > 0) ? static_cast<size_t>(shape.value()[0]) : 0;
        std::vector<uint32_t> codes(static_cast<size_t>(nq_res.value()) * n_tokens, 0);
        SynopTensorHandle* q_raw = nullptr;
        uint32_t out_nq = 0;
        uint32_t out_nt = 0;
        float loss = 0.0f;
        const SynopStatus st = synop_audio_rvq_quantize(
            handle_,
            x.raw_handle(),
            update_ema,
            &q_raw,
            codes.data(),
            codes.size(),
            &out_nq,
            &out_nt,
            &loss
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        codes.resize(static_cast<size_t>(out_nq) * static_cast<size_t>(out_nt));
        return RvqResult{Tensor(q_raw), out_nq, out_nt, std::move(codes), loss};
    }

    [[nodiscard]] Expected<Tensor> decode_codes(
        std::span<const uint32_t> codes_flat,
        uint32_t num_quantizers_arg,
        uint32_t num_tokens
    ) const noexcept {
        if (codes_flat.size() !=
            static_cast<size_t>(num_quantizers_arg) * static_cast<size_t>(num_tokens)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "codes_flat length mismatch");
        }
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_audio_rvq_decode_codes(
            handle_, codes_flat.data(), num_quantizers_arg, num_tokens, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopAudioRvqHandle* handle_;
};
static_assert(
    sizeof(ResidualVectorQuantizer) == sizeof(void*),
    "ResidualVectorQuantizer must be 8-byte RAII handle"
);

class FsqQuantizer {
public:
    FsqQuantizer() noexcept : handle_(nullptr) {}
    explicit FsqQuantizer(SynopAudioFsqHandle* raw) noexcept : handle_(raw) {}
    FsqQuantizer(FsqQuantizer&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    FsqQuantizer& operator=(FsqQuantizer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    FsqQuantizer(const FsqQuantizer&) = delete;
    FsqQuantizer& operator=(const FsqQuantizer&) = delete;
    ~FsqQuantizer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_audio_fsq_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioFsqHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioFsqHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<FsqQuantizer> create(std::span<const uint32_t> levels) noexcept {
        SynopAudioFsqHandle* raw = nullptr;
        const SynopStatus st = synop_audio_fsq_new(levels.data(), levels.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return FsqQuantizer(raw);
    }

    [[nodiscard]] Expected<size_t> codebook_size() const noexcept {
        size_t sz = 0;
        const SynopStatus st = synop_audio_fsq_codebook_size(handle_, &sz);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return sz;
    }

    [[nodiscard]] Expected<FsqResult> quantize(const Tensor& z) const {
        auto shape = z.shape();
        if (!shape) {
            return shape.error();
        }
        const size_t n_tokens =
            (!shape.value().empty() && shape.value()[0] > 0) ? static_cast<size_t>(shape.value()[0]) : 0;
        std::vector<uint32_t> codes(n_tokens, 0);
        SynopTensorHandle* q_raw = nullptr;
        size_t written = 0;
        const SynopStatus st = synop_audio_fsq_quantize(
            handle_, z.raw_handle(), &q_raw, codes.data(), codes.size(), &written
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        codes.resize(written);
        return FsqResult{Tensor(q_raw), std::move(codes)};
    }

    [[nodiscard]] Expected<Tensor> decode_codes(std::span<const uint32_t> codes) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_audio_fsq_decode_codes(handle_, codes.data(), codes.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopAudioFsqHandle* handle_;
};
static_assert(sizeof(FsqQuantizer) == sizeof(void*), "FsqQuantizer must be 8-byte RAII handle");

// ============================================================================
// 4. Full 42-Symbol Audio Catalog
// ============================================================================

[[nodiscard]] inline Expected<SynopAudioCatalog> catalog() noexcept {
    SynopAudioCatalog cat{};
    const SynopStatus st = synop_audio_catalog(&cat);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cat;
}

} // namespace synop::audio
