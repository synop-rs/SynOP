package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;

/**
 * Exact Panama FFM struct layouts and downcall {@link MethodHandle} bindings for
 * {@code cpp/include/synop/synop_c_audio.h} (2 C99 POD structs, 75 functions).
 */
public final class NativeAudio {
    private NativeAudio() {}

    // =========================================================================
    // Constants (matching synop_c_audio.h)
    // =========================================================================

    public static final int SYNOP_AUDIO_WINDOW_HANN = 0;
    public static final int SYNOP_AUDIO_WINDOW_HAMMING = 1;
    public static final int SYNOP_AUDIO_WINDOW_BLACKMAN = 2;
    public static final int SYNOP_AUDIO_WINDOW_RECTANGULAR = 3;

    public static final int SYNOP_AUDIO_MEL_HTK = 0;
    public static final int SYNOP_AUDIO_MEL_SLANEY = 1;

    public static final int SYNOP_AUDIO_DB_POWER = 0;
    public static final int SYNOP_AUDIO_DB_MAGNITUDE = 1;

    public static final int SYNOP_AUDIO_STFT_PAD_REFLECT = 0;
    public static final int SYNOP_AUDIO_STFT_PAD_CONSTANT_ZERO = 1;

    // =========================================================================
    // C99 POD Struct Layouts (2/2 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** {@code SynopAudioStftConfig}: 20 bytes, align 4. */
    public static final StructLayout AUDIO_STFT_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("n_fft"),
            ValueLayout.JAVA_INT.withName("hop_length"),
            ValueLayout.JAVA_INT.withName("window_kind"),
            ValueLayout.JAVA_INT.withName("pad_mode"),
            ValueLayout.JAVA_BYTE.withName("center"),
            ValueLayout.JAVA_BYTE.withName("normalized"),
            MemoryLayout.paddingLayout(2)
    );

    public static final VarHandle VH_STFT_N_FFT =
            AUDIO_STFT_CONFIG_LAYOUT.varHandle(PathElement.groupElement("n_fft"));
    public static final VarHandle VH_STFT_HOP_LENGTH =
            AUDIO_STFT_CONFIG_LAYOUT.varHandle(PathElement.groupElement("hop_length"));
    public static final VarHandle VH_STFT_WINDOW_KIND =
            AUDIO_STFT_CONFIG_LAYOUT.varHandle(PathElement.groupElement("window_kind"));
    public static final VarHandle VH_STFT_PAD_MODE =
            AUDIO_STFT_CONFIG_LAYOUT.varHandle(PathElement.groupElement("pad_mode"));
    public static final VarHandle VH_STFT_CENTER =
            AUDIO_STFT_CONFIG_LAYOUT.varHandle(PathElement.groupElement("center"));
    public static final VarHandle VH_STFT_NORMALIZED =
            AUDIO_STFT_CONFIG_LAYOUT.varHandle(PathElement.groupElement("normalized"));

    /** {@code SynopAudioCatalog}: 72 bytes, align 4. */
    public static final StructLayout AUDIO_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count"),
            ValueLayout.JAVA_INT.withName("dsp_fn_count"),
            ValueLayout.JAVA_INT.withName("frontend_count"),
            ValueLayout.JAVA_INT.withName("model_count"),
            ValueLayout.JAVA_INT.withName("cmvn_transform_bytes"),
            ValueLayout.JAVA_INT.withName("griffin_lim_vocoder_bytes"),
            ValueLayout.JAVA_INT.withName("log_mel_frontend_bytes"),
            ValueLayout.JAVA_INT.withName("mfcc_frontend_bytes"),
            ValueLayout.JAVA_INT.withName("mu_law_codec_bytes"),
            ValueLayout.JAVA_INT.withName("pitch_shift_transform_bytes"),
            ValueLayout.JAVA_INT.withName("sinc_resampler_bytes"),
            ValueLayout.JAVA_INT.withName("spec_augment_transform_bytes"),
            ValueLayout.JAVA_INT.withName("spectrogram_controller_bytes"),
            ValueLayout.JAVA_INT.withName("time_stretch_transform_bytes"),
            ValueLayout.JAVA_INT.withName("conformer_block_bytes"),
            ValueLayout.JAVA_INT.withName("fsq_quantizer_bytes"),
            ValueLayout.JAVA_INT.withName("rvq_bytes"),
            ValueLayout.JAVA_INT.withName("rnnt_model_bytes")
    );

    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));
    public static final VarHandle VH_CAT_DSP_FN_COUNT =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("dsp_fn_count"));
    public static final VarHandle VH_CAT_FRONTEND_COUNT =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("frontend_count"));
    public static final VarHandle VH_CAT_MODEL_COUNT =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("model_count"));
    public static final VarHandle VH_CAT_CMVN_TRANSFORM_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("cmvn_transform_bytes"));
    public static final VarHandle VH_CAT_GRIFFIN_LIM_VOCODER_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("griffin_lim_vocoder_bytes"));
    public static final VarHandle VH_CAT_LOG_MEL_FRONTEND_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("log_mel_frontend_bytes"));
    public static final VarHandle VH_CAT_MFCC_FRONTEND_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("mfcc_frontend_bytes"));
    public static final VarHandle VH_CAT_MU_LAW_CODEC_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("mu_law_codec_bytes"));
    public static final VarHandle VH_CAT_PITCH_SHIFT_TRANSFORM_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pitch_shift_transform_bytes"));
    public static final VarHandle VH_CAT_SINC_RESAMPLER_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("sinc_resampler_bytes"));
    public static final VarHandle VH_CAT_SPEC_AUGMENT_TRANSFORM_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("spec_augment_transform_bytes"));
    public static final VarHandle VH_CAT_SPECTROGRAM_CONTROLLER_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("spectrogram_controller_bytes"));
    public static final VarHandle VH_CAT_TIME_STRETCH_TRANSFORM_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("time_stretch_transform_bytes"));
    public static final VarHandle VH_CAT_CONFORMER_BLOCK_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("conformer_block_bytes"));
    public static final VarHandle VH_CAT_FSQ_QUANTIZER_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("fsq_quantizer_bytes"));
    public static final VarHandle VH_CAT_RVQ_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("rvq_bytes"));
    public static final VarHandle VH_CAT_RNNT_MODEL_BYTES =
            AUDIO_CATALOG_LAYOUT.varHandle(PathElement.groupElement("rnnt_model_bytes"));

    // =========================================================================
    // 1. Spectral & Waveform DSP (24 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_AUDIO_STFT = SynopNativeLib.downcall(
            "synop_audio_stft",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_ISTFT = SynopNativeLib.downcall(
            "synop_audio_istft",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_STFT_EX = SynopNativeLib.downcall(
            "synop_audio_stft_ex",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_ISTFT_EX = SynopNativeLib.downcall(
            "synop_audio_istft_ex",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_STFT_BATCH = SynopNativeLib.downcall(
            "synop_audio_stft_batch",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_ISTFT_BATCH = SynopNativeLib.downcall(
            "synop_audio_istft_batch",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MEL_FILTERBANK_EX = SynopNativeLib.downcall(
            "synop_audio_mel_filterbank_ex",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MEL_FILTERBANK_MATRIX = SynopNativeLib.downcall(
            "synop_audio_mel_filterbank_matrix",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_LOG_MEL_SPECTROGRAM = SynopNativeLib.downcall(
            "synop_audio_log_mel_spectrogram",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_AMPLITUDE_TO_DB = SynopNativeLib.downcall(
            "synop_audio_amplitude_to_db",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_DCT_II_MATRIX = SynopNativeLib.downcall(
            "synop_audio_dct_ii_matrix",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MFCC = SynopNativeLib.downcall(
            "synop_audio_mfcc",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_COMPUTE_DELTAS = SynopNativeLib.downcall(
            "synop_audio_compute_deltas",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_GRIFFIN_LIM = SynopNativeLib.downcall(
            "synop_audio_griffin_lim",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_RESAMPLE_SINC = SynopNativeLib.downcall(
            "synop_audio_resample_sinc",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_PREEMPHASIS = SynopNativeLib.downcall(
            "synop_audio_preemphasis",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MU_LAW_ENCODE = SynopNativeLib.downcall(
            "synop_audio_mu_law_encode",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MU_LAW_DECODE = SynopNativeLib.downcall(
            "synop_audio_mu_law_decode",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_SPEC_AUGMENT = SynopNativeLib.downcall(
            "synop_audio_spec_augment",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_SPEC_AUGMENT_BATCH = SynopNativeLib.downcall(
            "synop_audio_spec_augment_batch",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_CMVN_NORMALIZE = SynopNativeLib.downcall(
            "synop_audio_cmvn_normalize",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_PITCH_SHIFT_WAVEFORM = SynopNativeLib.downcall(
            "synop_audio_pitch_shift_waveform",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_TIME_STRETCH_COMPLEX = SynopNativeLib.downcall(
            "synop_audio_time_stretch_complex",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_RNNT_LOSS_FWD_BWD = SynopNativeLib.downcall(
            "synop_audio_rnnt_loss_fwd_bwd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 2. Acoustic Frontends & Transforms (10 handles, 33 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_AUDIO_LOG_MEL_FRONTEND_NEW = SynopNativeLib.downcall(
            "synop_audio_log_mel_frontend_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_LOG_MEL_FRONTEND_WHISPER_DEFAULT = SynopNativeLib.downcall(
            "synop_audio_log_mel_frontend_whisper_default",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_LOG_MEL_FRONTEND_FREE = SynopNativeLib.downcall(
            "synop_audio_log_mel_frontend_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_LOG_MEL_FRONTEND_EXTRACT = SynopNativeLib.downcall(
            "synop_audio_log_mel_frontend_extract",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MFCC_FRONTEND_SPEECH_16K = SynopNativeLib.downcall(
            "synop_audio_mfcc_frontend_speech_16k",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MFCC_FRONTEND_FREE = SynopNativeLib.downcall(
            "synop_audio_mfcc_frontend_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MFCC_FRONTEND_OUT_DIM = SynopNativeLib.downcall(
            "synop_audio_mfcc_frontend_out_dim",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MFCC_FRONTEND_EXTRACT = SynopNativeLib.downcall(
            "synop_audio_mfcc_frontend_extract",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_SPECTROGRAM_CONTROLLER_NEW = SynopNativeLib.downcall(
            "synop_audio_spectrogram_controller_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_SPECTROGRAM_CONTROLLER_FREE = SynopNativeLib.downcall(
            "synop_audio_spectrogram_controller_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_SPECTROGRAM_CONTROLLER_BATCH = SynopNativeLib.downcall(
            "synop_audio_spectrogram_controller_batch",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_SPEC_AUGMENT_TRANSFORM_NEW = SynopNativeLib.downcall(
            "synop_audio_spec_augment_transform_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_SPEC_AUGMENT_TRANSFORM_FREE = SynopNativeLib.downcall(
            "synop_audio_spec_augment_transform_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_SPEC_AUGMENT_TRANSFORM_APPLY = SynopNativeLib.downcall(
            "synop_audio_spec_augment_transform_apply",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_GRIFFIN_LIM_VOCODER_NEW = SynopNativeLib.downcall(
            "synop_audio_griffin_lim_vocoder_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_GRIFFIN_LIM_VOCODER_FREE = SynopNativeLib.downcall(
            "synop_audio_griffin_lim_vocoder_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_GRIFFIN_LIM_VOCODER_SYNTHESIZE = SynopNativeLib.downcall(
            "synop_audio_griffin_lim_vocoder_synthesize",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_SINC_RESAMPLER_NEW = SynopNativeLib.downcall(
            "synop_audio_sinc_resampler_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_SINC_RESAMPLER_FREE = SynopNativeLib.downcall(
            "synop_audio_sinc_resampler_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_SINC_RESAMPLER_RESAMPLE = SynopNativeLib.downcall(
            "synop_audio_sinc_resampler_resample",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MU_LAW_CODEC_NEW = SynopNativeLib.downcall(
            "synop_audio_mu_law_codec_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MU_LAW_CODEC_FREE = SynopNativeLib.downcall(
            "synop_audio_mu_law_codec_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MU_LAW_CODEC_ENCODE = SynopNativeLib.downcall(
            "synop_audio_mu_law_codec_encode",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_MU_LAW_CODEC_DECODE = SynopNativeLib.downcall(
            "synop_audio_mu_law_codec_decode",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_CMVN_TRANSFORM_NEW = SynopNativeLib.downcall(
            "synop_audio_cmvn_transform_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_CMVN_TRANSFORM_FREE = SynopNativeLib.downcall(
            "synop_audio_cmvn_transform_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_CMVN_TRANSFORM_APPLY = SynopNativeLib.downcall(
            "synop_audio_cmvn_transform_apply",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_PITCH_SHIFT_TRANSFORM_NEW = SynopNativeLib.downcall(
            "synop_audio_pitch_shift_transform_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_PITCH_SHIFT_TRANSFORM_FREE = SynopNativeLib.downcall(
            "synop_audio_pitch_shift_transform_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_PITCH_SHIFT_TRANSFORM_SHIFT = SynopNativeLib.downcall(
            "synop_audio_pitch_shift_transform_shift",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_TIME_STRETCH_TRANSFORM_NEW = SynopNativeLib.downcall(
            "synop_audio_time_stretch_transform_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_TIME_STRETCH_TRANSFORM_FREE = SynopNativeLib.downcall(
            "synop_audio_time_stretch_transform_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_TIME_STRETCH_TRANSFORM_STRETCH = SynopNativeLib.downcall(
            "synop_audio_time_stretch_transform_stretch",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 3. Speech & Audio Codec Models (4 handles, 17 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_AUDIO_CONFORMER_BLOCK_NEW = SynopNativeLib.downcall(
            "synop_audio_conformer_block_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_CONFORMER_BLOCK_FREE = SynopNativeLib.downcall(
            "synop_audio_conformer_block_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_CONFORMER_BLOCK_FORWARD = SynopNativeLib.downcall(
            "synop_audio_conformer_block_forward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_RNNT_MODEL_NEW = SynopNativeLib.downcall(
            "synop_audio_rnnt_model_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_RNNT_MODEL_FREE = SynopNativeLib.downcall(
            "synop_audio_rnnt_model_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_RNNT_MODEL_FORWARD_JOINT = SynopNativeLib.downcall(
            "synop_audio_rnnt_model_forward_joint",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_RNNT_MODEL_GREEDY_DECODE = SynopNativeLib.downcall(
            "synop_audio_rnnt_model_greedy_decode",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_RVQ_NEW = SynopNativeLib.downcall(
            "synop_audio_rvq_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_RVQ_FREE = SynopNativeLib.downcall(
            "synop_audio_rvq_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_RVQ_NUM_QUANTIZERS = SynopNativeLib.downcall(
            "synop_audio_rvq_num_quantizers",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_RVQ_QUANTIZE = SynopNativeLib.downcall(
            "synop_audio_rvq_quantize",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_RVQ_DECODE_CODES = SynopNativeLib.downcall(
            "synop_audio_rvq_decode_codes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_FSQ_NEW = SynopNativeLib.downcall(
            "synop_audio_fsq_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_FSQ_FREE = SynopNativeLib.downcall(
            "synop_audio_fsq_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_FSQ_CODEBOOK_SIZE = SynopNativeLib.downcall(
            "synop_audio_fsq_codebook_size",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_FSQ_QUANTIZE = SynopNativeLib.downcall(
            "synop_audio_fsq_quantize",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUDIO_FSQ_DECODE_CODES = SynopNativeLib.downcall(
            "synop_audio_fsq_decode_codes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 4. Full 42-Symbol Audio Catalog (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_AUDIO_CATALOG = SynopNativeLib.downcall(
            "synop_audio_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
}
