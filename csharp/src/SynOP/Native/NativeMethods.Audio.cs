using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 3 `synop-audio` POD Structs (exact C99 ABI parity with synop_c_audio.h)
    // ============================================================================

    /// <summary>Exact 20-byte C99 POD matching SynopAudioStftConfig (SYNOP_STATIC_ASSERT == 20).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopAudioStftConfigNative
    {
        public uint NFft;
        public uint HopLength;
        public uint WindowKind;
        public uint PadMode;
        public byte Center;
        public byte Normalized;
        public fixed byte Pad0[2];
    }

    /// <summary>Exact 72-byte C99 POD matching SynopAudioCatalog (SYNOP_STATIC_ASSERT == 72).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopAudioCatalogNative
    {
        public uint PubUseSymbolCount;
        public uint DspFnCount;
        public uint FrontendCount;
        public uint ModelCount;
        public uint CmvnTransformBytes;
        public uint GriffinLimVocoderBytes;
        public uint LogMelFrontendBytes;
        public uint MfccFrontendBytes;
        public uint MuLawCodecBytes;
        public uint PitchShiftTransformBytes;
        public uint SincResamplerBytes;
        public uint SpecAugmentTransformBytes;
        public uint SpectrogramControllerBytes;
        public uint TimeStretchTransformBytes;
        public uint ConformerBlockBytes;
        public uint FsqQuantizerBytes;
        public uint RvqBytes;
        public uint RnntModelBytes;
    }

    /// <summary>
    /// Layer 3 `synop-audio` P/Invoke declarations over Pure C99 `synop_c_audio.h` (`libsynop_ffi`).
    /// Covers 100.0% of all 75 symbols (24 Spectral/Waveform DSP ops, 10 Acoustic Frontends/Transforms,
    /// 4 Speech/Codec Models, and Audio Catalog) with strictly blittable signatures for Unity Mono,
    /// Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsAudio
    {
        static NativeMethodsAudio()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. Spectral & Waveform DSP (24 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_stft(
            float* signal,
            nuint sigLen,
            uint nFft,
            uint hopLength,
            uint windowKind,
            double* outReal,
            double* outImag,
            nuint cap,
            nuint* outLen,
            uint* outNumFrames,
            uint* outNumBins
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_istft(
            double* real,
            double* imag,
            nuint specLen,
            uint numFrames,
            uint nFft,
            uint hopLength,
            uint windowKind,
            float* outSignal,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_stft_ex(
            float* signal,
            nuint sigLen,
            SynopAudioStftConfigNative* cfg,
            double* outReal,
            double* outImag,
            nuint cap,
            nuint* outLen,
            uint* outNumFrames,
            uint* outNumBins
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_istft_ex(
            double* real,
            double* imag,
            nuint specLen,
            uint numFrames,
            SynopAudioStftConfigNative* cfg,
            [MarshalAs(UnmanagedType.I1)] bool hasOrigLen,
            uint origLen,
            float* outSignal,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_stft_batch(
            float* signals,
            nuint totalLen,
            uint batch,
            uint sigLen,
            SynopAudioStftConfigNative* cfg,
            double* outReal,
            double* outImag,
            nuint cap,
            nuint* outLen,
            uint* outNumFrames,
            uint* outNumBins
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_istft_batch(
            double* real,
            double* imag,
            nuint specLen,
            uint batch,
            uint nFrames,
            SynopAudioStftConfigNative* cfg,
            [MarshalAs(UnmanagedType.I1)] bool hasOrigLen,
            uint origLen,
            float* outSignals,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_mel_filterbank_ex(
            float sampleRate,
            uint nFft,
            uint nMels,
            float fMin,
            float fMax,
            uint melScale,
            [MarshalAs(UnmanagedType.I1)] bool slaneyNorm,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_mel_filterbank_matrix(
            double sampleRate,
            uint nFft,
            uint nMels,
            double fMin,
            double fMax,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_log_mel_spectrogram(
            float* signal,
            nuint sigLen,
            double sampleRate,
            uint nFft,
            uint hopLength,
            uint nMels,
            float eps,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_amplitude_to_db(
            float* data,
            nuint len,
            uint dbScale,
            float amin,
            [MarshalAs(UnmanagedType.I1)] bool hasTopDb,
            float topDb,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_dct_ii_matrix(
            uint nMfcc,
            uint nMels,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_mfcc(
            float* signal,
            nuint sigLen,
            float sampleRate,
            uint nFft,
            uint hopLength,
            uint nMels,
            uint nMfcc,
            float fMin,
            float fMax,
            uint melScale,
            [MarshalAs(UnmanagedType.I1)] bool hasTopDb,
            float topDb,
            float* outBuf,
            nuint cap,
            nuint* outLen,
            uint* outNumFrames
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_compute_deltas(
            float* feats,
            nuint len,
            uint nFrames,
            uint featDim,
            uint winLength,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_griffin_lim(
            float* magnitude,
            nuint magLen,
            uint nFrames,
            uint nFft,
            uint hopLength,
            uint nIter,
            float momentum,
            ulong seed,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_resample_sinc(
            float* signal,
            nuint sigLen,
            uint origFreq,
            uint newFreq,
            uint lowpassFilterWidth,
            float rolloff,
            float kaiserBeta,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_preemphasis(
            float* signal,
            nuint sigLen,
            float coeff,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_mu_law_encode(
            float* signal,
            nuint sigLen,
            uint quantizationChannels,
            uint* outCodes,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_mu_law_decode(
            uint* codes,
            nuint codesLen,
            uint quantizationChannels,
            float* outSignal,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_spec_augment(
            float* spec,
            nuint specLen,
            uint nFrames,
            uint nBins,
            uint freqMaskParam,
            uint numFreqMasks,
            uint timeMaskParam,
            uint numTimeMasks,
            float maskValue,
            ulong seed,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_spec_augment_batch(
            float* specs,
            nuint specsLen,
            uint batch,
            uint nFrames,
            uint nBins,
            uint timeWarpW,
            uint freqMaskParam,
            uint numFreqMasks,
            uint timeMaskParam,
            uint numTimeMasks,
            float maskValue,
            ulong seed,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_cmvn_normalize(
            float* feats,
            nuint featsLen,
            uint batch,
            uint nFrames,
            uint featDim,
            [MarshalAs(UnmanagedType.I1)] bool normVar,
            float eps,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_pitch_shift_waveform(
            float* signal,
            nuint sigLen,
            uint sampleRate,
            float nSteps,
            SynopAudioStftConfigNative* cfg,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_time_stretch_complex(
            double* real,
            double* imag,
            nuint specLen,
            uint nFrames,
            uint nBins,
            uint hopLength,
            float rate,
            double* outReal,
            double* outImag,
            nuint cap,
            nuint* outLen,
            uint* outNumFrames
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_rnnt_loss_fwd_bwd(
            IntPtr logits,
            int* targets,
            nuint targetsLen,
            int* logitLens,
            nuint batch,
            int* targetLens,
            int blankId,
            float* outLoss,
            IntPtr* outGrad
        );

        // ============================================================================
        // 2. Acoustic Frontends & Transforms (33 symbols across 10 handles)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_log_mel_frontend_new(
            double sampleRate,
            uint nFft,
            uint hopLength,
            uint nMels,
            float eps,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_log_mel_frontend_whisper_default(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_log_mel_frontend_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_log_mel_frontend_extract(
            IntPtr handle,
            float* pcm,
            nuint pcmLen,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_mfcc_frontend_speech_16k(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_mfcc_frontend_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_mfcc_frontend_out_dim(IntPtr handle, uint* outDim);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_mfcc_frontend_extract(
            IntPtr handle,
            float* waveform,
            nuint len,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_spectrogram_controller_new(
            SynopAudioStftConfigNative* cfg,
            float power,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_spectrogram_controller_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_spectrogram_controller_batch(
            IntPtr handle,
            float* waveforms,
            nuint totalLen,
            uint batch,
            uint sigLen,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_spec_augment_transform_new(
            uint freqMaskParam,
            uint numFreqMasks,
            uint timeMaskParam,
            uint numTimeMasks,
            float maskValue,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_spec_augment_transform_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_spec_augment_transform_apply(
            IntPtr handle,
            IntPtr spec,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_griffin_lim_vocoder_new(
            uint nFft,
            uint hopLength,
            uint nIter,
            float momentum,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_griffin_lim_vocoder_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_griffin_lim_vocoder_synthesize(
            IntPtr handle,
            float* magnitude,
            nuint magLen,
            uint nFrames,
            ulong seed,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_sinc_resampler_new(
            uint origFreq,
            uint newFreq,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_sinc_resampler_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_sinc_resampler_resample(
            IntPtr handle,
            float* signal,
            nuint sigLen,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_mu_law_codec_new(
            uint quantizationChannels,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_mu_law_codec_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_mu_law_codec_encode(
            IntPtr handle,
            float* signal,
            nuint sigLen,
            uint* outCodes,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_mu_law_codec_decode(
            IntPtr handle,
            uint* codes,
            nuint codesLen,
            float* outSignal,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_cmvn_transform_new(
            [MarshalAs(UnmanagedType.I1)] bool normVar,
            float eps,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_cmvn_transform_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_cmvn_transform_apply(
            IntPtr handle,
            IntPtr feats,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_pitch_shift_transform_new(
            uint sampleRate,
            SynopAudioStftConfigNative* cfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_pitch_shift_transform_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_pitch_shift_transform_shift(
            IntPtr handle,
            float* waveform,
            nuint len,
            float nSteps,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_time_stretch_transform_new(
            uint hopLength,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_time_stretch_transform_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_time_stretch_transform_stretch(
            IntPtr handle,
            double* real,
            double* imag,
            nuint specLen,
            uint nFrames,
            uint nBins,
            float rate,
            double* outReal,
            double* outImag,
            nuint cap,
            nuint* outLen,
            uint* outNumFrames
        );

        // ============================================================================
        // 3. Speech & Audio Codec Models (17 symbols across 4 handles)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_conformer_block_new(
            uint dModel,
            uint numHeads,
            uint ffnHidden,
            uint convKernel,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_conformer_block_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_conformer_block_forward(
            IntPtr handle,
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_rnnt_model_new(
            uint dModel,
            uint jointDim,
            uint vocabSize,
            uint blankId,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_rnnt_model_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_rnnt_model_forward_joint(
            IntPtr handle,
            IntPtr encFrames,
            uint* predTokens,
            nuint predTokensLen,
            uint batch,
            uint uLen,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_rnnt_model_greedy_decode(
            IntPtr handle,
            IntPtr encFrames,
            uint maxSymbolsPerStep,
            uint* outTokens,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_rvq_new(
            uint numQuantizers,
            uint codebookSize,
            uint dim,
            float emaDecay,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_rvq_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_rvq_num_quantizers(IntPtr handle, uint* outNumQuantizers);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_rvq_quantize(
            IntPtr handle,
            IntPtr x,
            [MarshalAs(UnmanagedType.I1)] bool updateEma,
            IntPtr* outQuantized,
            uint* outCodes,
            nuint codesCap,
            uint* outNumQuantizers,
            uint* outNumTokens,
            float* outCommitmentLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_rvq_decode_codes(
            IntPtr handle,
            uint* codesFlat,
            uint numQuantizers,
            uint numTokens,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_fsq_new(
            uint* levels,
            nuint numLevels,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_audio_fsq_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_fsq_codebook_size(IntPtr handle, nuint* outSize);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_fsq_quantize(
            IntPtr handle,
            IntPtr z,
            IntPtr* outQuantized,
            uint* outCodes,
            nuint codesCap,
            nuint* outCodesLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_fsq_decode_codes(
            IntPtr handle,
            uint* codes,
            nuint codesLen,
            IntPtr* outHandle
        );

        // ============================================================================
        // 4. Full 42-Symbol Audio Catalog (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_audio_catalog(SynopAudioCatalogNative* outCatalog);
    }
}
