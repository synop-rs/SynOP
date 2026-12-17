using System;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Audio
{
    // ============================================================================
    // Strongly-Typed Dispatch Enums (exact C99 tag parity with `synop_c_audio.h`)
    // ============================================================================

    public enum WindowKind : uint
    {
        Hann = 0u,
        Hamming = 1u,
        Blackman = 2u,
        Rectangular = 3u,
    }

    public enum MelScaleKind : uint
    {
        Htk = 0u,
        Slaney = 1u,
    }

    public enum DbScaleKind : uint
    {
        Power = 0u,
        Magnitude = 1u,
    }

    public enum StftPadMode : uint
    {
        Reflect = 0u,
        ConstantZero = 1u,
    }

    // ============================================================================
    // Managed POD Mirrors & Structured Results
    // ============================================================================

    /// <summary>Managed configuration mirroring `SynopAudioStftConfig` (20B C99 POD).</summary>
    public struct AudioStftConfig
    {
        public uint NFft;
        public uint HopLength;
        public WindowKind Window;
        public bool Center;
        public StftPadMode PadMode;
        public bool Normalized;

        public static AudioStftConfig Default => Create();

        public static AudioStftConfig Create(
            uint nFft = 400u,
            uint hopLength = 160u,
            WindowKind window = WindowKind.Hann,
            bool center = true,
            StftPadMode padMode = StftPadMode.Reflect,
            bool normalized = false)
        {
            AudioStftConfig cfg = default;
            cfg.NFft = nFft;
            cfg.HopLength = hopLength;
            cfg.Window = window;
            cfg.Center = center;
            cfg.PadMode = padMode;
            cfg.Normalized = normalized;
            return cfg;
        }

        internal SynopAudioStftConfigNative ToNative()
        {
            SynopAudioStftConfigNative raw = default;
            raw.NFft = NFft;
            raw.HopLength = HopLength;
            raw.WindowKind = (uint)Window;
            raw.PadMode = (uint)PadMode;
            raw.Center = Center ? (byte)1 : (byte)0;
            raw.Normalized = Normalized ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopAudioCatalog` (72B C99 POD).</summary>
    public readonly struct AudioCatalog
    {
        public readonly uint PubUseSymbolCount;
        public readonly uint DspFnCount;
        public readonly uint FrontendCount;
        public readonly uint ModelCount;
        public readonly uint CmvnTransformBytes;
        public readonly uint GriffinLimVocoderBytes;
        public readonly uint LogMelFrontendBytes;
        public readonly uint MfccFrontendBytes;
        public readonly uint MuLawCodecBytes;
        public readonly uint PitchShiftTransformBytes;
        public readonly uint SincResamplerBytes;
        public readonly uint SpecAugmentTransformBytes;
        public readonly uint SpectrogramControllerBytes;
        public readonly uint TimeStretchTransformBytes;
        public readonly uint ConformerBlockBytes;
        public readonly uint FsqQuantizerBytes;
        public readonly uint RvqBytes;
        public readonly uint RnntModelBytes;

        internal AudioCatalog(SynopAudioCatalogNative raw)
        {
            PubUseSymbolCount = raw.PubUseSymbolCount;
            DspFnCount = raw.DspFnCount;
            FrontendCount = raw.FrontendCount;
            ModelCount = raw.ModelCount;
            CmvnTransformBytes = raw.CmvnTransformBytes;
            GriffinLimVocoderBytes = raw.GriffinLimVocoderBytes;
            LogMelFrontendBytes = raw.LogMelFrontendBytes;
            MfccFrontendBytes = raw.MfccFrontendBytes;
            MuLawCodecBytes = raw.MuLawCodecBytes;
            PitchShiftTransformBytes = raw.PitchShiftTransformBytes;
            SincResamplerBytes = raw.SincResamplerBytes;
            SpecAugmentTransformBytes = raw.SpecAugmentTransformBytes;
            SpectrogramControllerBytes = raw.SpectrogramControllerBytes;
            TimeStretchTransformBytes = raw.TimeStretchTransformBytes;
            ConformerBlockBytes = raw.ConformerBlockBytes;
            FsqQuantizerBytes = raw.FsqQuantizerBytes;
            RvqBytes = raw.RvqBytes;
            RnntModelBytes = raw.RnntModelBytes;
        }
    }

    public readonly struct ComplexSpec
    {
        public readonly uint NumFrames;
        public readonly uint NumBins;
        public readonly double[] Real;
        public readonly double[] Imag;

        public ComplexSpec(uint numFrames, uint numBins, double[] real, double[] imag)
        {
            NumFrames = numFrames;
            NumBins = numBins;
            Real = real;
            Imag = imag;
        }
    }

    public readonly struct MfccResult
    {
        public readonly uint NumFrames;
        public readonly float[] Data;

        public MfccResult(uint numFrames, float[] data)
        {
            NumFrames = numFrames;
            Data = data;
        }
    }

    public readonly struct RnntLossResult : IDisposable
    {
        public readonly float Loss;
        public readonly Tensor Grad;

        public RnntLossResult(float loss, Tensor grad)
        {
            Loss = loss;
            Grad = grad;
        }

        public void Dispose()
        {
            Grad?.Dispose();
        }
    }

    public readonly struct RvqResult : IDisposable
    {
        public readonly Tensor Quantized;
        public readonly uint NumQuantizers;
        public readonly uint NumTokens;
        public readonly uint[] CodesFlat;
        public readonly float CommitmentLoss;

        public RvqResult(
            Tensor quantized,
            uint numQuantizers,
            uint numTokens,
            uint[] codesFlat,
            float commitmentLoss)
        {
            Quantized = quantized;
            NumQuantizers = numQuantizers;
            NumTokens = numTokens;
            CodesFlat = codesFlat;
            CommitmentLoss = commitmentLoss;
        }

        public void Dispose()
        {
            Quantized?.Dispose();
        }
    }

    public readonly struct FsqResult : IDisposable
    {
        public readonly Tensor Quantized;
        public readonly uint[] Codes;

        public FsqResult(Tensor quantized, uint[] codes)
        {
            Quantized = quantized;
            Codes = codes;
        }

        public void Dispose()
        {
            Quantized?.Dispose();
        }
    }

    // ============================================================================
    // 1. Acoustic Frontends & Transforms (10 × IDisposable Opaque Handles #1..#10)
    // ============================================================================

    public sealed class LogMelFrontend : IDisposable
    {
        private IntPtr _handle;

        internal LogMelFrontend(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~LogMelFrontend()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_log_mel_frontend_free(h);
            }
        }

        public static unsafe SynopResult<LogMelFrontend> Create(
            double sampleRate = 16000.0,
            uint nFft = 400u,
            uint hopLength = 160u,
            uint nMels = 80u,
            float eps = 1e-10f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_log_mel_frontend_new(
                sampleRate, nFft, hopLength, nMels, eps, &raw);
            return st == 0u
                ? SynopResult<LogMelFrontend>.Ok(new LogMelFrontend(raw))
                : SynopResult<LogMelFrontend>.FromLastError(st);
        }

        public static unsafe SynopResult<LogMelFrontend> WhisperDefault()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_log_mel_frontend_whisper_default(&raw);
            return st == 0u
                ? SynopResult<LogMelFrontend>.Ok(new LogMelFrontend(raw))
                : SynopResult<LogMelFrontend>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Extract(ReadOnlySpan<float> pcm)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (float* pPcm = pcm)
            {
                uint st = NativeMethodsAudio.synop_audio_log_mel_frontend_extract(
                    _handle, pPcm, (nuint)pcm.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    public sealed class MfccFrontend : IDisposable
    {
        private IntPtr _handle;

        internal MfccFrontend(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~MfccFrontend()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_mfcc_frontend_free(h);
            }
        }

        public static unsafe SynopResult<MfccFrontend> Speech16k()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_mfcc_frontend_speech_16k(&raw);
            return st == 0u
                ? SynopResult<MfccFrontend>.Ok(new MfccFrontend(raw))
                : SynopResult<MfccFrontend>.FromLastError(st);
        }

        public unsafe SynopResult<uint> OutDim()
        {
            uint dim = 0;
            uint st = NativeMethodsAudio.synop_audio_mfcc_frontend_out_dim(_handle, &dim);
            return st == 0u ? SynopResult<uint>.Ok(dim) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Extract(ReadOnlySpan<float> waveform)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (float* pWave = waveform)
            {
                uint st = NativeMethodsAudio.synop_audio_mfcc_frontend_extract(
                    _handle, pWave, (nuint)waveform.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    public sealed class SpectrogramController : IDisposable
    {
        private IntPtr _handle;

        internal SpectrogramController(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~SpectrogramController()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_spectrogram_controller_free(h);
            }
        }

        public static unsafe SynopResult<SpectrogramController> Create(
            AudioStftConfig? cfg = null,
            float power = 2.0f)
        {
            SynopAudioStftConfigNative nativeCfg = (cfg ?? AudioStftConfig.Default).ToNative();
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_spectrogram_controller_new(&nativeCfg, power, &raw);
            return st == 0u
                ? SynopResult<SpectrogramController>.Ok(new SpectrogramController(raw))
                : SynopResult<SpectrogramController>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> SpectrogramBatch(
            ReadOnlySpan<float> waveforms,
            uint batch,
            uint sigLen)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (float* pWaves = waveforms)
            {
                uint st = NativeMethodsAudio.synop_audio_spectrogram_controller_batch(
                    _handle, pWaves, (nuint)waveforms.Length, batch, sigLen, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    public sealed class SpecAugmentTransform : IDisposable
    {
        private IntPtr _handle;

        internal SpecAugmentTransform(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~SpecAugmentTransform()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_spec_augment_transform_free(h);
            }
        }

        public static unsafe SynopResult<SpecAugmentTransform> Create(
            uint freqMaskParam = 15u,
            uint numFreqMasks = 2u,
            uint timeMaskParam = 25u,
            uint numTimeMasks = 2u,
            float maskValue = 0.0f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_spec_augment_transform_new(
                freqMaskParam, numFreqMasks, timeMaskParam, numTimeMasks, maskValue, &raw);
            return st == 0u
                ? SynopResult<SpecAugmentTransform>.Ok(new SpecAugmentTransform(raw))
                : SynopResult<SpecAugmentTransform>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Apply(Tensor spec, ulong seed = 42UL)
        {
            if (spec == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "spec is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_spec_augment_transform_apply(
                _handle, spec.RawHandle, seed, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class GriffinLimVocoder : IDisposable
    {
        private IntPtr _handle;

        internal GriffinLimVocoder(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~GriffinLimVocoder()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_griffin_lim_vocoder_free(h);
            }
        }

        public static unsafe SynopResult<GriffinLimVocoder> Create(
            uint nFft = 400u,
            uint hopLength = 160u,
            uint nIter = 32u,
            float momentum = 0.99f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_griffin_lim_vocoder_new(
                nFft, hopLength, nIter, momentum, &raw);
            return st == 0u
                ? SynopResult<GriffinLimVocoder>.Ok(new GriffinLimVocoder(raw))
                : SynopResult<GriffinLimVocoder>.FromLastError(st);
        }

        /// <summary>Zero-GC Griffin-Lim synthesis directly into a caller-supplied audio span.</summary>
        public unsafe SynopResult<int> SynthesizeInto(
            ReadOnlySpan<float> magnitude,
            uint nFrames,
            Span<float> outBuf,
            ulong seed = 42UL)
        {
            nuint written = 0;
            fixed (float* pMag = magnitude)
            fixed (float* pOut = outBuf)
            {
                uint st = NativeMethodsAudio.synop_audio_griffin_lim_vocoder_synthesize(
                    _handle, pMag, (nuint)magnitude.Length, nFrames, seed, pOut, (nuint)outBuf.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public unsafe SynopResult<float[]> Synthesize(
            ReadOnlySpan<float> magnitude,
            uint nFrames,
            ulong seed = 42UL)
        {
            nuint needed = 0;
            fixed (float* pMag = magnitude)
            {
                uint st = NativeMethodsAudio.synop_audio_griffin_lim_vocoder_synthesize(
                    _handle, pMag, (nuint)magnitude.Length, nFrames, seed, null, 0, &needed);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0) return SynopResult<float[]>.Ok(Array.Empty<float>());

                float[] outBuf = new float[len];
                fixed (float* pOut = outBuf)
                {
                    st = NativeMethodsAudio.synop_audio_griffin_lim_vocoder_synthesize(
                        _handle, pMag, (nuint)magnitude.Length, nFrames, seed, pOut, (nuint)len, &needed);
                    if (st != 0u) return SynopResult<float[]>.FromLastError(st);
                }
                int written = checked((int)needed);
                if (written != outBuf.Length) Array.Resize(ref outBuf, written);
                return SynopResult<float[]>.Ok(outBuf);
            }
        }
    }

    public sealed class SincResampler : IDisposable
    {
        private IntPtr _handle;

        internal SincResampler(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~SincResampler()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_sinc_resampler_free(h);
            }
        }

        public static unsafe SynopResult<SincResampler> Create(uint origFreq, uint newFreq)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_sinc_resampler_new(origFreq, newFreq, &raw);
            return st == 0u
                ? SynopResult<SincResampler>.Ok(new SincResampler(raw))
                : SynopResult<SincResampler>.FromLastError(st);
        }

        /// <summary>Zero-GC sinc resampling into caller-supplied AudioClip buffer.</summary>
        public unsafe SynopResult<int> ResampleInto(ReadOnlySpan<float> signal, Span<float> outBuf)
        {
            nuint written = 0;
            fixed (float* pSig = signal)
            fixed (float* pOut = outBuf)
            {
                uint st = NativeMethodsAudio.synop_audio_sinc_resampler_resample(
                    _handle, pSig, (nuint)signal.Length, pOut, (nuint)outBuf.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public unsafe SynopResult<float[]> Resample(ReadOnlySpan<float> signal)
        {
            nuint needed = 0;
            fixed (float* pSig = signal)
            {
                uint st = NativeMethodsAudio.synop_audio_sinc_resampler_resample(
                    _handle, pSig, (nuint)signal.Length, null, 0, &needed);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0) return SynopResult<float[]>.Ok(Array.Empty<float>());

                float[] outBuf = new float[len];
                fixed (float* pOut = outBuf)
                {
                    st = NativeMethodsAudio.synop_audio_sinc_resampler_resample(
                        _handle, pSig, (nuint)signal.Length, pOut, (nuint)len, &needed);
                    if (st != 0u) return SynopResult<float[]>.FromLastError(st);
                }
                int written = checked((int)needed);
                if (written != outBuf.Length) Array.Resize(ref outBuf, written);
                return SynopResult<float[]>.Ok(outBuf);
            }
        }
    }

    public sealed class MuLawCodec : IDisposable
    {
        private IntPtr _handle;

        internal MuLawCodec(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~MuLawCodec()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_mu_law_codec_free(h);
            }
        }

        public static unsafe SynopResult<MuLawCodec> Create(uint quantizationChannels = 256u)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_mu_law_codec_new(quantizationChannels, &raw);
            return st == 0u
                ? SynopResult<MuLawCodec>.Ok(new MuLawCodec(raw))
                : SynopResult<MuLawCodec>.FromLastError(st);
        }

        public unsafe SynopResult<int> EncodeInto(ReadOnlySpan<float> signal, Span<uint> outCodes)
        {
            nuint written = 0;
            fixed (float* pSig = signal)
            fixed (uint* pOut = outCodes)
            {
                uint st = NativeMethodsAudio.synop_audio_mu_law_codec_encode(
                    _handle, pSig, (nuint)signal.Length, pOut, (nuint)outCodes.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public SynopResult<uint[]> Encode(ReadOnlySpan<float> signal)
        {
            uint[] buf = signal.Length > 0 ? new uint[signal.Length] : Array.Empty<uint>();
            SynopResult<int> res = EncodeInto(signal, buf);
            if (res.IsErr) return SynopResult<uint[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<uint[]>.Ok(buf);
        }

        public unsafe SynopResult<int> DecodeInto(ReadOnlySpan<uint> codes, Span<float> outSignal)
        {
            nuint written = 0;
            fixed (uint* pCodes = codes)
            fixed (float* pOut = outSignal)
            {
                uint st = NativeMethodsAudio.synop_audio_mu_law_codec_decode(
                    _handle, pCodes, (nuint)codes.Length, pOut, (nuint)outSignal.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public SynopResult<float[]> Decode(ReadOnlySpan<uint> codes)
        {
            float[] buf = codes.Length > 0 ? new float[codes.Length] : Array.Empty<float>();
            SynopResult<int> res = DecodeInto(codes, buf);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }
    }

    public sealed class CmvnTransform : IDisposable
    {
        private IntPtr _handle;

        internal CmvnTransform(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~CmvnTransform()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_cmvn_transform_free(h);
            }
        }

        public static unsafe SynopResult<CmvnTransform> Create(bool normVar = true, float eps = 1e-5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_cmvn_transform_new(normVar, eps, &raw);
            return st == 0u
                ? SynopResult<CmvnTransform>.Ok(new CmvnTransform(raw))
                : SynopResult<CmvnTransform>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Apply(Tensor feats)
        {
            if (feats == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "feats is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_cmvn_transform_apply(_handle, feats.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class PitchShiftTransform : IDisposable
    {
        private IntPtr _handle;

        internal PitchShiftTransform(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~PitchShiftTransform()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_pitch_shift_transform_free(h);
            }
        }

        public static unsafe SynopResult<PitchShiftTransform> Create(
            uint sampleRate = 16000u,
            AudioStftConfig? cfg = null)
        {
            SynopAudioStftConfigNative nativeCfg = (cfg ?? AudioStftConfig.Create(512u, 128u)).ToNative();
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_pitch_shift_transform_new(sampleRate, &nativeCfg, &raw);
            return st == 0u
                ? SynopResult<PitchShiftTransform>.Ok(new PitchShiftTransform(raw))
                : SynopResult<PitchShiftTransform>.FromLastError(st);
        }

        public unsafe SynopResult<int> ShiftInto(ReadOnlySpan<float> waveform, float nSteps, Span<float> outBuf)
        {
            nuint written = 0;
            fixed (float* pWave = waveform)
            fixed (float* pOut = outBuf)
            {
                uint st = NativeMethodsAudio.synop_audio_pitch_shift_transform_shift(
                    _handle, pWave, (nuint)waveform.Length, nSteps, pOut, (nuint)outBuf.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public unsafe SynopResult<float[]> Shift(ReadOnlySpan<float> waveform, float nSteps)
        {
            nuint needed = 0;
            fixed (float* pWave = waveform)
            {
                uint st = NativeMethodsAudio.synop_audio_pitch_shift_transform_shift(
                    _handle, pWave, (nuint)waveform.Length, nSteps, null, 0, &needed);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0) return SynopResult<float[]>.Ok(Array.Empty<float>());

                float[] outBuf = new float[len];
                fixed (float* pOut = outBuf)
                {
                    st = NativeMethodsAudio.synop_audio_pitch_shift_transform_shift(
                        _handle, pWave, (nuint)waveform.Length, nSteps, pOut, (nuint)len, &needed);
                    if (st != 0u) return SynopResult<float[]>.FromLastError(st);
                }
                int written = checked((int)needed);
                if (written != outBuf.Length) Array.Resize(ref outBuf, written);
                return SynopResult<float[]>.Ok(outBuf);
            }
        }
    }

    public sealed class TimeStretchTransform : IDisposable
    {
        private IntPtr _handle;

        internal TimeStretchTransform(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~TimeStretchTransform()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_time_stretch_transform_free(h);
            }
        }

        public static unsafe SynopResult<TimeStretchTransform> Create(uint hopLength = 128u)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_time_stretch_transform_new(hopLength, &raw);
            return st == 0u
                ? SynopResult<TimeStretchTransform>.Ok(new TimeStretchTransform(raw))
                : SynopResult<TimeStretchTransform>.FromLastError(st);
        }

        public unsafe SynopResult<ComplexSpec> Stretch(
            ReadOnlySpan<double> real,
            ReadOnlySpan<double> imag,
            uint nFrames,
            uint nBins,
            float rate)
        {
            if (real.Length != imag.Length)
            {
                return SynopResult<ComplexSpec>.Err(SynopStatus.ErrInvalidArg, "real and imag length mismatch");
            }

            nuint needed = 0;
            uint outNf = 0;
            fixed (double* pReal = real)
            fixed (double* pImag = imag)
            {
                uint st = NativeMethodsAudio.synop_audio_time_stretch_transform_stretch(
                    _handle, pReal, pImag, (nuint)real.Length, nFrames, nBins, rate, null, null, 0, &needed, &outNf);
                if (st != 0u) return SynopResult<ComplexSpec>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0)
                {
                    return SynopResult<ComplexSpec>.Ok(
                        new ComplexSpec(outNf, nBins, Array.Empty<double>(), Array.Empty<double>()));
                }

                double[] outReal = new double[len];
                double[] outImag = new double[len];
                fixed (double* pOutR = outReal)
                fixed (double* pOutI = outImag)
                {
                    st = NativeMethodsAudio.synop_audio_time_stretch_transform_stretch(
                        _handle,
                        pReal,
                        pImag,
                        (nuint)real.Length,
                        nFrames,
                        nBins,
                        rate,
                        pOutR,
                        pOutI,
                        (nuint)len,
                        &needed,
                        &outNf);
                    if (st != 0u) return SynopResult<ComplexSpec>.FromLastError(st);
                }

                int written = checked((int)needed);
                if (written != outReal.Length)
                {
                    Array.Resize(ref outReal, written);
                    Array.Resize(ref outImag, written);
                }
                return SynopResult<ComplexSpec>.Ok(new ComplexSpec(outNf, nBins, outReal, outImag));
            }
        }
    }

    // ============================================================================
    // 2. Speech & Audio Codec Models (4 × IDisposable Opaque Handles #11..#14)
    // ============================================================================

    public sealed class ConformerBlock : IDisposable
    {
        private IntPtr _handle;

        internal ConformerBlock(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ConformerBlock()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_conformer_block_free(h);
            }
        }

        public static unsafe SynopResult<ConformerBlock> Create(
            uint dModel,
            uint numHeads,
            uint ffnHidden,
            uint convKernel = 7u,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_conformer_block_new(
                dModel, numHeads, ffnHidden, convKernel, seed, &raw);
            return st == 0u
                ? SynopResult<ConformerBlock>.Ok(new ConformerBlock(raw))
                : SynopResult<ConformerBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_conformer_block_forward(_handle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class RnntTransducerModel : IDisposable
    {
        private IntPtr _handle;

        internal RnntTransducerModel(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~RnntTransducerModel()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_rnnt_model_free(h);
            }
        }

        public static unsafe SynopResult<RnntTransducerModel> Create(
            uint dModel,
            uint jointDim,
            uint vocabSize,
            uint blankId = 0u,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_rnnt_model_new(
                dModel, jointDim, vocabSize, blankId, seed, &raw);
            return st == 0u
                ? SynopResult<RnntTransducerModel>.Ok(new RnntTransducerModel(raw))
                : SynopResult<RnntTransducerModel>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> ForwardJoint(
            Tensor encFrames,
            ReadOnlySpan<uint> predTokens,
            uint batch,
            uint uLen)
        {
            if (encFrames == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "encFrames is null");
            IntPtr raw = IntPtr.Zero;
            fixed (uint* pTokens = predTokens)
            {
                uint st = NativeMethodsAudio.synop_audio_rnnt_model_forward_joint(
                    _handle, encFrames.RawHandle, pTokens, (nuint)predTokens.Length, batch, uLen, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint[]> GreedyDecode(Tensor encFrames, uint maxSymbolsPerStep = 4u)
        {
            if (encFrames == null) return SynopResult<uint[]>.Err(SynopStatus.ErrNullPointer, "encFrames is null");
            nuint needed = 0;
            uint st = NativeMethodsAudio.synop_audio_rnnt_model_greedy_decode(
                _handle, encFrames.RawHandle, maxSymbolsPerStep, null, 0, &needed);
            if (st != 0u) return SynopResult<uint[]>.FromLastError(st);

            int len = checked((int)needed);
            if (len == 0) return SynopResult<uint[]>.Ok(Array.Empty<uint>());

            uint[] outTokens = new uint[len];
            fixed (uint* pOut = outTokens)
            {
                st = NativeMethodsAudio.synop_audio_rnnt_model_greedy_decode(
                    _handle, encFrames.RawHandle, maxSymbolsPerStep, pOut, (nuint)len, &needed);
                if (st != 0u) return SynopResult<uint[]>.FromLastError(st);
            }
            int written = checked((int)needed);
            if (written != outTokens.Length) Array.Resize(ref outTokens, written);
            return SynopResult<uint[]>.Ok(outTokens);
        }
    }

    public sealed class ResidualVectorQuantizer : IDisposable
    {
        private IntPtr _handle;

        internal ResidualVectorQuantizer(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ResidualVectorQuantizer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_rvq_free(h);
            }
        }

        public static unsafe SynopResult<ResidualVectorQuantizer> Create(
            uint numQuantizers,
            uint codebookSize,
            uint dim,
            float emaDecay = 0.99f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsAudio.synop_audio_rvq_new(
                numQuantizers, codebookSize, dim, emaDecay, seed, &raw);
            return st == 0u
                ? SynopResult<ResidualVectorQuantizer>.Ok(new ResidualVectorQuantizer(raw))
                : SynopResult<ResidualVectorQuantizer>.FromLastError(st);
        }

        public unsafe SynopResult<uint> NumQuantizers()
        {
            uint nq = 0;
            uint st = NativeMethodsAudio.synop_audio_rvq_num_quantizers(_handle, &nq);
            return st == 0u ? SynopResult<uint>.Ok(nq) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<RvqResult> Quantize(Tensor x, bool updateEma = false)
        {
            if (x == null) return SynopResult<RvqResult>.Err(SynopStatus.ErrNullPointer, "x is null");
            SynopResult<long[]> shapeRes = x.Shape();
            if (shapeRes.IsErr) return SynopResult<RvqResult>.Err(shapeRes.Error);
            SynopResult<uint> nqRes = NumQuantizers();
            if (nqRes.IsErr) return SynopResult<RvqResult>.Err(nqRes.Error);

            long[] shape = shapeRes.Value;
            int nTokens = shape.Length > 0 && shape[0] > 0 ? checked((int)shape[0]) : 0;
            int cap = checked((int)nqRes.Value * nTokens);
            uint[] codes = cap > 0 ? new uint[cap] : Array.Empty<uint>();

            IntPtr qRaw = IntPtr.Zero;
            uint outNq = 0;
            uint outNt = 0;
            float loss = 0.0f;
            fixed (uint* pCodes = codes)
            {
                uint st = NativeMethodsAudio.synop_audio_rvq_quantize(
                    _handle,
                    x.RawHandle,
                    updateEma,
                    &qRaw,
                    pCodes,
                    (nuint)codes.Length,
                    &outNq,
                    &outNt,
                    &loss);
                if (st != 0u) return SynopResult<RvqResult>.FromLastError(st);
            }

            int written = checked((int)((ulong)outNq * (ulong)outNt));
            if (written != codes.Length) Array.Resize(ref codes, written);
            return SynopResult<RvqResult>.Ok(new RvqResult(new Tensor(qRaw), outNq, outNt, codes, loss));
        }

        public unsafe SynopResult<Tensor> DecodeCodes(
            ReadOnlySpan<uint> codesFlat,
            uint numQuantizers,
            uint numTokens)
        {
            if ((ulong)codesFlat.Length != (ulong)numQuantizers * (ulong)numTokens)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "codesFlat length mismatch");
            }

            IntPtr raw = IntPtr.Zero;
            fixed (uint* pCodes = codesFlat)
            {
                uint st = NativeMethodsAudio.synop_audio_rvq_decode_codes(
                    _handle, pCodes, numQuantizers, numTokens, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    public sealed class FsqQuantizer : IDisposable
    {
        private IntPtr _handle;

        internal FsqQuantizer(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~FsqQuantizer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsAudio.synop_audio_fsq_free(h);
            }
        }

        public static unsafe SynopResult<FsqQuantizer> Create(ReadOnlySpan<uint> levels)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* pLevels = levels)
            {
                uint st = NativeMethodsAudio.synop_audio_fsq_new(pLevels, (nuint)levels.Length, &raw);
                return st == 0u
                    ? SynopResult<FsqQuantizer>.Ok(new FsqQuantizer(raw))
                    : SynopResult<FsqQuantizer>.FromLastError(st);
            }
        }

        public unsafe SynopResult<nuint> CodebookSize()
        {
            nuint sz = 0;
            uint st = NativeMethodsAudio.synop_audio_fsq_codebook_size(_handle, &sz);
            return st == 0u ? SynopResult<nuint>.Ok(sz) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<FsqResult> Quantize(Tensor z)
        {
            if (z == null) return SynopResult<FsqResult>.Err(SynopStatus.ErrNullPointer, "z is null");
            SynopResult<long[]> shapeRes = z.Shape();
            if (shapeRes.IsErr) return SynopResult<FsqResult>.Err(shapeRes.Error);

            long[] shape = shapeRes.Value;
            int nTokens = shape.Length > 0 && shape[0] > 0 ? checked((int)shape[0]) : 0;
            uint[] codes = nTokens > 0 ? new uint[nTokens] : Array.Empty<uint>();

            IntPtr qRaw = IntPtr.Zero;
            nuint written = 0;
            fixed (uint* pCodes = codes)
            {
                uint st = NativeMethodsAudio.synop_audio_fsq_quantize(
                    _handle, z.RawHandle, &qRaw, pCodes, (nuint)codes.Length, &written);
                if (st != 0u) return SynopResult<FsqResult>.FromLastError(st);
            }

            int n = checked((int)written);
            if (n != codes.Length) Array.Resize(ref codes, n);
            return SynopResult<FsqResult>.Ok(new FsqResult(new Tensor(qRaw), codes));
        }

        public unsafe SynopResult<Tensor> DecodeCodes(ReadOnlySpan<uint> codes)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* pCodes = codes)
            {
                uint st = NativeMethodsAudio.synop_audio_fsq_decode_codes(
                    _handle, pCodes, (nuint)codes.Length, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    // ============================================================================
    // 3. Static Spectral & Waveform DSP Ops + Audio Catalog (`SynopAudio`)
    // ============================================================================

    public static class SynopAudio
    {
        public static unsafe SynopResult<ComplexSpec> Stft(
            ReadOnlySpan<float> signal,
            uint nFft,
            uint hopLength,
            WindowKind window = WindowKind.Hann)
        {
            nuint needed = 0;
            uint nf = 0;
            uint nb = 0;
            fixed (float* pSig = signal)
            {
                uint st = NativeMethodsAudio.synop_audio_stft(
                    pSig, (nuint)signal.Length, nFft, hopLength, (uint)window, null, null, 0, &needed, &nf, &nb);
                if (st != 0u) return SynopResult<ComplexSpec>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0)
                {
                    return SynopResult<ComplexSpec>.Ok(
                        new ComplexSpec(nf, nb, Array.Empty<double>(), Array.Empty<double>()));
                }

                double[] real = new double[len];
                double[] imag = new double[len];
                fixed (double* pR = real)
                fixed (double* pI = imag)
                {
                    st = NativeMethodsAudio.synop_audio_stft(
                        pSig, (nuint)signal.Length, nFft, hopLength, (uint)window, pR, pI, (nuint)len, &needed, &nf, &nb);
                    if (st != 0u) return SynopResult<ComplexSpec>.FromLastError(st);
                }

                int written = checked((int)needed);
                if (written != real.Length)
                {
                    Array.Resize(ref real, written);
                    Array.Resize(ref imag, written);
                }
                return SynopResult<ComplexSpec>.Ok(new ComplexSpec(nf, nb, real, imag));
            }
        }

        public static unsafe SynopResult<float[]> Istft(
            ReadOnlySpan<double> real,
            ReadOnlySpan<double> imag,
            uint numFrames,
            uint nFft,
            uint hopLength,
            WindowKind window = WindowKind.Hann)
        {
            if (real.Length != imag.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "real and imag length mismatch");
            }

            nuint needed = 0;
            fixed (double* pR = real)
            fixed (double* pI = imag)
            {
                uint st = NativeMethodsAudio.synop_audio_istft(
                    pR, pI, (nuint)real.Length, numFrames, nFft, hopLength, (uint)window, null, 0, &needed);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0) return SynopResult<float[]>.Ok(Array.Empty<float>());

                float[] outSig = new float[len];
                fixed (float* pOut = outSig)
                {
                    st = NativeMethodsAudio.synop_audio_istft(
                        pR, pI, (nuint)real.Length, numFrames, nFft, hopLength, (uint)window, pOut, (nuint)len, &needed);
                    if (st != 0u) return SynopResult<float[]>.FromLastError(st);
                }
                int written = checked((int)needed);
                if (written != outSig.Length) Array.Resize(ref outSig, written);
                return SynopResult<float[]>.Ok(outSig);
            }
        }

        public static unsafe SynopResult<ComplexSpec> StftEx(
            ReadOnlySpan<float> signal,
            in AudioStftConfig cfg)
        {
            SynopAudioStftConfigNative nativeCfg = cfg.ToNative();
            nuint needed = 0;
            uint nf = 0;
            uint nb = 0;
            fixed (float* pSig = signal)
            {
                uint st = NativeMethodsAudio.synop_audio_stft_ex(
                    pSig, (nuint)signal.Length, &nativeCfg, null, null, 0, &needed, &nf, &nb);
                if (st != 0u) return SynopResult<ComplexSpec>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0)
                {
                    return SynopResult<ComplexSpec>.Ok(
                        new ComplexSpec(nf, nb, Array.Empty<double>(), Array.Empty<double>()));
                }

                double[] real = new double[len];
                double[] imag = new double[len];
                fixed (double* pR = real)
                fixed (double* pI = imag)
                {
                    st = NativeMethodsAudio.synop_audio_stft_ex(
                        pSig, (nuint)signal.Length, &nativeCfg, pR, pI, (nuint)len, &needed, &nf, &nb);
                    if (st != 0u) return SynopResult<ComplexSpec>.FromLastError(st);
                }

                int written = checked((int)needed);
                if (written != real.Length)
                {
                    Array.Resize(ref real, written);
                    Array.Resize(ref imag, written);
                }
                return SynopResult<ComplexSpec>.Ok(new ComplexSpec(nf, nb, real, imag));
            }
        }

        public static unsafe SynopResult<float[]> IstftEx(
            ReadOnlySpan<double> real,
            ReadOnlySpan<double> imag,
            uint numFrames,
            in AudioStftConfig cfg,
            uint? origLen = null)
        {
            if (real.Length != imag.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "real and imag length mismatch");
            }

            SynopAudioStftConfigNative nativeCfg = cfg.ToNative();
            bool hasOrig = origLen.HasValue;
            uint origVal = origLen ?? 0u;
            nuint needed = 0;
            fixed (double* pR = real)
            fixed (double* pI = imag)
            {
                uint st = NativeMethodsAudio.synop_audio_istft_ex(
                    pR, pI, (nuint)real.Length, numFrames, &nativeCfg, hasOrig, origVal, null, 0, &needed);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0) return SynopResult<float[]>.Ok(Array.Empty<float>());

                float[] outSig = new float[len];
                fixed (float* pOut = outSig)
                {
                    st = NativeMethodsAudio.synop_audio_istft_ex(
                        pR, pI, (nuint)real.Length, numFrames, &nativeCfg, hasOrig, origVal, pOut, (nuint)len, &needed);
                    if (st != 0u) return SynopResult<float[]>.FromLastError(st);
                }
                int written = checked((int)needed);
                if (written != outSig.Length) Array.Resize(ref outSig, written);
                return SynopResult<float[]>.Ok(outSig);
            }
        }

        public static unsafe SynopResult<ComplexSpec> StftBatch(
            ReadOnlySpan<float> signals,
            uint batch,
            uint sigLen,
            in AudioStftConfig cfg)
        {
            SynopAudioStftConfigNative nativeCfg = cfg.ToNative();
            nuint needed = 0;
            uint nf = 0;
            uint nb = 0;
            fixed (float* pSig = signals)
            {
                uint st = NativeMethodsAudio.synop_audio_stft_batch(
                    pSig, (nuint)signals.Length, batch, sigLen, &nativeCfg, null, null, 0, &needed, &nf, &nb);
                if (st != 0u) return SynopResult<ComplexSpec>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0)
                {
                    return SynopResult<ComplexSpec>.Ok(
                        new ComplexSpec(nf, nb, Array.Empty<double>(), Array.Empty<double>()));
                }

                double[] real = new double[len];
                double[] imag = new double[len];
                fixed (double* pR = real)
                fixed (double* pI = imag)
                {
                    st = NativeMethodsAudio.synop_audio_stft_batch(
                        pSig, (nuint)signals.Length, batch, sigLen, &nativeCfg, pR, pI, (nuint)len, &needed, &nf, &nb);
                    if (st != 0u) return SynopResult<ComplexSpec>.FromLastError(st);
                }

                int written = checked((int)needed);
                if (written != real.Length)
                {
                    Array.Resize(ref real, written);
                    Array.Resize(ref imag, written);
                }
                return SynopResult<ComplexSpec>.Ok(new ComplexSpec(nf, nb, real, imag));
            }
        }

        public static unsafe SynopResult<float[]> IstftBatch(
            ReadOnlySpan<double> real,
            ReadOnlySpan<double> imag,
            uint batch,
            uint nFrames,
            in AudioStftConfig cfg,
            uint? origLen = null)
        {
            if (real.Length != imag.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "real and imag length mismatch");
            }

            SynopAudioStftConfigNative nativeCfg = cfg.ToNative();
            bool hasOrig = origLen.HasValue;
            uint origVal = origLen ?? 0u;
            nuint needed = 0;
            fixed (double* pR = real)
            fixed (double* pI = imag)
            {
                uint st = NativeMethodsAudio.synop_audio_istft_batch(
                    pR, pI, (nuint)real.Length, batch, nFrames, &nativeCfg, hasOrig, origVal, null, 0, &needed);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0) return SynopResult<float[]>.Ok(Array.Empty<float>());

                float[] outSig = new float[len];
                fixed (float* pOut = outSig)
                {
                    st = NativeMethodsAudio.synop_audio_istft_batch(
                        pR, pI, (nuint)real.Length, batch, nFrames, &nativeCfg, hasOrig, origVal, pOut, (nuint)len, &needed);
                    if (st != 0u) return SynopResult<float[]>.FromLastError(st);
                }
                int written = checked((int)needed);
                if (written != outSig.Length) Array.Resize(ref outSig, written);
                return SynopResult<float[]>.Ok(outSig);
            }
        }

        public static unsafe SynopResult<float[]> MelFilterbankEx(
            float sampleRate,
            uint nFft,
            uint nMels,
            float fMin = 0.0f,
            float fMax = 0.0f,
            MelScaleKind scale = MelScaleKind.Htk,
            bool slaneyNorm = false)
        {
            int expected = checked((int)((ulong)nMels * ((ulong)nFft / 2UL + 1UL)));
            float[] buf = expected > 0 ? new float[expected] : Array.Empty<float>();
            nuint written = 0;
            fixed (float* pOut = buf)
            {
                uint st = NativeMethodsAudio.synop_audio_mel_filterbank_ex(
                    sampleRate, nFft, nMels, fMin, fMax, (uint)scale, slaneyNorm, pOut, (nuint)buf.Length, &written);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int n = checked((int)written);
            if (n != buf.Length) Array.Resize(ref buf, n);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<float[]> MelFilterbankMatrix(
            double sampleRate,
            uint nFft,
            uint nMels,
            double fMin = 0.0,
            double fMax = 0.0)
        {
            double effFmax = fMax > 0.0 ? fMax : (sampleRate * 0.5);
            int expected = checked((int)((ulong)nMels * ((ulong)nFft / 2UL + 1UL)));
            float[] buf = expected > 0 ? new float[expected] : Array.Empty<float>();
            nuint written = 0;
            fixed (float* pOut = buf)
            {
                uint st = NativeMethodsAudio.synop_audio_mel_filterbank_matrix(
                    sampleRate, nFft, nMels, fMin, effFmax, pOut, (nuint)buf.Length, &written);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int n = checked((int)written);
            if (n != buf.Length) Array.Resize(ref buf, n);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<Tensor> LogMelSpectrogram(
            ReadOnlySpan<float> signal,
            double sampleRate = 16000.0,
            uint nFft = 400u,
            uint hopLength = 160u,
            uint nMels = 80u,
            float eps = 1e-10f)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (float* pSig = signal)
            {
                uint st = NativeMethodsAudio.synop_audio_log_mel_spectrogram(
                    pSig, (nuint)signal.Length, sampleRate, nFft, hopLength, nMels, eps, &raw);
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<int> AmplitudeToDbInto(
            ReadOnlySpan<float> data,
            Span<float> outBuf,
            DbScaleKind kind = DbScaleKind.Power,
            float amin = 1e-10f,
            float? topDb = null)
        {
            nuint written = 0;
            fixed (float* pData = data)
            fixed (float* pOut = outBuf)
            {
                uint st = NativeMethodsAudio.synop_audio_amplitude_to_db(
                    pData,
                    (nuint)data.Length,
                    (uint)kind,
                    amin,
                    topDb.HasValue,
                    topDb ?? 0.0f,
                    pOut,
                    (nuint)outBuf.Length,
                    &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public static SynopResult<float[]> AmplitudeToDb(
            ReadOnlySpan<float> data,
            DbScaleKind kind = DbScaleKind.Power,
            float amin = 1e-10f,
            float? topDb = null)
        {
            float[] buf = data.Length > 0 ? new float[data.Length] : Array.Empty<float>();
            SynopResult<int> res = AmplitudeToDbInto(data, buf, kind, amin, topDb);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<float[]> DctIiMatrix(uint nMfcc, uint nMels)
        {
            int expected = checked((int)((ulong)nMfcc * (ulong)nMels));
            float[] buf = expected > 0 ? new float[expected] : Array.Empty<float>();
            nuint written = 0;
            fixed (float* pOut = buf)
            {
                uint st = NativeMethodsAudio.synop_audio_dct_ii_matrix(
                    nMfcc, nMels, pOut, (nuint)buf.Length, &written);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int n = checked((int)written);
            if (n != buf.Length) Array.Resize(ref buf, n);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<MfccResult> Mfcc(
            ReadOnlySpan<float> signal,
            float sampleRate = 16000.0f,
            uint nFft = 400u,
            uint hopLength = 160u,
            uint nMels = 40u,
            uint nMfcc = 13u,
            float fMin = 0.0f,
            float fMax = 0.0f,
            MelScaleKind scale = MelScaleKind.Slaney,
            float? topDb = 80.0f)
        {
            bool hasTop = topDb.HasValue;
            float topVal = topDb ?? 0.0f;
            nuint needed = 0;
            uint nf = 0;
            fixed (float* pSig = signal)
            {
                uint st = NativeMethodsAudio.synop_audio_mfcc(
                    pSig,
                    (nuint)signal.Length,
                    sampleRate,
                    nFft,
                    hopLength,
                    nMels,
                    nMfcc,
                    fMin,
                    fMax,
                    (uint)scale,
                    hasTop,
                    topVal,
                    null,
                    0,
                    &needed,
                    &nf);
                if (st != 0u) return SynopResult<MfccResult>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0) return SynopResult<MfccResult>.Ok(new MfccResult(nf, Array.Empty<float>()));

                float[] buf = new float[len];
                fixed (float* pOut = buf)
                {
                    st = NativeMethodsAudio.synop_audio_mfcc(
                        pSig,
                        (nuint)signal.Length,
                        sampleRate,
                        nFft,
                        hopLength,
                        nMels,
                        nMfcc,
                        fMin,
                        fMax,
                        (uint)scale,
                        hasTop,
                        topVal,
                        pOut,
                        (nuint)len,
                        &needed,
                        &nf);
                    if (st != 0u) return SynopResult<MfccResult>.FromLastError(st);
                }
                int written = checked((int)needed);
                if (written != buf.Length) Array.Resize(ref buf, written);
                return SynopResult<MfccResult>.Ok(new MfccResult(nf, buf));
            }
        }

        public static unsafe SynopResult<float[]> ComputeDeltas(
            ReadOnlySpan<float> feats,
            uint nFrames,
            uint featDim,
            uint winLength = 5u)
        {
            float[] buf = feats.Length > 0 ? new float[feats.Length] : Array.Empty<float>();
            nuint written = 0;
            fixed (float* pFeats = feats)
            fixed (float* pOut = buf)
            {
                uint st = NativeMethodsAudio.synop_audio_compute_deltas(
                    pFeats, (nuint)feats.Length, nFrames, featDim, winLength, pOut, (nuint)buf.Length, &written);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int n = checked((int)written);
            if (n != buf.Length) Array.Resize(ref buf, n);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<float[]> GriffinLim(
            ReadOnlySpan<float> magnitude,
            uint nFrames,
            uint nFft,
            uint hopLength,
            uint nIter = 32u,
            float momentum = 0.99f,
            ulong seed = 42UL)
        {
            int estLen = nFrames > 0u
                ? checked((int)((ulong)(nFrames - 1u) * (ulong)hopLength + (ulong)nFft))
                : 0;
            float[] buf = estLen > 0 ? new float[estLen] : Array.Empty<float>();
            nuint written = 0;
            fixed (float* pMag = magnitude)
            fixed (float* pOut = buf)
            {
                uint st = NativeMethodsAudio.synop_audio_griffin_lim(
                    pMag,
                    (nuint)magnitude.Length,
                    nFrames,
                    nFft,
                    hopLength,
                    nIter,
                    momentum,
                    seed,
                    pOut,
                    (nuint)buf.Length,
                    &written);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int n = checked((int)written);
            if (n != buf.Length) Array.Resize(ref buf, n);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<int> ResampleSincInto(
            ReadOnlySpan<float> signal,
            uint origFreq,
            uint newFreq,
            Span<float> outBuf,
            uint lowpassFilterWidth = 6u,
            float rolloff = 0.99f,
            float kaiserBeta = 14.769656f)
        {
            nuint written = 0;
            fixed (float* pSig = signal)
            fixed (float* pOut = outBuf)
            {
                uint st = NativeMethodsAudio.synop_audio_resample_sinc(
                    pSig,
                    (nuint)signal.Length,
                    origFreq,
                    newFreq,
                    lowpassFilterWidth,
                    rolloff,
                    kaiserBeta,
                    pOut,
                    (nuint)outBuf.Length,
                    &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<float[]> ResampleSinc(
            ReadOnlySpan<float> signal,
            uint origFreq,
            uint newFreq,
            uint lowpassFilterWidth = 6u,
            float rolloff = 0.99f,
            float kaiserBeta = 14.769656f)
        {
            nuint needed = 0;
            fixed (float* pSig = signal)
            {
                uint st = NativeMethodsAudio.synop_audio_resample_sinc(
                    pSig,
                    (nuint)signal.Length,
                    origFreq,
                    newFreq,
                    lowpassFilterWidth,
                    rolloff,
                    kaiserBeta,
                    null,
                    0,
                    &needed);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0) return SynopResult<float[]>.Ok(Array.Empty<float>());

                float[] buf = new float[len];
                fixed (float* pOut = buf)
                {
                    st = NativeMethodsAudio.synop_audio_resample_sinc(
                        pSig,
                        (nuint)signal.Length,
                        origFreq,
                        newFreq,
                        lowpassFilterWidth,
                        rolloff,
                        kaiserBeta,
                        pOut,
                        (nuint)len,
                        &needed);
                    if (st != 0u) return SynopResult<float[]>.FromLastError(st);
                }
                int written = checked((int)needed);
                if (written != buf.Length) Array.Resize(ref buf, written);
                return SynopResult<float[]>.Ok(buf);
            }
        }

        public static unsafe SynopResult<int> PreemphasisInto(
            ReadOnlySpan<float> signal,
            Span<float> outBuf,
            float coeff = 0.97f)
        {
            nuint written = 0;
            fixed (float* pSig = signal)
            fixed (float* pOut = outBuf)
            {
                uint st = NativeMethodsAudio.synop_audio_preemphasis(
                    pSig, (nuint)signal.Length, coeff, pOut, (nuint)outBuf.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public static SynopResult<float[]> Preemphasis(ReadOnlySpan<float> signal, float coeff = 0.97f)
        {
            float[] buf = signal.Length > 0 ? new float[signal.Length] : Array.Empty<float>();
            SynopResult<int> res = PreemphasisInto(signal, buf, coeff);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<int> MuLawEncodeInto(
            ReadOnlySpan<float> signal,
            Span<uint> outCodes,
            uint quantizationChannels = 256u)
        {
            nuint written = 0;
            fixed (float* pSig = signal)
            fixed (uint* pOut = outCodes)
            {
                uint st = NativeMethodsAudio.synop_audio_mu_law_encode(
                    pSig, (nuint)signal.Length, quantizationChannels, pOut, (nuint)outCodes.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public static SynopResult<uint[]> MuLawEncode(
            ReadOnlySpan<float> signal,
            uint quantizationChannels = 256u)
        {
            uint[] buf = signal.Length > 0 ? new uint[signal.Length] : Array.Empty<uint>();
            SynopResult<int> res = MuLawEncodeInto(signal, buf, quantizationChannels);
            if (res.IsErr) return SynopResult<uint[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<uint[]>.Ok(buf);
        }

        public static unsafe SynopResult<int> MuLawDecodeInto(
            ReadOnlySpan<uint> codes,
            Span<float> outSignal,
            uint quantizationChannels = 256u)
        {
            nuint written = 0;
            fixed (uint* pCodes = codes)
            fixed (float* pOut = outSignal)
            {
                uint st = NativeMethodsAudio.synop_audio_mu_law_decode(
                    pCodes, (nuint)codes.Length, quantizationChannels, pOut, (nuint)outSignal.Length, &written);
                return st == 0u
                    ? SynopResult<int>.Ok(checked((int)written))
                    : SynopResult<int>.FromLastError(st);
            }
        }

        public static SynopResult<float[]> MuLawDecode(
            ReadOnlySpan<uint> codes,
            uint quantizationChannels = 256u)
        {
            float[] buf = codes.Length > 0 ? new float[codes.Length] : Array.Empty<float>();
            SynopResult<int> res = MuLawDecodeInto(codes, buf, quantizationChannels);
            if (res.IsErr) return SynopResult<float[]>.Err(res.Error);
            if (res.Value != buf.Length) Array.Resize(ref buf, res.Value);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<float[]> SpecAugment(
            ReadOnlySpan<float> spec,
            uint nFrames,
            uint nBins,
            uint freqMaskParam,
            uint numFreqMasks,
            uint timeMaskParam,
            uint numTimeMasks,
            float maskValue = 0.0f,
            ulong seed = 42UL)
        {
            float[] buf = spec.Length > 0 ? new float[spec.Length] : Array.Empty<float>();
            nuint written = 0;
            fixed (float* pSpec = spec)
            fixed (float* pOut = buf)
            {
                uint st = NativeMethodsAudio.synop_audio_spec_augment(
                    pSpec,
                    (nuint)spec.Length,
                    nFrames,
                    nBins,
                    freqMaskParam,
                    numFreqMasks,
                    timeMaskParam,
                    numTimeMasks,
                    maskValue,
                    seed,
                    pOut,
                    (nuint)buf.Length,
                    &written);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int n = checked((int)written);
            if (n != buf.Length) Array.Resize(ref buf, n);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<float[]> SpecAugmentBatch(
            ReadOnlySpan<float> specs,
            uint batch,
            uint nFrames,
            uint nBins,
            uint freqMaskParam,
            uint numFreqMasks,
            uint timeMaskParam,
            uint numTimeMasks,
            float maskValue = 0.0f,
            ulong seed = 42UL,
            uint timeWarpW = 0u)
        {
            float[] buf = specs.Length > 0 ? new float[specs.Length] : Array.Empty<float>();
            nuint written = 0;
            fixed (float* pSpecs = specs)
            fixed (float* pOut = buf)
            {
                uint st = NativeMethodsAudio.synop_audio_spec_augment_batch(
                    pSpecs,
                    (nuint)specs.Length,
                    batch,
                    nFrames,
                    nBins,
                    timeWarpW,
                    freqMaskParam,
                    numFreqMasks,
                    timeMaskParam,
                    numTimeMasks,
                    maskValue,
                    seed,
                    pOut,
                    (nuint)buf.Length,
                    &written);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int n = checked((int)written);
            if (n != buf.Length) Array.Resize(ref buf, n);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<float[]> CmvnNormalize(
            ReadOnlySpan<float> feats,
            uint batch,
            uint nFrames,
            uint featDim,
            bool normVar = true,
            float eps = 1e-5f)
        {
            float[] buf = feats.Length > 0 ? new float[feats.Length] : Array.Empty<float>();
            nuint written = 0;
            fixed (float* pFeats = feats)
            fixed (float* pOut = buf)
            {
                uint st = NativeMethodsAudio.synop_audio_cmvn_normalize(
                    pFeats, (nuint)feats.Length, batch, nFrames, featDim, normVar, eps, pOut, (nuint)buf.Length, &written);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int n = checked((int)written);
            if (n != buf.Length) Array.Resize(ref buf, n);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<float[]> PitchShiftWaveform(
            ReadOnlySpan<float> signal,
            uint sampleRate,
            float nSteps,
            AudioStftConfig? cfg = null)
        {
            SynopAudioStftConfigNative nativeCfg = (cfg ?? AudioStftConfig.Create(512u, 128u)).ToNative();
            nuint needed = 0;
            fixed (float* pSig = signal)
            {
                uint st = NativeMethodsAudio.synop_audio_pitch_shift_waveform(
                    pSig, (nuint)signal.Length, sampleRate, nSteps, &nativeCfg, null, 0, &needed);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0) return SynopResult<float[]>.Ok(Array.Empty<float>());

                float[] buf = new float[len];
                fixed (float* pOut = buf)
                {
                    st = NativeMethodsAudio.synop_audio_pitch_shift_waveform(
                        pSig, (nuint)signal.Length, sampleRate, nSteps, &nativeCfg, pOut, (nuint)len, &needed);
                    if (st != 0u) return SynopResult<float[]>.FromLastError(st);
                }
                int written = checked((int)needed);
                if (written != buf.Length) Array.Resize(ref buf, written);
                return SynopResult<float[]>.Ok(buf);
            }
        }

        public static unsafe SynopResult<ComplexSpec> TimeStretchComplex(
            ReadOnlySpan<double> real,
            ReadOnlySpan<double> imag,
            uint nFrames,
            uint nBins,
            uint hopLength,
            float rate)
        {
            if (real.Length != imag.Length)
            {
                return SynopResult<ComplexSpec>.Err(SynopStatus.ErrInvalidArg, "real and imag length mismatch");
            }

            nuint needed = 0;
            uint outNf = 0;
            fixed (double* pR = real)
            fixed (double* pI = imag)
            {
                uint st = NativeMethodsAudio.synop_audio_time_stretch_complex(
                    pR, pI, (nuint)real.Length, nFrames, nBins, hopLength, rate, null, null, 0, &needed, &outNf);
                if (st != 0u) return SynopResult<ComplexSpec>.FromLastError(st);

                int len = checked((int)needed);
                if (len == 0)
                {
                    return SynopResult<ComplexSpec>.Ok(
                        new ComplexSpec(outNf, nBins, Array.Empty<double>(), Array.Empty<double>()));
                }

                double[] outR = new double[len];
                double[] outI = new double[len];
                fixed (double* pOutR = outR)
                fixed (double* pOutI = outI)
                {
                    st = NativeMethodsAudio.synop_audio_time_stretch_complex(
                        pR, pI, (nuint)real.Length, nFrames, nBins, hopLength, rate, pOutR, pOutI, (nuint)len, &needed, &outNf);
                    if (st != 0u) return SynopResult<ComplexSpec>.FromLastError(st);
                }

                int written = checked((int)needed);
                if (written != outR.Length)
                {
                    Array.Resize(ref outR, written);
                    Array.Resize(ref outI, written);
                }
                return SynopResult<ComplexSpec>.Ok(new ComplexSpec(outNf, nBins, outR, outI));
            }
        }

        public static unsafe SynopResult<RnntLossResult> RnntLossFwdBwd(
            Tensor logits,
            ReadOnlySpan<int> targets,
            ReadOnlySpan<int> logitLens,
            ReadOnlySpan<int> targetLens,
            int blankId = 0)
        {
            if (logits == null) return SynopResult<RnntLossResult>.Err(SynopStatus.ErrNullPointer, "logits is null");
            if (logitLens.Length != targetLens.Length)
            {
                return SynopResult<RnntLossResult>.Err(SynopStatus.ErrInvalidArg, "logitLens and targetLens size mismatch");
            }

            float loss = 0.0f;
            IntPtr gradRaw = IntPtr.Zero;
            fixed (int* pTargets = targets)
            fixed (int* pLogitLens = logitLens)
            fixed (int* pTargetLens = targetLens)
            {
                uint st = NativeMethodsAudio.synop_audio_rnnt_loss_fwd_bwd(
                    logits.RawHandle,
                    pTargets,
                    (nuint)targets.Length,
                    pLogitLens,
                    (nuint)logitLens.Length,
                    pTargetLens,
                    blankId,
                    &loss,
                    &gradRaw);
                return st == 0u
                    ? SynopResult<RnntLossResult>.Ok(new RnntLossResult(loss, new Tensor(gradRaw)))
                    : SynopResult<RnntLossResult>.FromLastError(st);
            }
        }

        // ---- Full 42-Symbol Audio Catalog ----

        public static unsafe SynopResult<AudioCatalog> Catalog()
        {
            SynopAudioCatalogNative raw = default;
            uint st = NativeMethodsAudio.synop_audio_catalog(&raw);
            return st == 0u
                ? SynopResult<AudioCatalog>.Ok(new AudioCatalog(raw))
                : SynopResult<AudioCatalog>.FromLastError(st);
        }
    }
}
