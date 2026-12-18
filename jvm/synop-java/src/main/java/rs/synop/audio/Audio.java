package rs.synop.audio;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAudio;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Idiomatic Java 23 facade for SynOP Layer 3 Audio Ecosystem
 * ({@code synop_c_audio.h}, 75 symbols, 2 PODs).
 */
public final class Audio {
    private Audio() {}

    // =========================================================================
    // 1. Spectral & Waveform DSP (24 functions)
    // =========================================================================

    public static SynopResult<ComplexSpectrogram> stft(
            float[] signal, int nFft, int hopLength, int windowKind) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sigSeg = signal == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, signal);
            long sigLen = signal == null ? 0L : signal.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outFrames = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outBins = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAudio.SYNOP_AUDIO_STFT.invokeExact(
                    sigSeg, sigLen, nFft, hopLength, windowKind,
                    MemorySegment.NULL, MemorySegment.NULL, 0L, outLen, outFrames, outBins);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new ComplexSpectrogram(
                        new double[0], new double[0],
                        outFrames.get(ValueLayout.JAVA_INT, 0L),
                        outBins.get(ValueLayout.JAVA_INT, 0L)));
            }
            MemorySegment outR = arena.allocate(ValueLayout.JAVA_DOUBLE, len);
            MemorySegment outI = arena.allocate(ValueLayout.JAVA_DOUBLE, len);
            status = (int) NativeAudio.SYNOP_AUDIO_STFT.invokeExact(
                    sigSeg, sigLen, nFft, hopLength, windowKind,
                    outR, outI, len, outLen, outFrames, outBins);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ComplexSpectrogram(
                    outR.toArray(ValueLayout.JAVA_DOUBLE),
                    outI.toArray(ValueLayout.JAVA_DOUBLE),
                    outFrames.get(ValueLayout.JAVA_INT, 0L),
                    outBins.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> istft(
            double[] real, double[] imag, int numFrames, int nFft, int hopLength, int windowKind) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rSeg = real == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, real);
            MemorySegment iSeg = imag == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, imag);
            long specLen = real == null ? 0L : real.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_ISTFT.invokeExact(
                    rSeg, iSeg, specLen, numFrames, nFft, hopLength, windowKind,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_ISTFT.invokeExact(
                    rSeg, iSeg, specLen, numFrames, nFft, hopLength, windowKind,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ComplexSpectrogram> stftEx(float[] signal, StftConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sigSeg = signal == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, signal);
            long sigLen = signal == null ? 0L : signal.length;
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toNative(arena);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outFrames = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outBins = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAudio.SYNOP_AUDIO_STFT_EX.invokeExact(
                    sigSeg, sigLen, cfgSeg,
                    MemorySegment.NULL, MemorySegment.NULL, 0L, outLen, outFrames, outBins);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new ComplexSpectrogram(
                        new double[0], new double[0],
                        outFrames.get(ValueLayout.JAVA_INT, 0L),
                        outBins.get(ValueLayout.JAVA_INT, 0L)));
            }
            MemorySegment outR = arena.allocate(ValueLayout.JAVA_DOUBLE, len);
            MemorySegment outI = arena.allocate(ValueLayout.JAVA_DOUBLE, len);
            status = (int) NativeAudio.SYNOP_AUDIO_STFT_EX.invokeExact(
                    sigSeg, sigLen, cfgSeg, outR, outI, len, outLen, outFrames, outBins);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ComplexSpectrogram(
                    outR.toArray(ValueLayout.JAVA_DOUBLE),
                    outI.toArray(ValueLayout.JAVA_DOUBLE),
                    outFrames.get(ValueLayout.JAVA_INT, 0L),
                    outBins.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> istftEx(
            double[] real,
            double[] imag,
            int numFrames,
            StftConfig cfg,
            boolean hasOrigLen,
            int origLen) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rSeg = real == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, real);
            MemorySegment iSeg = imag == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, imag);
            long specLen = real == null ? 0L : real.length;
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toNative(arena);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_ISTFT_EX.invokeExact(
                    rSeg, iSeg, specLen, numFrames, cfgSeg, hasOrigLen, origLen,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_ISTFT_EX.invokeExact(
                    rSeg, iSeg, specLen, numFrames, cfgSeg, hasOrigLen, origLen,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ComplexSpectrogram> stftBatch(
            float[] signals, int batch, int sigLen, StftConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sSeg = signals == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, signals);
            long totalLen = signals == null ? 0L : signals.length;
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toNative(arena);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outFrames = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment outBins = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAudio.SYNOP_AUDIO_STFT_BATCH.invokeExact(
                    sSeg, totalLen, batch, sigLen, cfgSeg,
                    MemorySegment.NULL, MemorySegment.NULL, 0L, outLen, outFrames, outBins);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new ComplexSpectrogram(
                        new double[0], new double[0],
                        outFrames.get(ValueLayout.JAVA_INT, 0L),
                        outBins.get(ValueLayout.JAVA_INT, 0L)));
            }
            MemorySegment outR = arena.allocate(ValueLayout.JAVA_DOUBLE, len);
            MemorySegment outI = arena.allocate(ValueLayout.JAVA_DOUBLE, len);
            status = (int) NativeAudio.SYNOP_AUDIO_STFT_BATCH.invokeExact(
                    sSeg, totalLen, batch, sigLen, cfgSeg, outR, outI, len, outLen, outFrames, outBins);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ComplexSpectrogram(
                    outR.toArray(ValueLayout.JAVA_DOUBLE),
                    outI.toArray(ValueLayout.JAVA_DOUBLE),
                    outFrames.get(ValueLayout.JAVA_INT, 0L),
                    outBins.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> istftBatch(
            double[] real,
            double[] imag,
            int batch,
            int nFrames,
            StftConfig cfg,
            boolean hasOrigLen,
            int origLen) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rSeg = real == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, real);
            MemorySegment iSeg = imag == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, imag);
            long specLen = real == null ? 0L : real.length;
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toNative(arena);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_ISTFT_BATCH.invokeExact(
                    rSeg, iSeg, specLen, batch, nFrames, cfgSeg, hasOrigLen, origLen,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_ISTFT_BATCH.invokeExact(
                    rSeg, iSeg, specLen, batch, nFrames, cfgSeg, hasOrigLen, origLen,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> melFilterbankEx(
            float sampleRate,
            int nFft,
            int nMels,
            float fMin,
            float fMax,
            int melScale,
            boolean slaneyNorm) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_MEL_FILTERBANK_EX.invokeExact(
                    sampleRate, nFft, nMels, fMin, fMax, melScale, slaneyNorm,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_MEL_FILTERBANK_EX.invokeExact(
                    sampleRate, nFft, nMels, fMin, fMax, melScale, slaneyNorm,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> melFilterbankMatrix(
            double sampleRate, int nFft, int nMels, double fMin, double fMax) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_MEL_FILTERBANK_MATRIX.invokeExact(
                    sampleRate, nFft, nMels, fMin, fMax, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_MEL_FILTERBANK_MATRIX.invokeExact(
                    sampleRate, nFft, nMels, fMin, fMax, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> logMelSpectrogram(
            float[] signal, double sampleRate, int nFft, int hopLength, int nMels, float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sigSeg = signal == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, signal);
            long sigLen = signal == null ? 0L : signal.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_LOG_MEL_SPECTROGRAM.invokeExact(
                    sigSeg, sigLen, sampleRate, nFft, hopLength, nMels, eps, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(AudioTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> amplitudeToDb(
            float[] data, int dbScale, float amin, boolean hasTopDb, float topDb) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dSeg = data == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, data);
            long dLen = data == null ? 0L : data.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_AMPLITUDE_TO_DB.invokeExact(
                    dSeg, dLen, dbScale, amin, hasTopDb, topDb, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_AMPLITUDE_TO_DB.invokeExact(
                    dSeg, dLen, dbScale, amin, hasTopDb, topDb, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> dctIiMatrix(int nMfcc, int nMels) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_DCT_II_MATRIX.invokeExact(
                    nMfcc, nMels, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_DCT_II_MATRIX.invokeExact(
                    nMfcc, nMels, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<MfccOutput> mfcc(
            float[] signal,
            float sampleRate,
            int nFft,
            int hopLength,
            int nMels,
            int nMfcc,
            float fMin,
            float fMax,
            int melScale,
            boolean hasTopDb,
            float topDb) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sigSeg = signal == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, signal);
            long sigLen = signal == null ? 0L : signal.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outFrames = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAudio.SYNOP_AUDIO_MFCC.invokeExact(
                    sigSeg, sigLen, sampleRate, nFft, hopLength, nMels, nMfcc,
                    fMin, fMax, melScale, hasTopDb, topDb,
                    MemorySegment.NULL, 0L, outLen, outFrames);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new MfccOutput(new float[0], outFrames.get(ValueLayout.JAVA_INT, 0L)));
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_MFCC.invokeExact(
                    sigSeg, sigLen, sampleRate, nFft, hopLength, nMels, nMfcc,
                    fMin, fMax, melScale, hasTopDb, topDb,
                    outBuf, len, outLen, outFrames);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MfccOutput(
                    outBuf.toArray(ValueLayout.JAVA_FLOAT),
                    outFrames.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> computeDeltas(
            float[] feats, int nFrames, int featDim, int winLength) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment fSeg = feats == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, feats);
            long fLen = feats == null ? 0L : feats.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_COMPUTE_DELTAS.invokeExact(
                    fSeg, fLen, nFrames, featDim, winLength, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_COMPUTE_DELTAS.invokeExact(
                    fSeg, fLen, nFrames, featDim, winLength, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> griffinLim(
            float[] magnitude,
            int nFrames,
            int nFft,
            int hopLength,
            int nIter,
            float momentum,
            long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment mSeg = magnitude == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, magnitude);
            long mLen = magnitude == null ? 0L : magnitude.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_GRIFFIN_LIM.invokeExact(
                    mSeg, mLen, nFrames, nFft, hopLength, nIter, momentum, seed,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_GRIFFIN_LIM.invokeExact(
                    mSeg, mLen, nFrames, nFft, hopLength, nIter, momentum, seed,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> resampleSinc(
            float[] signal,
            int origFreq,
            int newFreq,
            int lowpassFilterWidth,
            float rolloff,
            float kaiserBeta) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sSeg = signal == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, signal);
            long sLen = signal == null ? 0L : signal.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_RESAMPLE_SINC.invokeExact(
                    sSeg, sLen, origFreq, newFreq, lowpassFilterWidth, rolloff, kaiserBeta,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_RESAMPLE_SINC.invokeExact(
                    sSeg, sLen, origFreq, newFreq, lowpassFilterWidth, rolloff, kaiserBeta,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> preemphasis(float[] signal, float coeff) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sSeg = signal == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, signal);
            long sLen = signal == null ? 0L : signal.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_PREEMPHASIS.invokeExact(
                    sSeg, sLen, coeff, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_PREEMPHASIS.invokeExact(
                    sSeg, sLen, coeff, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<int[]> muLawEncode(float[] signal, int quantizationChannels) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sSeg = signal == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, signal);
            long sLen = signal == null ? 0L : signal.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_MU_LAW_ENCODE.invokeExact(
                    sSeg, sLen, quantizationChannels, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new int[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_INT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_MU_LAW_ENCODE.invokeExact(
                    sSeg, sLen, quantizationChannels, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_INT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> muLawDecode(int[] codes, int quantizationChannels) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cSeg = codes == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, codes);
            long cLen = codes == null ? 0L : codes.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_MU_LAW_DECODE.invokeExact(
                    cSeg, cLen, quantizationChannels, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_MU_LAW_DECODE.invokeExact(
                    cSeg, cLen, quantizationChannels, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> specAugment(
            float[] spec,
            int nFrames,
            int nBins,
            int freqMaskParam,
            int numFreqMasks,
            int timeMaskParam,
            int numTimeMasks,
            float maskValue,
            long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sSeg = spec == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, spec);
            long sLen = spec == null ? 0L : spec.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_SPEC_AUGMENT.invokeExact(
                    sSeg, sLen, nFrames, nBins, freqMaskParam, numFreqMasks,
                    timeMaskParam, numTimeMasks, maskValue, seed,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_SPEC_AUGMENT.invokeExact(
                    sSeg, sLen, nFrames, nBins, freqMaskParam, numFreqMasks,
                    timeMaskParam, numTimeMasks, maskValue, seed,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> specAugmentBatch(
            float[] specs,
            int batch,
            int nFrames,
            int nBins,
            int timeWarpW,
            int freqMaskParam,
            int numFreqMasks,
            int timeMaskParam,
            int numTimeMasks,
            float maskValue,
            long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sSeg = specs == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, specs);
            long sLen = specs == null ? 0L : specs.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_SPEC_AUGMENT_BATCH.invokeExact(
                    sSeg, sLen, batch, nFrames, nBins, timeWarpW,
                    freqMaskParam, numFreqMasks, timeMaskParam, numTimeMasks,
                    maskValue, seed, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_SPEC_AUGMENT_BATCH.invokeExact(
                    sSeg, sLen, batch, nFrames, nBins, timeWarpW,
                    freqMaskParam, numFreqMasks, timeMaskParam, numTimeMasks,
                    maskValue, seed, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> cmvnNormalize(
            float[] feats, int batch, int nFrames, int featDim, boolean normVar, float eps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment fSeg = feats == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, feats);
            long fLen = feats == null ? 0L : feats.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_CMVN_NORMALIZE.invokeExact(
                    fSeg, fLen, batch, nFrames, featDim, normVar, eps,
                    MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_CMVN_NORMALIZE.invokeExact(
                    fSeg, fLen, batch, nFrames, featDim, normVar, eps,
                    outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<float[]> pitchShiftWaveform(
            float[] signal, int sampleRate, float nSteps, StftConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment sSeg = signal == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, signal);
            long sLen = signal == null ? 0L : signal.length;
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toNative(arena);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAudio.SYNOP_AUDIO_PITCH_SHIFT_WAVEFORM.invokeExact(
                    sSeg, sLen, sampleRate, nSteps, cfgSeg, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeAudio.SYNOP_AUDIO_PITCH_SHIFT_WAVEFORM.invokeExact(
                    sSeg, sLen, sampleRate, nSteps, cfgSeg, outBuf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ComplexSpectrogram> timeStretchComplex(
            double[] real, double[] imag, int nFrames, int nBins, int hopLength, float rate) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rSeg = real == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, real);
            MemorySegment iSeg = imag == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, imag);
            long specLen = real == null ? 0L : real.length;
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outFrames = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAudio.SYNOP_AUDIO_TIME_STRETCH_COMPLEX.invokeExact(
                    rSeg, iSeg, specLen, nFrames, nBins, hopLength, rate,
                    MemorySegment.NULL, MemorySegment.NULL, 0L, outLen, outFrames);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new ComplexSpectrogram(
                        new double[0], new double[0], outFrames.get(ValueLayout.JAVA_INT, 0L), nBins));
            }
            MemorySegment outR = arena.allocate(ValueLayout.JAVA_DOUBLE, len);
            MemorySegment outI = arena.allocate(ValueLayout.JAVA_DOUBLE, len);
            status = (int) NativeAudio.SYNOP_AUDIO_TIME_STRETCH_COMPLEX.invokeExact(
                    rSeg, iSeg, specLen, nFrames, nBins, hopLength, rate,
                    outR, outI, len, outLen, outFrames);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ComplexSpectrogram(
                    outR.toArray(ValueLayout.JAVA_DOUBLE),
                    outI.toArray(ValueLayout.JAVA_DOUBLE),
                    outFrames.get(ValueLayout.JAVA_INT, 0L),
                    nBins));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<RnntLossOutput> rnntLossFwdBwd(
            Tensor logits, int[] targets, int[] logitLens, int[] targetLens, int blankId) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment tSeg = targets == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, targets);
            long tLen = targets == null ? 0L : targets.length;
            MemorySegment llSeg = logitLens == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, logitLens);
            long batch = logitLens == null ? 0L : logitLens.length;
            MemorySegment tlSeg = targetLens == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, targetLens);
            MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_FLOAT);
            MemorySegment outGrad = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAudio.SYNOP_AUDIO_RNNT_LOSS_FWD_BWD.invokeExact(
                    AudioTensorBridge.unwrap(logits),
                    tSeg, tLen, llSeg, batch, tlSeg, blankId, outLoss, outGrad);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RnntLossOutput(
                    outLoss.get(ValueLayout.JAVA_FLOAT, 0L),
                    AudioTensorBridge.wrap(outGrad.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 4. Full 42-Symbol Audio Catalog (1 function)
    // =========================================================================

    public static SynopResult<AudioCatalog> catalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeAudio.AUDIO_CATALOG_LAYOUT);
            int status = (int) NativeAudio.SYNOP_AUDIO_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new AudioCatalog(
                    (int) NativeAudio.VH_CAT_PUB_USE_SYMBOL_COUNT.get(out, 0L),
                    (int) NativeAudio.VH_CAT_DSP_FN_COUNT.get(out, 0L),
                    (int) NativeAudio.VH_CAT_FRONTEND_COUNT.get(out, 0L),
                    (int) NativeAudio.VH_CAT_MODEL_COUNT.get(out, 0L),
                    (int) NativeAudio.VH_CAT_CMVN_TRANSFORM_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_GRIFFIN_LIM_VOCODER_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_LOG_MEL_FRONTEND_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_MFCC_FRONTEND_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_MU_LAW_CODEC_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_PITCH_SHIFT_TRANSFORM_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_SINC_RESAMPLER_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_SPEC_AUGMENT_TRANSFORM_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_SPECTROGRAM_CONTROLLER_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_TIME_STRETCH_TRANSFORM_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_CONFORMER_BLOCK_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_FSQ_QUANTIZER_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_RVQ_BYTES.get(out, 0L),
                    (int) NativeAudio.VH_CAT_RNNT_MODEL_BYTES.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
