import {
  native,
  type MfccResult,
  type NativeFsqQuantizerHandle,
  type NativeResidualVectorQuantizerHandle,
  type NativeRnntTransducerModelHandle,
  type NativeSpectrogramControllerHandle,
  type NativeUnaryLayerHandle,
  type StftResult,
} from "./native.js";
import type {
  AudioRuntimeCatalog,
  NativeCmvnTransformHandle,
  NativeGriffinLimVocoderHandle,
  NativeLogMelFrontendHandle,
  NativeMfccFrontendHandle,
  NativeMuLawCodecHandle,
  NativePitchShiftTransformHandle,
  NativeSincResamplerHandle,
  NativeSpecAugmentTransformHandle,
  NativeTimeStretchTransformHandle,
  TimeStretchResult,
} from "./native_wave_b.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export type { AudioRuntimeCatalog, MfccResult, StftResult, TimeStretchResult };

function toF32(v: Float32Array | readonly number[]): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

function toF64(v: Float64Array | readonly number[]): Float64Array {
  return v instanceof Float64Array ? v : Float64Array.from(v);
}

export function stft(
  signal: Float32Array | readonly number[],
  nFft: number,
  hopLength: number,
  window: "hann" | "hamming" | "blackman" | "rectangular" = "hann",
): StftResult {
  return native.audioStft(toF32(signal), nFft, hopLength, window);
}

export function stftEx(
  signal: Float32Array | readonly number[],
  nFft: number,
  hopLength: number,
  opts?: {
    window?: "hann" | "hamming" | "blackman" | "rectangular";
    center?: boolean;
    padMode?: "reflect" | "constant";
    normalized?: boolean;
  },
): StftResult {
  return native.audioStftEx(
    toF32(signal),
    nFft,
    hopLength,
    opts?.window ?? null,
    opts?.center ?? null,
    opts?.padMode ?? null,
    opts?.normalized ?? null,
  );
}

export function istft(
  real: Float64Array | readonly number[],
  imag: Float64Array | readonly number[],
  numFrames: number,
  nFft: number,
  hopLength: number,
  window: "hann" | "hamming" | "blackman" | "rectangular" = "hann",
): Float32Array {
  return native.audioIstft(toF64(real), toF64(imag), numFrames, nFft, hopLength, window);
}

export function istftEx(
  real: Float64Array | readonly number[],
  imag: Float64Array | readonly number[],
  numFrames: number,
  nFft: number,
  hopLength: number,
  opts?: {
    window?: "hann" | "hamming" | "blackman" | "rectangular";
    center?: boolean;
    padMode?: "reflect" | "constant";
    normalized?: boolean;
    origLen?: number;
  },
): Float32Array {
  return native.audioIstftEx(
    toF64(real),
    toF64(imag),
    numFrames,
    nFft,
    hopLength,
    opts?.window ?? null,
    opts?.center ?? null,
    opts?.padMode ?? null,
    opts?.normalized ?? null,
    opts?.origLen ?? null,
  );
}

export function stftBatch(
  signals: Float32Array | readonly number[],
  batch: number,
  sigLen: number,
  nFft: number,
  hopLength: number,
  opts?: {
    window?: "hann" | "hamming" | "blackman" | "rectangular";
    center?: boolean;
    padMode?: "reflect" | "constant";
    normalized?: boolean;
  },
): StftResult {
  return native.audioStftBatch(
    toF32(signals),
    batch,
    sigLen,
    nFft,
    hopLength,
    opts?.window ?? null,
    opts?.center ?? null,
    opts?.padMode ?? null,
    opts?.normalized ?? null,
  );
}

export function istftBatch(
  real: Float64Array | readonly number[],
  imag: Float64Array | readonly number[],
  batch: number,
  nFrames: number,
  nFft: number,
  hopLength: number,
  opts?: {
    window?: "hann" | "hamming" | "blackman" | "rectangular";
    center?: boolean;
    padMode?: "reflect" | "constant";
    normalized?: boolean;
    origLen?: number;
  },
): Float32Array {
  return native.audioIstftBatch(
    toF64(real),
    toF64(imag),
    batch,
    nFrames,
    nFft,
    hopLength,
    opts?.window ?? null,
    opts?.center ?? null,
    opts?.padMode ?? null,
    opts?.normalized ?? null,
    opts?.origLen ?? null,
  );
}

export function melFilterbank(
  sampleRate: number,
  nFft: number,
  nMels: number,
  opts?: { fMin?: number; fMax?: number; scale?: "htk" | "slaney"; slaneyNorm?: boolean },
): Float32Array {
  return native.audioMelFilterbank(
    sampleRate,
    nFft,
    nMels,
    opts?.fMin ?? null,
    opts?.fMax ?? null,
    opts?.scale ?? null,
    opts?.slaneyNorm ?? null,
  );
}

export function melFilterbankMatrix(
  sampleRate: number,
  nFft: number,
  nMels: number,
  opts?: { fMin?: number; fMax?: number },
): Float32Array {
  return native.audioMelFilterbankMatrix(
    sampleRate,
    nFft,
    nMels,
    opts?.fMin ?? null,
    opts?.fMax ?? null,
  );
}

export function dctIiMatrix(nMfcc: number, nMels: number): Float32Array {
  return native.audioDctIiMatrix(nMfcc, nMels);
}

export function preemphasis(signal: Float32Array | readonly number[], coeff?: number): Float32Array {
  return native.audioPreemphasis(toF32(signal), coeff ?? null);
}

export function logMelSpectrogram(
  signal: Float32Array | readonly number[],
  opts?: { sampleRate?: number; nFft?: number; hopLength?: number; nMels?: number; eps?: number },
): Tensor {
  return wrapNativeTensor(
    native.audioLogMelSpectrogram(
      toF32(signal),
      opts?.sampleRate ?? null,
      opts?.nFft ?? null,
      opts?.hopLength ?? null,
      opts?.nMels ?? null,
      opts?.eps ?? null,
    ),
  );
}

export function amplitudeToDb(
  data: Float32Array | readonly number[],
  opts?: { kind?: "power" | "magnitude"; amin?: number; topDb?: number },
): Float32Array {
  return native.audioAmplitudeToDb(
    toF32(data),
    opts?.kind ?? null,
    opts?.amin ?? null,
    opts?.topDb ?? null,
  );
}

export function mfcc(
  signal: Float32Array | readonly number[],
  opts?: {
    sampleRate?: number;
    nFft?: number;
    hopLength?: number;
    nMels?: number;
    nMfcc?: number;
    scale?: "htk" | "slaney";
  },
): MfccResult {
  return native.audioMfcc(
    toF32(signal),
    opts?.sampleRate ?? null,
    opts?.nFft ?? null,
    opts?.hopLength ?? null,
    opts?.nMels ?? null,
    opts?.nMfcc ?? null,
    opts?.scale ?? null,
  );
}

export function computeDeltas(
  feats: Float32Array | readonly number[],
  nFrames: number,
  featDim: number,
  winLength = 5,
): Float32Array {
  return native.audioComputeDeltas(toF32(feats), nFrames, featDim, winLength);
}

export function specAugment(
  spec: Float32Array | readonly number[],
  nFrames: number,
  nBins: number,
  freqMaskParam: number,
  numFreqMasks: number,
  timeMaskParam: number,
  numTimeMasks: number,
  opts?: { maskValue?: number; seed?: bigint | number },
): Float32Array {
  return native.audioSpecAugment(
    toF32(spec),
    nFrames,
    nBins,
    freqMaskParam,
    numFreqMasks,
    timeMaskParam,
    numTimeMasks,
    opts?.maskValue ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
  );
}

export function specAugmentBatch(
  specs: Float32Array | readonly number[],
  batch: number,
  nFrames: number,
  nBins: number,
  freqMaskParam: number,
  numFreqMasks: number,
  timeMaskParam: number,
  numTimeMasks: number,
  opts?: { maskValue?: number; seed?: bigint | number; timeWarpW?: number },
): Float32Array {
  return native.audioSpecAugmentBatch(
    toF32(specs),
    batch,
    nFrames,
    nBins,
    freqMaskParam,
    numFreqMasks,
    timeMaskParam,
    numTimeMasks,
    opts?.maskValue ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
    opts?.timeWarpW ?? null,
  );
}

export function cmvnNormalize(
  feats: Float32Array | readonly number[],
  batch: number,
  nFrames: number,
  featDim: number,
  opts?: { normVar?: boolean; eps?: number },
): Float32Array {
  return native.audioCmvnNormalize(
    toF32(feats),
    batch,
    nFrames,
    featDim,
    opts?.normVar ?? null,
    opts?.eps ?? null,
  );
}

export function griffinLim(
  magnitude: Float32Array | readonly number[],
  nFrames: number,
  nFft: number,
  hopLength: number,
  opts?: { nIter?: number; momentum?: number; seed?: bigint | number },
): Float32Array {
  return native.audioGriffinLim(
    toF32(magnitude),
    nFrames,
    nFft,
    hopLength,
    opts?.nIter ?? null,
    opts?.momentum ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
  );
}

export function resampleSinc(
  signal: Float32Array | readonly number[],
  origFreq: number,
  newFreq: number,
  opts?: { lowpassFilterWidth?: number; rolloff?: number; kaiserBeta?: number },
): Float32Array {
  return native.audioResampleSinc(
    toF32(signal),
    origFreq,
    newFreq,
    opts?.lowpassFilterWidth ?? null,
    opts?.rolloff ?? null,
    opts?.kaiserBeta ?? null,
  );
}

export function pitchShiftWaveform(
  signal: Float32Array | readonly number[],
  sampleRate: number,
  nSteps: number,
  opts?: { nFft?: number; hopLength?: number },
): Float32Array {
  return native.audioPitchShiftWaveform(
    toF32(signal),
    sampleRate,
    nSteps,
    opts?.nFft ?? null,
    opts?.hopLength ?? null,
  );
}

export function timeStretchComplex(
  real: Float64Array | readonly number[],
  imag: Float64Array | readonly number[],
  nFrames: number,
  nBins: number,
  hopLength: number,
  rate: number,
): TimeStretchResult {
  return native.audioTimeStretchComplex(
    toF64(real),
    toF64(imag),
    nFrames,
    nBins,
    hopLength,
    rate,
  );
}

export function muLawEncode(
  signal: Float32Array | readonly number[],
  quantizationChannels = 256,
): number[] {
  return native.audioMuLawEncode(toF32(signal), quantizationChannels);
}

export function muLawDecode(codes: readonly number[], quantizationChannels = 256): Float32Array {
  return native.audioMuLawDecode([...codes], quantizationChannels);
}

export function rnntLossFwdBwd(
  logits: Tensor,
  targets: readonly number[],
  logitLens: readonly number[],
  targetLens: readonly number[],
  blankId?: number,
): { loss: number; grad: Tensor } {
  const res = native.audioRnntLossFwdBwd(
    unwrapNativeTensor(logits),
    [...targets],
    [...logitLens],
    [...targetLens],
    blankId ?? null,
  );
  return { loss: res.loss, grad: wrapNativeTensor(res.grad()) };
}

export function audioRuntimeCatalog(): AudioRuntimeCatalog {
  return native.audioRuntimeCatalog();
}

export class LogMelFrontend {
  readonly #inner: NativeLogMelFrontendHandle;
  constructor(opts?: {
    sampleRate?: number;
    nFft?: number;
    hopLength?: number;
    nMels?: number;
    eps?: number;
  }) {
    if (opts && typeof (opts as unknown as NativeLogMelFrontendHandle).extract === "function") {
      this.#inner = opts as unknown as NativeLogMelFrontendHandle;
    } else {
      this.#inner = new native.NativeLogMelFrontend(
        opts?.sampleRate ?? null,
        opts?.nFft ?? null,
        opts?.hopLength ?? null,
        opts?.nMels ?? null,
        opts?.eps ?? null,
      );
    }
  }
  static whisperDefault(): LogMelFrontend {
    return new LogMelFrontend(native.NativeLogMelFrontend.whisperDefault() as never);
  }
  extract(pcm: Float32Array | readonly number[]): Tensor {
    return wrapNativeTensor(this.#inner.extract(toF32(pcm)));
  }
}

export class MfccFrontend {
  readonly #inner: NativeMfccFrontendHandle;
  private constructor(h: NativeMfccFrontendHandle) {
    this.#inner = h;
  }
  static speech16k(): MfccFrontend {
    return new MfccFrontend(native.NativeMfccFrontend.speech16K());
  }
  static speech16K(): MfccFrontend {
    return MfccFrontend.speech16k();
  }
  get outDim(): number {
    return this.#inner.outDim;
  }
  extract(waveform: Float32Array | readonly number[]): Tensor {
    return wrapNativeTensor(this.#inner.extract(toF32(waveform)));
  }
}

export class SpecAugmentTransform {
  readonly #inner: NativeSpecAugmentTransformHandle;
  constructor(opts?: {
    freqMaskParam?: number;
    numFreqMasks?: number;
    timeMaskParam?: number;
    numTimeMasks?: number;
    maskValue?: number;
  }) {
    this.#inner = new native.NativeSpecAugmentTransform(
      opts?.freqMaskParam ?? null,
      opts?.numFreqMasks ?? null,
      opts?.timeMaskParam ?? null,
      opts?.numTimeMasks ?? null,
      opts?.maskValue ?? null,
    );
  }
  apply(spec: Tensor, seed?: bigint | number): Tensor {
    return wrapNativeTensor(
      this.#inner.apply(unwrapNativeTensor(spec), seed === undefined ? null : BigInt(seed)),
    );
  }
}

export class GriffinLimVocoder {
  readonly #inner: NativeGriffinLimVocoderHandle;
  constructor(opts?: { nFft?: number; hopLength?: number; nIter?: number; momentum?: number }) {
    this.#inner = new native.NativeGriffinLimVocoder(
      opts?.nFft ?? null,
      opts?.hopLength ?? null,
      opts?.nIter ?? null,
      opts?.momentum ?? null,
    );
  }
  synthesize(
    magnitude: Float32Array | readonly number[],
    nFrames: number,
    seed?: bigint | number,
  ): Float32Array {
    return this.#inner.synthesize(
      toF32(magnitude),
      nFrames,
      seed === undefined ? null : BigInt(seed),
    );
  }
}

export class SincResampler {
  readonly #inner: NativeSincResamplerHandle;
  constructor(origFreq: number, newFreq: number) {
    this.#inner = new native.NativeSincResampler(origFreq, newFreq);
  }
  resample(signal: Float32Array | readonly number[]): Float32Array {
    return this.#inner.resample(toF32(signal));
  }
}

export class MuLawCodec {
  readonly #inner: NativeMuLawCodecHandle;
  constructor(quantizationChannels?: number) {
    this.#inner = new native.NativeMuLawCodec(quantizationChannels ?? null);
  }
  encode(signal: Float32Array | readonly number[]): number[] {
    return this.#inner.encode(toF32(signal));
  }
  decode(codes: readonly number[]): Float32Array {
    return this.#inner.decode([...codes]);
  }
}

export class CmvnTransform {
  readonly #inner: NativeCmvnTransformHandle;
  constructor(opts?: { normVar?: boolean; eps?: number }) {
    this.#inner = new native.NativeCmvnTransform(opts?.normVar ?? null, opts?.eps ?? null);
  }
  apply(feats: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.apply(unwrapNativeTensor(feats)));
  }
}

export class PitchShiftTransform {
  readonly #inner: NativePitchShiftTransformHandle;
  constructor(opts?: { sampleRate?: number; nFft?: number; hopLength?: number }) {
    this.#inner = new native.NativePitchShiftTransform(
      opts?.sampleRate ?? null,
      opts?.nFft ?? null,
      opts?.hopLength ?? null,
    );
  }
  shift(waveform: Float32Array | readonly number[], nSteps: number): Float32Array {
    return this.#inner.shift(toF32(waveform), nSteps);
  }
}

export class TimeStretchTransform {
  readonly #inner: NativeTimeStretchTransformHandle;
  constructor(hopLength?: number) {
    this.#inner = new native.NativeTimeStretchTransform(hopLength ?? null);
  }
  stretch(
    real: Float64Array | readonly number[],
    imag: Float64Array | readonly number[],
    nFrames: number,
    nBins: number,
    rate: number,
  ): TimeStretchResult {
    return this.#inner.stretch(toF64(real), toF64(imag), nFrames, nBins, rate);
  }
}

export class SpectrogramController {
  readonly #inner: NativeSpectrogramControllerHandle;
  constructor(opts?: {
    nFft?: number;
    hopLength?: number;
    power?: number;
    window?: "hann" | "hamming" | "blackman" | "rectangular";
    center?: boolean;
    padMode?: "reflect" | "constant";
    normalized?: boolean;
  }) {
    this.#inner = new native.NativeSpectrogramController(
      opts?.nFft ?? null,
      opts?.hopLength ?? null,
      opts?.power ?? null,
      opts?.window ?? null,
      opts?.center ?? null,
      opts?.padMode ?? null,
      opts?.normalized ?? null,
    );
  }
  spectrogramBatch(
    waveforms: Float32Array | readonly number[],
    batch: number,
    sigLen: number,
  ): Tensor {
    return wrapNativeTensor(this.#inner.spectrogramBatch(toF32(waveforms), batch, sigLen));
  }
}

export class ConformerBlock {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    dModel: number,
    numHeads: number,
    ffnHidden: number,
    opts?: { convKernel?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeConformerBlock(
      dModel,
      numHeads,
      ffnHidden,
      opts?.convKernel ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class RnntTransducerModel {
  readonly #inner: NativeRnntTransducerModelHandle;
  constructor(
    dModel: number,
    jointDim: number,
    vocabSize: number,
    opts?: { blankId?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeRnntTransducerModel(
      dModel,
      jointDim,
      vocabSize,
      opts?.blankId ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forwardJoint(
    encFrames: Tensor,
    predTokens: readonly number[],
    batch: number,
    uLen: number,
  ): Tensor {
    return wrapNativeTensor(
      this.#inner.forwardJoint(unwrapNativeTensor(encFrames), [...predTokens], batch, uLen),
    );
  }
  greedyDecode(encFrames: Tensor, maxSymbolsPerStep = 4): number[] {
    return this.#inner.greedyDecode(unwrapNativeTensor(encFrames), maxSymbolsPerStep);
  }
}

export class ResidualVectorQuantizer {
  readonly #inner: NativeResidualVectorQuantizerHandle;
  constructor(
    numQuantizers: number,
    codebookSize: number,
    dim: number,
    opts?: { emaDecay?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeResidualVectorQuantizer(
      numQuantizers,
      codebookSize,
      dim,
      opts?.emaDecay ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  quantize(
    x: Tensor,
    updateEma = false,
  ): { quantized: Tensor; codes: number[][]; commitmentLoss: number } {
    const res = this.#inner.quantize(unwrapNativeTensor(x), updateEma);
    return {
      quantized: wrapNativeTensor(res.quantized()),
      codes: res.codes,
      commitmentLoss: res.commitmentLoss,
    };
  }
  decodeCodes(codes: readonly (readonly number[])[]): Tensor {
    return wrapNativeTensor(this.#inner.decodeCodes(codes.map((r) => [...r])));
  }
}

export class FsqQuantizer {
  readonly #inner: NativeFsqQuantizerHandle;
  constructor(levels: readonly number[]) {
    this.#inner = new native.NativeFsqQuantizer([...levels]);
  }
  quantize(z: Tensor): { quantized: Tensor; codes: number[] } {
    const res = this.#inner.quantize(unwrapNativeTensor(z));
    return { quantized: wrapNativeTensor(res.quantized()), codes: res.codes };
  }
  decodeCodes(codes: readonly number[]): Tensor {
    return wrapNativeTensor(this.#inner.decodeCodes([...codes]));
  }
}
