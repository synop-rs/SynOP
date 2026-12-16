import {
  native,
  type BitPackedResult,
  type DTypeInfo,
  type FloatSpecInfo,
  type NativePhiloxRngHandle,
  type Nvfp4TwoLevelScales,
  type QuantBlockSpecInfo,
  type QuantSliceVerdict,
  type QuantizedBlockResult,
  type RngDomainMap,
} from "./native.js";
import type {
  Complex128Pair,
  DTypeCodecCatalog,
  FloatSpecLimitsInfo,
} from "./native_wave_a.js";

export type {
  BitPackedResult,
  Complex128Pair,
  DTypeCodecCatalog,
  DTypeInfo,
  FloatSpecInfo,
  FloatSpecLimitsInfo,
  Nvfp4TwoLevelScales,
  QuantBlockSpecInfo,
  QuantSliceVerdict,
  QuantizedBlockResult,
  RngDomainMap,
};

const toF32 = (v: Float32Array | readonly number[]): Float32Array =>
  v instanceof Float32Array ? v : Float32Array.from(v);

const toF64 = (v: Float64Array | readonly number[]): Float64Array =>
  v instanceof Float64Array ? v : Float64Array.from(v);

const _rawDomains = native.dtypeRngDomains();
export const RngDomain = Object.freeze({
  WEIGHT_INIT: _rawDomains.weightInit,
  DROPOUT: _rawDomains.dropout,
  DIFFUSION_INIT: _rawDomains.diffusionInit,
  DIFFUSION_STEP: _rawDomains.diffusionStep,
  DIFFUSION_TIMESTEP: _rawDomains.diffusionTimestep,
  DLM_CORRUPT: _rawDomains.dlmCorrupt,
  DLM_SAMPLE: _rawDomains.dlmSample,
  DLM_REMASK: _rawDomains.dlmRemask,
  TOKEN_SAMPLE: _rawDomains.tokenSample,
  SPEC_VERIFY: _rawDomains.specVerify,
  DATA_SHUFFLE: _rawDomains.dataShuffle,
  SKETCH_LINALG: _rawDomains.sketchLinalg,
  TELEMETRY: _rawDomains.telemetry,
});

export function allDTypeNames(): string[] {
  return native.dtypeAllNames();
}

export function dtypeInfo(name: string): DTypeInfo {
  return native.dtypeInfo(name);
}

export function classifyCast(src: string, dst: string): string {
  return native.dtypeClassifyCast(src, dst);
}

export function floatSpecInfo(preset: string): FloatSpecInfo {
  return native.dtypeFloatSpecInfo(preset);
}

export function softfloatRoundtripF32(
  preset: string,
  values: Float32Array | readonly number[],
  rounding?: string,
): Float32Array {
  return native.dtypeSoftfloatRoundtripF32(preset, toF32(values), rounding ?? null);
}

export function allQuantSchemes(): string[] {
  return native.dtypeAllQuantSchemes();
}

export function quantBlockSpec(scheme: string): QuantBlockSpecInfo {
  return native.dtypeQuantBlockSpec(scheme);
}

export function quantizeBlockF32(
  scheme: string,
  values: Float32Array | readonly number[],
): QuantizedBlockResult {
  return native.dtypeQuantizeBlockF32(scheme, toF32(values));
}

export function dequantizeBlockF32(
  scheme: string,
  data: Buffer,
  scales: Float32Array | readonly number[],
  numel: number,
): Float32Array {
  return native.dtypeDequantizeBlockF32(scheme, data, toF32(scales), numel);
}

export function quantizedDotF32(
  scheme: string,
  data: Buffer,
  scales: Float32Array | readonly number[],
  rhs: Float32Array | readonly number[],
): number {
  return native.dtypeQuantizedDotF32(scheme, data, toF32(scales), toF32(rhs));
}

export function validateQuantSlice(
  scheme: string,
  innerOffset: number,
  innerLen: number,
  allowLazyDequant = true,
): QuantSliceVerdict {
  return native.dtypeValidateQuantSlice(scheme, innerOffset, innerLen, allowLazyDequant);
}

export function packBitpacked1(
  values: Float32Array | readonly number[],
  threshold = 0.5,
): BitPackedResult {
  return native.dtypePackBitpacked1(toF32(values), threshold);
}

export function unpackBitpacked1(words: readonly bigint[], numBits: number): Float32Array {
  return native.dtypeUnpackBitpacked1([...words], numBits);
}

export function iterActiveBits(word: bigint): number[] {
  return native.dtypeIterActiveBits(word);
}

export function surrogateGrad(
  kind: string,
  x: number,
  opts?: { alpha?: number; threshold?: number },
): number {
  return native.dtypeSurrogateGrad(kind, x, opts?.alpha ?? null, opts?.threshold ?? null);
}

export function computeFp8Scale(amax: number, targetDtype: string, marginExp2 = 0): number {
  return native.dtypeComputeFp8Scale(amax, targetDtype, marginExp2);
}

export function computeNvfp4TwoLevelScales(
  tensorAmax: number,
  blockAmax: number,
): Nvfp4TwoLevelScales {
  return native.dtypeComputeNvfp4TwoLevelScales(tensorAmax, blockAmax);
}

export function reduceAmaxHistory(
  history: Float32Array | readonly number[],
  algo = "max",
  emaDecay = 0.9,
): number {
  return native.dtypeReduceAmaxHistory(toF32(history), algo, emaDecay);
}

export function castDenseBytes(src: Buffer, srcDtype: string, dstDtype: string): Buffer {
  return native.dtypeCastDenseBytes(src, srcDtype, dstDtype);
}

export function encodeFp4E2m1X2(src: Float32Array | readonly number[]): Buffer {
  return native.dtypeEncodeFp4E2M1X2(toF32(src));
}

export function decodeFp4E2m1X2(src: Buffer): Float32Array {
  return native.dtypeDecodeFp4E2M1X2(src);
}

export function philox4x32Block(seed: bigint, domain = 0n, blockIdx = 0n): number[] {
  return native.dtypePhilox4X32Block(seed, domain, blockIdx);
}

export function complexMulF64(
  aRe: number,
  aIm: number,
  bRe: number,
  bIm: number,
): Complex128Pair {
  return native.dtypeComplexMulF64(aRe, aIm, bRe, bIm);
}

export function validateQuantInnerDim(scheme: string, innerDim: number): boolean {
  return native.dtypeValidateQuantInnerDim(scheme, innerDim);
}

export function readDenseElemC128(
  buf: Buffer | Uint8Array,
  dtype: string,
  idx: number,
): Complex128Pair {
  const b = Buffer.isBuffer(buf) ? buf : Buffer.from(buf);
  return native.dtypeReadDenseElemC128(b, dtype, idx);
}

export function writeDenseElemC128(dtype: string, re: number, im: number): Buffer {
  return native.dtypeWriteDenseElemC128(dtype, re, im);
}

export function customQuantExists(id: number): boolean {
  return native.dtypeCustomQuantExists(id);
}

export function dtypeCategory(dtype: string): string {
  return native.dtypeCategory(dtype);
}

export function floatSpecLimits(preset: string): FloatSpecLimitsInfo {
  return native.dtypeFloatSpecLimits(preset);
}

export function validateSliceF32(values: Float32Array | readonly number[]): void {
  native.dtypeValidateSliceF32(toF32(values));
}

export function validateSliceF64(values: Float64Array | readonly number[]): void {
  native.dtypeValidateSliceF64(toF64(values));
}

export function finiteF32(v: number): number {
  return native.dtypeFiniteF32(v);
}

export function finiteF64(v: number): number {
  return native.dtypeFiniteF64(v);
}

export function positiveF32(v: number): number {
  return native.dtypePositiveF32(v);
}

export function nonNegativeF32(v: number): number {
  return native.dtypeNonNegativeF32(v);
}

export function unitIntervalF32(v: number): number {
  return native.dtypeUnitIntervalF32(v);
}

export function logProbF32(v: number): number {
  return native.dtypeLogProbF32(v);
}

export function dtypeCodecCatalog(): DTypeCodecCatalog {
  return native.dtypeCodecCatalog();
}

const PHILOX_WRAP = Symbol("synop.dtype.philoxWrap");

export class PhiloxRng {
  readonly #handle: NativePhiloxRngHandle;

  constructor(seed: bigint, domain?: bigint);
  /** @internal */
  constructor(handle: NativePhiloxRngHandle, token: typeof PHILOX_WRAP);
  constructor(
    seedOrHandle: bigint | NativePhiloxRngHandle,
    domainOrToken?: bigint | typeof PHILOX_WRAP,
  ) {
    if (domainOrToken === PHILOX_WRAP) {
      this.#handle = seedOrHandle as NativePhiloxRngHandle;
    } else {
      this.#handle = new native.NativePhiloxRng(
        seedOrHandle as bigint,
        domainOrToken ?? RngDomain.WEIGHT_INIT,
      );
    }
  }

  nextU32(): number {
    return this.#handle.nextU32();
  }

  nextUniformF32(count: number): Float32Array {
    return this.#handle.nextUniformF32(count);
  }

  nextNormalF32(count: number): Float32Array {
    return this.#handle.nextNormalF32(count);
  }

  fork(subTag: bigint | number): PhiloxRng {
    return new PhiloxRng(this.#handle.fork(BigInt(subTag)), PHILOX_WRAP);
  }

  nextU64(): bigint {
    return this.#handle.nextU64();
  }

  nextUnitF32(): number {
    return this.#handle.nextUnitF32();
  }

  nextOpen01F32(): number {
    return this.#handle.nextOpen01F32();
  }

  nextUnitF64(): number {
    return this.#handle.nextUnitF64();
  }

  nextOpen01F64(): number {
    return this.#handle.nextOpen01F64();
  }

  nextRademacherF64(): number {
    return this.#handle.nextRademacherF64();
  }

  nextBoundedU32(bound: number): number {
    return this.#handle.nextBoundedU32(bound);
  }

  nextBoundedU64(bound: bigint | number): bigint {
    return this.#handle.nextBoundedU64(BigInt(bound));
  }

  shuffleIndices(n: number): number[] {
    return this.#handle.shuffleIndices(n);
  }
}
