import {
  native,
  type ComputeDispatchInfo,
  type ComputeKernelCatalog,
  type NativeGeneratorHandle,
  type SubCubicPlanInfo,
  type TdtGreedyDecodeResult,
} from "./native.js";
import type {
  EligibilityTraceUpdateResult,
  FftComplexResult,
  LogSemiringDpScanResult,
  Msa2WindowKlLossResult,
  NumericStatusInfo,
  SampleGumbelMaxResult,
} from "./native_wave_a.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export type {
  ComputeDispatchInfo,
  ComputeKernelCatalog,
  EligibilityTraceUpdateResult,
  FftComplexResult,
  LogSemiringDpScanResult,
  Msa2WindowKlLossResult,
  NumericStatusInfo,
  SampleGumbelMaxResult,
  SubCubicPlanInfo,
  TdtGreedyDecodeResult,
};

export interface FlashAttnDispatchOutput {
  output: Tensor;
  lse: Tensor;
  selectedVersion: string;
  providerName: string;
}

export interface LossGradOutput {
  loss: number;
  grad: Tensor;
}

export interface PairLossGradOutput {
  loss: number;
  grad1: Tensor;
  grad2: Tensor;
}

export interface TripletLossGradOutput {
  loss: number;
  gradAnchor: Tensor;
  gradPositive: Tensor;
  gradNegative: Tensor;
}

export interface BitpackedSpikeMatmulOutput {
  output: Tensor;
  activeSpikes: number;
}

export interface ConvBwdOutput {
  dx: Tensor;
  dw: Tensor;
  db: Tensor | null;
}

export interface LifStepExBwdOutput {
  dx: Tensor;
  dvPrev: Tensor;
  dbeta: Float32Array;
}

export interface Fp8QuantizedWeightOutput {
  wFp8: Tensor;
  scale: Tensor;
}

export interface FusedResidualRmsnormOutput {
  residual: Tensor;
  normed: Tensor;
}

export interface GroupInt4PackedOutput {
  qweight: Tensor;
  scales: Tensor;
  qzeros: Tensor | null;
}

export interface GatedDeltaProductOutput {
  out: Tensor;
  state: Tensor;
}

export interface SparseAttnOutput {
  out: Tensor;
  activeDensity: number;
}

export interface FastDctActionEncodeOutput {
  tokens: Tensor;
  coeffs: Tensor;
}

export type GgufQuantSchemeName = "q4_0" | "q8_0" | "q4_k" | "q6_k";

function toF32(v: Float32Array | readonly number[]): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

function toF64(v: Float64Array | readonly number[]): Float64Array {
  return v instanceof Float64Array ? v : Float64Array.from(v);
}

function pairTensors(pair: readonly ReturnType<typeof unwrapNativeTensor>[]): [Tensor, Tensor] {
  const [a, b] = pair;
  if (!a || !b) {
    throw new Error("expected 2 native tensors from synop-compute");
  }
  return [wrapNativeTensor(a), wrapNativeTensor(b)];
}

function tripleTensors(
  triple: readonly ReturnType<typeof unwrapNativeTensor>[],
): [Tensor, Tensor, Tensor] {
  const [a, b, c] = triple;
  if (!a || !b || !c) {
    throw new Error("expected 3 native tensors from synop-compute");
  }
  return [wrapNativeTensor(a), wrapNativeTensor(b), wrapNativeTensor(c)];
}

function quadTensors(
  quad: readonly ReturnType<typeof unwrapNativeTensor>[],
): [Tensor, Tensor, Tensor, Tensor] {
  const [a, b, c, d] = quad;
  if (!a || !b || !c || !d) {
    throw new Error("expected 4 native tensors from synop-compute");
  }
  return [wrapNativeTensor(a), wrapNativeTensor(b), wrapNativeTensor(c), wrapNativeTensor(d)];
}

/** Counter-based Philox tensor RNG (`synop_compute::Generator`). */
export class Generator {
  readonly #inner: NativeGeneratorHandle;

  constructor(seed?: bigint | number, domain?: bigint | number) {
    const s = seed === undefined ? null : BigInt(seed);
    const d = domain === undefined ? null : BigInt(domain);
    this.#inner = new native.NativeGenerator(s, d);
  }

  manualSeed(seed: bigint | number): void {
    this.#inner.manualSeed(BigInt(seed));
  }

  rand(shape: readonly number[]): Tensor {
    return wrapNativeTensor(this.#inner.rand([...shape]));
  }

  randn(shape: readonly number[]): Tensor {
    return wrapNativeTensor(this.#inner.randn([...shape]));
  }

  bernoulli(probs: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.bernoulli(unwrapNativeTensor(probs)));
  }

  multinomialRows(
    probs2d: Float32Array | readonly number[],
    rows: number,
    cols: number,
    numSamples: number,
    replacement = true,
  ): number[][] {
    return this.#inner.multinomialRows(toF32(probs2d), rows, cols, numSamples, replacement);
  }
}

export function promoteDtypes(a: string, b: string): string {
  return native.computePromoteDtypes(a, b);
}

export function resolveFlashAttnVersion(major: number, minor: number): string {
  return native.computeResolveFlashAttnVersion(major, minor);
}

export function resolveDispatch(): ComputeDispatchInfo {
  return native.computeResolveDispatch();
}

export function add(a: Tensor, b: Tensor): Tensor {
  return wrapNativeTensor(native.computeAdd(unwrapNativeTensor(a), unwrapNativeTensor(b)));
}

export function sub(a: Tensor, b: Tensor): Tensor {
  return wrapNativeTensor(native.computeSub(unwrapNativeTensor(a), unwrapNativeTensor(b)));
}

export function mul(a: Tensor, b: Tensor): Tensor {
  return wrapNativeTensor(native.computeMul(unwrapNativeTensor(a), unwrapNativeTensor(b)));
}

export function matmul(a: Tensor, b: Tensor, transposeB = false): Tensor {
  return wrapNativeTensor(
    native.computeMatmul(unwrapNativeTensor(a), unwrapNativeTensor(b), transposeB),
  );
}

export function softmax(x: Tensor): Tensor {
  return wrapNativeTensor(native.computeSoftmax(unwrapNativeTensor(x)));
}

export function logSoftmax(x: Tensor): Tensor {
  return wrapNativeTensor(native.computeLogSoftmax(unwrapNativeTensor(x)));
}

export function rmsnorm(x: Tensor, weight: Tensor, eps = 1e-5): Tensor {
  return wrapNativeTensor(
    native.computeRmsnorm(unwrapNativeTensor(x), unwrapNativeTensor(weight), eps),
  );
}

export function layernorm(x: Tensor, weight: Tensor, bias: Tensor, eps = 1e-5): Tensor {
  return wrapNativeTensor(
    native.computeLayernorm(
      unwrapNativeTensor(x),
      unwrapNativeTensor(weight),
      unwrapNativeTensor(bias),
      eps,
    ),
  );
}

export function groupnorm(
  x: Tensor,
  weight: Tensor,
  bias: Tensor,
  numGroups: number,
  eps = 1e-5,
): Tensor {
  return wrapNativeTensor(
    native.computeGroupnorm(
      unwrapNativeTensor(x),
      unwrapNativeTensor(weight),
      unwrapNativeTensor(bias),
      numGroups,
      eps,
    ),
  );
}

export function swiglu(gate: Tensor, up: Tensor): Tensor {
  return wrapNativeTensor(native.computeSwiglu(unwrapNativeTensor(gate), unwrapNativeTensor(up)));
}

export function geglu(gate: Tensor, up: Tensor): Tensor {
  return wrapNativeTensor(native.computeGeglu(unwrapNativeTensor(gate), unwrapNativeTensor(up)));
}

export function activation(x: Tensor, kind: string, alpha?: number): Tensor {
  return wrapNativeTensor(
    native.computeActivation(unwrapNativeTensor(x), kind, alpha ?? null),
  );
}

export function unaryMath(x: Tensor, op: string, p1?: number, p2?: number): Tensor {
  return wrapNativeTensor(
    native.computeUnaryMath(unwrapNativeTensor(x), op, p1 ?? null, p2 ?? null),
  );
}

export function sumDim(x: Tensor, dim: number, keepdim = false): Tensor {
  return wrapNativeTensor(native.computeSumDim(unwrapNativeTensor(x), dim, keepdim));
}

export function meanDim(x: Tensor, dim: number, keepdim = false): Tensor {
  return wrapNativeTensor(native.computeMeanDim(unwrapNativeTensor(x), dim, keepdim));
}

export function varDim(x: Tensor, dim: number, unbiased = true, keepdim = false): Tensor {
  return wrapNativeTensor(native.computeVarDim(unwrapNativeTensor(x), dim, unbiased, keepdim));
}

export function argmaxDim(x: Tensor, dim: number): Tensor {
  return wrapNativeTensor(native.computeArgmaxDim(unwrapNativeTensor(x), dim));
}

export function catDim(tensors: readonly Tensor[], dim: number): Tensor {
  return wrapNativeTensor(native.computeCatDim(tensors.map(unwrapNativeTensor), dim));
}

export function stackDim(tensors: readonly Tensor[], dim: number): Tensor {
  return wrapNativeTensor(native.computeStackDim(tensors.map(unwrapNativeTensor), dim));
}

export function sliceDim(x: Tensor, dim: number, start: number, end: number): Tensor {
  return wrapNativeTensor(native.computeSliceDim(unwrapNativeTensor(x), dim, start, end));
}

export function permuteNd(x: Tensor, order: readonly number[]): Tensor {
  return wrapNativeTensor(native.computePermuteNd(unwrapNativeTensor(x), [...order]));
}

export function cumsumDim(x: Tensor, dim: number, reverse = false): Tensor {
  return wrapNativeTensor(native.computeCumsumDim(unwrapNativeTensor(x), dim, reverse));
}

export function logsumexpDim(x: Tensor, dim: number, keepdim = false): Tensor {
  return wrapNativeTensor(native.computeLogsumexpDim(unwrapNativeTensor(x), dim, keepdim));
}

export function whereSelect(cond: Tensor, a: Tensor, b: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeWhereSelect(
      unwrapNativeTensor(cond),
      unwrapNativeTensor(a),
      unwrapNativeTensor(b),
    ),
  );
}

export function maskedFill(x: Tensor, mask: Tensor, fillVal: number): Tensor {
  return wrapNativeTensor(
    native.computeMaskedFill(unwrapNativeTensor(x), unwrapNativeTensor(mask), fillVal),
  );
}

export function trilTriu(x: Tensor, diagonal = 0, upper = false): Tensor {
  return wrapNativeTensor(native.computeTrilTriu(unwrapNativeTensor(x), diagonal, upper));
}

export function topkDim(
  x: Tensor,
  k: number,
  dim: number,
  largest = true,
): { values: Tensor; indices: Tensor } {
  const [values, indices] = pairTensors(
    native.computeTopkDim(unwrapNativeTensor(x), k, dim, largest),
  );
  return { values, indices };
}

export function sdpa(
  q: Tensor,
  k: Tensor,
  v: Tensor,
  isCausal = false,
): { output: Tensor; lse: Tensor } {
  const [output, lse] = pairTensors(
    native.computeSdpa(
      unwrapNativeTensor(q),
      unwrapNativeTensor(k),
      unwrapNativeTensor(v),
      isCausal,
    ),
  );
  return { output, lse };
}

export function flashAttnDispatch(
  q: Tensor,
  k: Tensor,
  v: Tensor,
  scale: number,
  opts?: { isCausal?: boolean; slidingWindow?: number; logitSoftcap?: number },
): FlashAttnDispatchOutput {
  const res = native.computeFlashAttnDispatch(
    unwrapNativeTensor(q),
    unwrapNativeTensor(k),
    unwrapNativeTensor(v),
    scale,
    opts?.isCausal ?? null,
    opts?.slidingWindow ?? null,
    opts?.logitSoftcap ?? null,
  );
  return {
    output: wrapNativeTensor(res.output()),
    lse: wrapNativeTensor(res.lse()),
    selectedVersion: res.selectedVersion,
    providerName: res.providerName,
  };
}

export function rope(x: Tensor, posOffset = 0, theta = 10000.0): Tensor {
  return wrapNativeTensor(native.computeRope(unwrapNativeTensor(x), posOffset, theta));
}

export function conv1d(
  x: Tensor,
  w: Tensor,
  opts?: {
    bias?: Tensor;
    stride?: number;
    padding?: number;
    dilation?: number;
    groups?: number;
  },
): Tensor {
  return wrapNativeTensor(
    native.computeConv1D(
      unwrapNativeTensor(x),
      unwrapNativeTensor(w),
      opts?.bias ? unwrapNativeTensor(opts.bias) : null,
      opts?.stride ?? null,
      opts?.padding ?? null,
      opts?.dilation ?? null,
      opts?.groups ?? null,
    ),
  );
}

export function conv2d(
  x: Tensor,
  w: Tensor,
  opts?: {
    bias?: Tensor;
    stride?: readonly [number, number];
    padding?: readonly [number, number];
    dilation?: readonly [number, number];
    groups?: number;
  },
): Tensor {
  return wrapNativeTensor(
    native.computeConv2D(
      unwrapNativeTensor(x),
      unwrapNativeTensor(w),
      opts?.bias ? unwrapNativeTensor(opts.bias) : null,
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
      opts?.dilation ? [...opts.dilation] : null,
      opts?.groups ?? null,
    ),
  );
}

export function maxPool2d(
  x: Tensor,
  kernel: readonly [number, number],
  opts?: { stride?: readonly [number, number]; padding?: readonly [number, number] },
): { output: Tensor; argmax: Tensor } {
  const [output, argmax] = pairTensors(
    native.computeMaxPool2D(
      unwrapNativeTensor(x),
      [...kernel],
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
    ),
  );
  return { output, argmax };
}

export function avgPool2d(
  x: Tensor,
  kernel: readonly [number, number],
  opts?: { stride?: readonly [number, number]; padding?: readonly [number, number] },
): Tensor {
  return wrapNativeTensor(
    native.computeAvgPool2D(
      unwrapNativeTensor(x),
      [...kernel],
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
    ),
  );
}

export function adaptiveAvgPool2d(x: Tensor, outH: number, outW: number): Tensor {
  return wrapNativeTensor(native.computeAdaptiveAvgPool2D(unwrapNativeTensor(x), outH, outW));
}

export function ssmScan(
  x: Tensor,
  a: Tensor,
  bIn: Tensor,
  cOut: Tensor,
): { y: Tensor; states: Tensor } {
  const [y, states] = pairTensors(
    native.computeSsmScan(
      unwrapNativeTensor(x),
      unwrapNativeTensor(a),
      unwrapNativeTensor(bIn),
      unwrapNativeTensor(cOut),
    ),
  );
  return { y, states };
}

export function parallelAssociativeScan(a: Tensor, b: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeParallelAssociativeScan(unwrapNativeTensor(a), unwrapNativeTensor(b)),
  );
}

export function lifStepEx(
  x: Tensor,
  vPrev: Tensor,
  betaPerNeuron: Float32Array | readonly number[],
  thresholdPerNeuron: Float32Array | readonly number[],
  resetMode?: "soft" | "hard",
): { spikes: Tensor; vNext: Tensor; vPre: Tensor } {
  const out = native.computeLifStepEx(
    unwrapNativeTensor(x),
    unwrapNativeTensor(vPrev),
    toF32(betaPerNeuron),
    toF32(thresholdPerNeuron),
    resetMode ?? null,
  );
  const [s, vn, vp] = out;
  if (!s || !vn || !vp) {
    throw new Error("expected 3 tensors from lifStepEx");
  }
  return {
    spikes: wrapNativeTensor(s),
    vNext: wrapNativeTensor(vn),
    vPre: wrapNativeTensor(vp),
  };
}

export function aelifStep(
  current: Tensor,
  vPrev: Tensor,
  wPrev: Tensor,
  preset?: "adapting" | "bursting" | "tonic",
): { spikes: Tensor; vNext: Tensor; wNext: Tensor; vPre: Tensor } {
  const out = native.computeAelifStep(
    unwrapNativeTensor(current),
    unwrapNativeTensor(vPrev),
    unwrapNativeTensor(wPrev),
    preset ?? null,
  );
  const [s, vn, wn, vp] = out;
  if (!s || !vn || !wn || !vp) {
    throw new Error("expected 4 tensors from aelifStep");
  }
  return {
    spikes: wrapNativeTensor(s),
    vNext: wrapNativeTensor(vn),
    wNext: wrapNativeTensor(wn),
    vPre: wrapNativeTensor(vp),
  };
}

export function quantizedLinearQ4_0(
  x: Tensor,
  weightF32: Float32Array | readonly number[],
  outFeatures: number,
  inFeatures: number,
): Tensor {
  return wrapNativeTensor(
    native.computeQuantizedLinearQ40(
      unwrapNativeTensor(x),
      toF32(weightF32),
      outFeatures,
      inFeatures,
    ),
  );
}

export function crossEntropyFwdBwd(logits: Tensor, targets: readonly number[]): LossGradOutput {
  const res = native.computeCrossEntropyFwdBwd(unwrapNativeTensor(logits), [...targets]);
  return { loss: res.loss, grad: wrapNativeTensor(res.grad()) };
}

export function mseLossFwdBwd(pred: Tensor, target: Tensor): LossGradOutput {
  const res = native.computeMseLossFwdBwd(unwrapNativeTensor(pred), unwrapNativeTensor(target));
  return { loss: res.loss, grad: wrapNativeTensor(res.grad()) };
}

export function huberLossFwdBwd(pred: Tensor, target: Tensor, delta = 1.0): LossGradOutput {
  const res = native.computeHuberLossFwdBwd(
    unwrapNativeTensor(pred),
    unwrapNativeTensor(target),
    delta,
  );
  return { loss: res.loss, grad: wrapNativeTensor(res.grad()) };
}

export function klDivFwdBwd(logProbs: Tensor, targetProbs: Tensor): LossGradOutput {
  const res = native.computeKlDivFwdBwd(
    unwrapNativeTensor(logProbs),
    unwrapNativeTensor(targetProbs),
  );
  return { loss: res.loss, grad: wrapNativeTensor(res.grad()) };
}

export function activationBwd(dy: Tensor, x: Tensor, kind: string, alpha?: number): Tensor {
  return wrapNativeTensor(
    native.computeActivationBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      kind,
      alpha ?? null,
    ),
  );
}

export function softmaxBwd(dy: Tensor, y: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeSoftmaxBwd(unwrapNativeTensor(dy), unwrapNativeTensor(y)),
  );
}

export function rmsnormBwd(
  dy: Tensor,
  x: Tensor,
  w: Tensor,
  rstd: Tensor,
): { dx: Tensor; dw: Tensor } {
  const [dx, dw] = pairTensors(
    native.computeRmsnormBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      unwrapNativeTensor(w),
      unwrapNativeTensor(rstd),
    ),
  );
  return { dx, dw };
}

export function swigluBwd(
  dy: Tensor,
  gate: Tensor,
  up: Tensor,
): { dGate: Tensor; dUp: Tensor } {
  const [dGate, dUp] = pairTensors(
    native.computeSwigluBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(gate),
      unwrapNativeTensor(up),
    ),
  );
  return { dGate, dUp };
}

export function adamwStep(
  param: Tensor,
  grad: Tensor,
  m: Tensor,
  v: Tensor,
  lr: number,
  opts?: { beta1?: number; beta2?: number; eps?: number; weightDecay?: number; step?: number },
): void {
  native.computeAdamwStep(
    unwrapNativeTensor(param),
    unwrapNativeTensor(grad),
    unwrapNativeTensor(m),
    unwrapNativeTensor(v),
    lr,
    opts?.beta1 ?? null,
    opts?.beta2 ?? null,
    opts?.eps ?? null,
    opts?.weightDecay ?? null,
    opts?.step ?? null,
  );
}

export function sgdFusedStep(
  param: Tensor,
  grad: Tensor,
  velocity: Tensor,
  lr: number,
  opts?: {
    momentum?: number;
    dampening?: number;
    weightDecay?: number;
    nesterov?: boolean;
    step?: number;
  },
): void {
  native.computeSgdFusedStep(
    unwrapNativeTensor(param),
    unwrapNativeTensor(grad),
    unwrapNativeTensor(velocity),
    lr,
    opts?.momentum ?? null,
    opts?.dampening ?? null,
    opts?.weightDecay ?? null,
    opts?.nesterov ?? null,
    opts?.step ?? null,
  );
}

export function lionFusedStep(
  param: Tensor,
  grad: Tensor,
  m: Tensor,
  lr: number,
  opts?: { beta1?: number; beta2?: number; weightDecay?: number },
): void {
  native.computeLionFusedStep(
    unwrapNativeTensor(param),
    unwrapNativeTensor(grad),
    unwrapNativeTensor(m),
    lr,
    opts?.beta1 ?? null,
    opts?.beta2 ?? null,
    opts?.weightDecay ?? null,
  );
}

export function randRademacher(shape: readonly number[], seed?: bigint | number): Tensor {
  return wrapNativeTensor(
    native.computeRandRademacher([...shape], seed === undefined ? null : BigInt(seed)),
  );
}

export function parallelSumSquares(
  values: Float32Array | readonly number[],
  minChunk?: number,
): number {
  return native.computeParallelSumSquares(toF32(values), minChunk ?? null);
}

export function kernelCatalog(): ComputeKernelCatalog {
  return native.computeKernelCatalog();
}

export function assertFinite(t: Tensor): void {
  native.computeAssertFinite(unwrapNativeTensor(t));
}

export function causalMaskF32(seqLen: number): Tensor {
  return wrapNativeTensor(native.computeCausalMaskF32(seqLen));
}

export function softmaxMaskSafe(logits: Tensor): Tensor {
  return wrapNativeTensor(native.computeSoftmaxMaskSafe(unwrapNativeTensor(logits)));
}

export function numericStatusSnapshot(): NumericStatusInfo {
  return native.computeNumericStatusSnapshot();
}

export function numericStatusClear(): void {
  native.computeNumericStatusClear();
}

// ============================================================================
// Dispatch & Naming Parity Helpers
// ============================================================================

export function resolveFlashAttentionVersion(major: number, minor: number): string {
  return native.computeResolveFlashAttentionVersion(major, minor);
}

export function resolveComputeDispatch(): ComputeDispatchInfo {
  return native.computeResolveComputeDispatch();
}

export function randRademacherPhilox(shape: readonly number[], seed?: bigint | number): Tensor {
  return wrapNativeTensor(
    native.computeRandRademacherPhilox([...shape], seed === undefined ? null : BigInt(seed)),
  );
}

// ============================================================================
// Convolution, Normalization, Activation & Core Forward Ops
// ============================================================================

export function conv3d(
  x: Tensor,
  w: Tensor,
  opts?: {
    bias?: Tensor;
    stride?: readonly [number, number, number];
    padding?: readonly [number, number, number];
  },
): Tensor {
  return wrapNativeTensor(
    native.computeConv3D(
      unwrapNativeTensor(x),
      unwrapNativeTensor(w),
      opts?.bias ? unwrapNativeTensor(opts.bias) : null,
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
    ),
  );
}

export function convTranspose2d(
  x: Tensor,
  w: Tensor,
  opts?: {
    bias?: Tensor;
    stride?: readonly [number, number];
    padding?: readonly [number, number];
  },
): Tensor {
  return wrapNativeTensor(
    native.computeConvTranspose2D(
      unwrapNativeTensor(x),
      unwrapNativeTensor(w),
      opts?.bias ? unwrapNativeTensor(opts.bias) : null,
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
    ),
  );
}

export function deformConv2d(
  x: Tensor,
  w: Tensor,
  offset: Tensor,
  mask: Tensor,
  opts?: {
    stride?: readonly [number, number];
    padding?: readonly [number, number];
  },
): Tensor {
  return wrapNativeTensor(
    native.computeDeformConv2D(
      unwrapNativeTensor(x),
      unwrapNativeTensor(w),
      unwrapNativeTensor(offset),
      unwrapNativeTensor(mask),
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
    ),
  );
}

export function batchnorm2d(
  x: Tensor,
  gamma: Tensor,
  beta: Tensor,
  runningMean: Tensor,
  runningVar: Tensor,
  opts?: { isTrain?: boolean; momentum?: number; eps?: number },
): { y: Tensor; runningMean: Tensor; runningVar: Tensor } {
  const [y, nrm, nrv] = tripleTensors(
    native.computeBatchnorm2D(
      unwrapNativeTensor(x),
      unwrapNativeTensor(gamma),
      unwrapNativeTensor(beta),
      unwrapNativeTensor(runningMean),
      unwrapNativeTensor(runningVar),
      opts?.isTrain ?? null,
      opts?.momentum ?? null,
      opts?.eps ?? null,
    ),
  );
  return { y, runningMean: nrm, runningVar: nrv };
}

export function prelu(x: Tensor, weight: Tensor): Tensor {
  return wrapNativeTensor(native.computePrelu(unwrapNativeTensor(x), unwrapNativeTensor(weight)));
}

export function embedding(table: Tensor, ids: Tensor): Tensor {
  return wrapNativeTensor(native.computeEmbedding(unwrapNativeTensor(table), unwrapNativeTensor(ids)));
}

export function addBias(x: Tensor, bias: Tensor, axis: number): Tensor {
  return wrapNativeTensor(
    native.computeAddBias(unwrapNativeTensor(x), unwrapNativeTensor(bias), axis),
  );
}

export function dropout(x: Tensor, p?: number, seed?: bigint | number): Tensor {
  return wrapNativeTensor(
    native.computeDropout(
      unwrapNativeTensor(x),
      p ?? null,
      seed === undefined ? null : BigInt(seed),
    ),
  );
}

export function lifStep(
  x: Tensor,
  vPrev: Tensor,
  opts?: { beta?: number; threshold?: number },
): { spikes: Tensor; vNext: Tensor; vPre: Tensor } {
  const [spikes, vNext, vPre] = tripleTensors(
    native.computeLifStep(
      unwrapNativeTensor(x),
      unwrapNativeTensor(vPrev),
      opts?.beta ?? null,
      opts?.threshold ?? null,
    ),
  );
  return { spikes, vNext, vPre };
}

// ============================================================================
// Tensor Core, Broadcast, Comparison, Indexing, Vision Ext & Utility Ops
// ============================================================================

export function binaryBroadcast(
  a: Tensor,
  b: Tensor,
  op: "add" | "sub" | "mul" | "div" | "max" | "min" | string,
): Tensor {
  return wrapNativeTensor(
    native.computeBinaryBroadcast(unwrapNativeTensor(a), unwrapNativeTensor(b), op),
  );
}

export function cmpBroadcast(
  a: Tensor,
  b: Tensor,
  op: "eq" | "ne" | "lt" | "le" | "gt" | "ge" | string,
): Tensor {
  return wrapNativeTensor(
    native.computeCmpBroadcast(unwrapNativeTensor(a), unwrapNativeTensor(b), op),
  );
}

export function indexSelect(x: Tensor, dim: number, indices: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeIndexSelect(unwrapNativeTensor(x), dim, unwrapNativeTensor(indices)),
  );
}

export function gatherDim(x: Tensor, dim: number, indices: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeGatherDim(unwrapNativeTensor(x), dim, unwrapNativeTensor(indices)),
  );
}

export function scatterAddDim(
  outDims: readonly number[],
  dim: number,
  indices: Tensor,
  src: Tensor,
): Tensor {
  return wrapNativeTensor(
    native.computeScatterAddDim(
      [...outDims],
      dim,
      unwrapNativeTensor(indices),
      unwrapNativeTensor(src),
    ),
  );
}

export function maxMinDim(
  x: Tensor,
  dim: number,
  isMax = true,
  keepdim = false,
): { values: Tensor; indices: Tensor } {
  const [values, indices] = pairTensors(
    native.computeMaxMinDim(unwrapNativeTensor(x), dim, isMax, keepdim),
  );
  return { values, indices };
}

export function transpose12(x: Tensor): Tensor {
  return wrapNativeTensor(native.computeTranspose12(unwrapNativeTensor(x)));
}

export function interpolate2d(
  x: Tensor,
  outHw: readonly [number, number],
  opts?: { mode?: "nearest" | "bilinear"; alignCorners?: boolean },
): Tensor {
  return wrapNativeTensor(
    native.computeInterpolate2D(
      unwrapNativeTensor(x),
      [...outHw],
      opts?.mode ?? null,
      opts?.alignCorners ?? null,
    ),
  );
}

export function pad2d(
  x: Tensor,
  pad: readonly [number, number, number, number],
  mode?: "zero" | "constant" | "reflect" | "reflection" | "replicate" | "replication",
): Tensor {
  return wrapNativeTensor(
    native.computePad2D(unwrapNativeTensor(x), [...pad], mode ?? null),
  );
}

export function groupedDropout(
  x: Tensor,
  groupSize: number,
  opts?: { p?: number; seed?: bigint | number },
): Tensor {
  return wrapNativeTensor(
    native.computeGroupedDropout(
      unwrapNativeTensor(x),
      groupSize,
      opts?.p ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    ),
  );
}

export function castF32ToBf16(x: Tensor): Tensor {
  return wrapNativeTensor(native.computeCastF32ToBf16(unwrapNativeTensor(x)));
}

export function castBf16ToF32(x: Tensor): Tensor {
  return wrapNativeTensor(native.computeCastBf16ToF32(unwrapNativeTensor(x)));
}

export function matmulEx(
  a: Tensor,
  b: Tensor,
  transposeA = false,
  transposeB = false,
): Tensor {
  return wrapNativeTensor(
    native.computeMatmulEx(unwrapNativeTensor(a), unwrapNativeTensor(b), transposeA, transposeB),
  );
}

export function matmulTyped(a: Tensor, b: Tensor, transposeB = false): Tensor {
  return wrapNativeTensor(
    native.computeMatmulTyped(unwrapNativeTensor(a), unwrapNativeTensor(b), transposeB),
  );
}

export function quantMatmul(x: Tensor, wQuant: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeQuantMatmul(unwrapNativeTensor(x), unwrapNativeTensor(wQuant)),
  );
}

export function l2NormSqF32(x: Tensor): number {
  return native.computeL2NormSqF32(unwrapNativeTensor(x));
}

export function zeroF32(dst: Tensor): void {
  native.computeZeroF32(unwrapNativeTensor(dst));
}

export function scaleInplaceF32(dst: Tensor, scale: number): void {
  native.computeScaleInplaceF32(unwrapNativeTensor(dst), scale);
}

export function unscaleAndCheckFinite(grad: Tensor, invScale: number): boolean {
  return native.computeUnscaleAndCheckFinite(unwrapNativeTensor(grad), invScale);
}

export function unbroadcastGrad(grad: Tensor, targetDims: readonly number[]): Tensor {
  return wrapNativeTensor(
    native.computeUnbroadcastGrad(unwrapNativeTensor(grad), [...targetDims]),
  );
}

export function copyBackInplace(src: Tensor, dst: Tensor): void {
  native.computeCopyBackInplace(unwrapNativeTensor(src), unwrapNativeTensor(dst));
}

export function i32TensorFromSlice(shape: readonly number[], data: readonly number[]): Tensor {
  return wrapNativeTensor(native.computeI32TensorFromSlice([...shape], [...data]));
}

// ============================================================================
// Attention, KV Cache, DLM, Engram, Frontier, MSA2 & Multi-Branch Ops
// ============================================================================

export function partialRopeFwd(x: Tensor, dR: number, theta = 10000.0): Tensor {
  return wrapNativeTensor(native.computePartialRopeFwd(unwrapNativeTensor(x), dR, theta));
}

export function kvCacheUpdate(cache: Tensor, newKv: Tensor, posOffset: number): void {
  native.computeKvCacheUpdate(unwrapNativeTensor(cache), unwrapNativeTensor(newKv), posOffset);
}

export function kvCacheSlice(cache: Tensor, validLen: number): Tensor {
  return wrapNativeTensor(native.computeKvCacheSlice(unwrapNativeTensor(cache), validLen));
}

export function sdpaCached(
  q: Tensor,
  kCache: Tensor,
  vCache: Tensor,
  validKvLen: number,
  isCausal = true,
): { output: Tensor; lse: Tensor } {
  const [output, lse] = pairTensors(
    native.computeSdpaCached(
      unwrapNativeTensor(q),
      unwrapNativeTensor(kCache),
      unwrapNativeTensor(vCache),
      validKvLen,
      isCausal,
    ),
  );
  return { output, lse };
}

export function flashAttnVarlen(
  q: Tensor,
  k: Tensor,
  v: Tensor,
  cuSeqlensQ: Tensor,
  cuSeqlensK: Tensor,
  scale: number,
  opts?: { isCausal?: boolean; slidingWindow?: number; logitSoftcap?: number },
): { output: Tensor; lse: Tensor } {
  const [output, lse] = pairTensors(
    native.computeFlashAttnVarlen(
      unwrapNativeTensor(q),
      unwrapNativeTensor(k),
      unwrapNativeTensor(v),
      unwrapNativeTensor(cuSeqlensQ),
      unwrapNativeTensor(cuSeqlensK),
      scale,
      opts?.isCausal ?? null,
      opts?.slidingWindow ?? null,
      opts?.logitSoftcap ?? null,
    ),
  );
  return { output, lse };
}

export function linearAttentionRecurrence(
  q: Tensor,
  k: Tensor,
  v: Tensor,
  alpha: Tensor,
  beta: Tensor,
  opts?: {
    mode?: "additive" | "gated_delta" | "delta";
    kErase?: Tensor;
    initState?: Tensor;
  },
): { output: Tensor; state: Tensor } {
  const [output, state] = pairTensors(
    native.computeLinearAttentionRecurrence(
      unwrapNativeTensor(q),
      unwrapNativeTensor(k),
      unwrapNativeTensor(v),
      unwrapNativeTensor(alpha),
      unwrapNativeTensor(beta),
      opts?.mode ?? null,
      opts?.kErase ? unwrapNativeTensor(opts.kErase) : null,
      opts?.initState ? unwrapNativeTensor(opts.initState) : null,
    ),
  );
  return { output, state };
}

export function pagedKvScatter(
  kNew: Tensor,
  vNew: Tensor,
  slotMapping: Tensor,
  kCache: Tensor,
  vCache: Tensor,
  mode?: "f32" | "int8" | "int8_per_token" | "fp8" | "fp8_e4m3_per_token",
): void {
  native.computePagedKvScatter(
    unwrapNativeTensor(kNew),
    unwrapNativeTensor(vNew),
    unwrapNativeTensor(slotMapping),
    unwrapNativeTensor(kCache),
    unwrapNativeTensor(vCache),
    mode ?? null,
  );
}

export function pagedAttentionSplitk(
  q: Tensor,
  kCache: Tensor,
  vCache: Tensor,
  blockTables: Tensor,
  contextLens: Tensor,
  scale: number,
  opts?: {
    numSplits?: number;
    mode?: "f32" | "int8" | "int8_per_token" | "fp8" | "fp8_e4m3_per_token";
    slidingWindow?: number;
    logitSoftcap?: number;
  },
): { output: Tensor; lse: Tensor } {
  const [output, lse] = pairTensors(
    native.computePagedAttentionSplitk(
      unwrapNativeTensor(q),
      unwrapNativeTensor(kCache),
      unwrapNativeTensor(vCache),
      unwrapNativeTensor(blockTables),
      unwrapNativeTensor(contextLens),
      scale,
      opts?.numSplits ?? null,
      opts?.mode ?? null,
      opts?.slidingWindow ?? null,
      opts?.logitSoftcap ?? null,
    ),
  );
  return { output, lse };
}

export function absorbedMlaPagedAttention(
  qAbsorbed: Tensor,
  cKvCache: Tensor,
  blockTables: Tensor,
  contextLens: Tensor,
  scale: number,
): { output: Tensor; lse: Tensor } {
  const [output, lse] = pairTensors(
    native.computeAbsorbedMlaPagedAttention(
      unwrapNativeTensor(qAbsorbed),
      unwrapNativeTensor(cKvCache),
      unwrapNativeTensor(blockTables),
      unwrapNativeTensor(contextLens),
      scale,
    ),
  );
  return { output, lse };
}

export function cascadeMergeLse(
  o1: Tensor,
  lse1: Tensor,
  o2: Tensor,
  lse2: Tensor,
): { output: Tensor; lse: Tensor } {
  const [output, lse] = pairTensors(
    native.computeCascadeMergeLse(
      unwrapNativeTensor(o1),
      unwrapNativeTensor(lse1),
      unwrapNativeTensor(o2),
      unwrapNativeTensor(lse2),
    ),
  );
  return { output, lse };
}

export function blockDiffusionAttnFwd(
  q: Tensor,
  k: Tensor,
  v: Tensor,
  opts?: {
    mask?: "causal" | "bidirectional" | "sliding_window" | "swa" | "block_diffusion" | "hybrid_prefix_bidirectional" | "tidar";
    param0?: number;
    param1?: number;
    softcap?: number;
  },
): { output: Tensor; lse: Tensor } {
  const [output, lse] = pairTensors(
    native.computeBlockDiffusionAttnFwd(
      unwrapNativeTensor(q),
      unwrapNativeTensor(k),
      unwrapNativeTensor(v),
      opts?.mask ?? null,
      opts?.param0 ?? null,
      opts?.param1 ?? null,
      opts?.softcap ?? null,
    ),
  );
  return { output, lse };
}

export function dlmTokenConfidenceFwd(
  logits: Tensor,
  temperature = 1.0,
): { pred: Tensor; top1: Tensor; margin: Tensor; entropy: Tensor } {
  const [pred, top1, margin, entropy] = quadTensors(
    native.computeDlmTokenConfidenceFwd(unwrapNativeTensor(logits), temperature),
  );
  return { pred, top1, margin, entropy };
}

export function engramMultiheadLookupFwd(table: Tensor, indices: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeEngramMultiheadLookupFwd(unwrapNativeTensor(table), unwrapNativeTensor(indices)),
  );
}

export function engramContextGateFwd(
  hidden2d: Tensor,
  hNorm: Tensor,
  kNorm: Tensor,
  vProj: Tensor,
): { output: Tensor; gate: Tensor } {
  const [output, gate] = pairTensors(
    native.computeEngramContextGateFwd(
      unwrapNativeTensor(hidden2d),
      unwrapNativeTensor(hNorm),
      unwrapNativeTensor(kNorm),
      unwrapNativeTensor(vProj),
    ),
  );
  return { output, gate };
}

export function attnResDepthMixFwd(cands: Tensor, queryW: Tensor, eps = 1e-6): Tensor {
  return wrapNativeTensor(
    native.computeAttnResDepthMixFwd(unwrapNativeTensor(cands), unwrapNativeTensor(queryW), eps),
  );
}

export function avgPoolKeysFwd(keys: Tensor, win: number): Tensor {
  return wrapNativeTensor(native.computeAvgPoolKeysFwd(unwrapNativeTensor(keys), win));
}

export function concatLastDim2dFwd(a: Tensor, b: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeConcatLastDim2DFwd(unwrapNativeTensor(a), unwrapNativeTensor(b)),
  );
}

export function rowSigmoidScaleFwd(x: Tensor, gLogits: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeRowSigmoidScaleFwd(unwrapNativeTensor(x), unwrapNativeTensor(gLogits)),
  );
}

export function multiBranchInitFwd(x2d: Tensor, nBranches: number): Tensor {
  return wrapNativeTensor(native.computeMultiBranchInitFwd(unwrapNativeTensor(x2d), nBranches));
}

export function multiBranchReduceFwd(streams: Tensor, weights: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeMultiBranchReduceFwd(unwrapNativeTensor(streams), unwrapNativeTensor(weights)),
  );
}

export function gatedResidualMixFwd(
  streams: Tensor,
  sublayer2d: Tensor,
  gateLogits: Tensor,
  baseH: Tensor,
): Tensor {
  return wrapNativeTensor(
    native.computeGatedResidualMixFwd(
      unwrapNativeTensor(streams),
      unwrapNativeTensor(sublayer2d),
      unwrapNativeTensor(gateLogits),
      unwrapNativeTensor(baseH),
    ),
  );
}

export function mhcBranchMixFwd(
  streams: Tensor,
  subOut: Tensor,
  hMat: Tensor,
  betaPost: Tensor,
): Tensor {
  return wrapNativeTensor(
    native.computeMhcBranchMixFwd(
      unwrapNativeTensor(streams),
      unwrapNativeTensor(subOut),
      unwrapNativeTensor(hMat),
      unwrapNativeTensor(betaPost),
    ),
  );
}

export function moeTopkPermute(x: Tensor, srcTokens: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeMoeTopkPermute(unwrapNativeTensor(x), unwrapNativeTensor(srcTokens)),
  );
}

export function moeUnpermuteCombine(
  expertOut: Tensor,
  srcTokens: Tensor,
  weights: Tensor,
  numTokens: number,
): Tensor {
  return wrapNativeTensor(
    native.computeMoeUnpermuteCombine(
      unwrapNativeTensor(expertOut),
      unwrapNativeTensor(srcTokens),
      unwrapNativeTensor(weights),
      numTokens,
    ),
  );
}

export function msa2SoftmaxPoolKeysFwd(kIdx: Tensor, probeQ: Tensor, winC: number): Tensor {
  return wrapNativeTensor(
    native.computeMsa2SoftmaxPoolKeysFwd(
      unwrapNativeTensor(kIdx),
      unwrapNativeTensor(probeQ),
      winC,
    ),
  );
}

export function msa2ExpFreeBlockScoreTopk(
  qIdx: Tensor,
  kComp: Tensor,
  blockTokens: number,
  compressRatio: number,
  topK: number,
): { scores: Tensor; ids: Tensor } {
  const [scores, ids] = pairTensors(
    native.computeMsa2ExpFreeBlockScoreTopk(
      unwrapNativeTensor(qIdx),
      unwrapNativeTensor(kComp),
      blockTokens,
      compressRatio,
      topK,
    ),
  );
  return { scores, ids };
}

export function msa2SharedLseWindowKlLoss(
  qMain: Tensor,
  kvShared: Tensor,
  qIdx: Tensor,
  kComp: Tensor,
  topkBlocks: Tensor,
  blockTokens: number,
  compressRatio: number,
): Msa2WindowKlLossResult {
  return native.computeMsa2SharedLseWindowKlLoss(
    unwrapNativeTensor(qMain),
    unwrapNativeTensor(kvShared),
    unwrapNativeTensor(qIdx),
    unwrapNativeTensor(kComp),
    unwrapNativeTensor(topkBlocks),
    blockTokens,
    compressRatio,
  );
}

export function msa2SharedKvSparseAttnFwd(
  q: Tensor,
  kvShared: Tensor,
  topkBlocks: Tensor,
  dR: number,
  blockTokens: number,
): { output: Tensor; lse: Tensor } {
  const [output, lse] = pairTensors(
    native.computeMsa2SharedKvSparseAttnFwd(
      unwrapNativeTensor(q),
      unwrapNativeTensor(kvShared),
      unwrapNativeTensor(topkBlocks),
      dR,
      blockTokens,
    ),
  );
  return { output, lse };
}

export function msa2SharedKvSparseAttnBwd(
  q: Tensor,
  kvShared: Tensor,
  out: Tensor,
  lse: Tensor,
  dOut: Tensor,
  topkBlocks: Tensor,
  dR: number,
  blockTokens: number,
): { dq: Tensor; dkv: Tensor } {
  const [dq, dkv] = pairTensors(
    native.computeMsa2SharedKvSparseAttnBwd(
      unwrapNativeTensor(q),
      unwrapNativeTensor(kvShared),
      unwrapNativeTensor(out),
      unwrapNativeTensor(lse),
      unwrapNativeTensor(dOut),
      unwrapNativeTensor(topkBlocks),
      dR,
      blockTokens,
    ),
  );
  return { dq, dkv };
}

export function magisparseFragmentAttnFwd(
  qLocal: Tensor,
  kvAll: Tensor,
  fragTableI32: readonly number[],
  validQ: number,
  dR: number,
): Tensor {
  return wrapNativeTensor(
    native.computeMagisparseFragmentAttnFwd(
      unwrapNativeTensor(qLocal),
      unwrapNativeTensor(kvAll),
      [...fragTableI32],
      validQ,
      dR,
    ),
  );
}

export function packMsa2ScoreBlockU32(score: number, blockId: number): number {
  return native.computePackMsa2ScoreBlockU32(score, blockId);
}

export function unpackMsa2BlockId(packed: number): number {
  return native.computeUnpackMsa2BlockId(packed);
}

// ============================================================================
// Spectral, Equivariant, Graph, SNN, TTT, Sparse 3D, NeRF & Specialized Ops
// ============================================================================

export function fft1d(
  real: Float64Array | readonly number[],
  imag: Float64Array | readonly number[],
  inverse = false,
): FftComplexResult {
  return native.computeFft1D(toF64(real), toF64(imag), inverse);
}

export function fft2d(
  real: Float64Array | readonly number[],
  imag: Float64Array | readonly number[],
  rows: number,
  cols: number,
  inverse = false,
): FftComplexResult {
  return native.computeFft2D(toF64(real), toF64(imag), rows, cols, inverse);
}

export function makeWindow(
  kind: "hann" | "hamming" | "blackman" | "rectangular" | "rect" | string,
  winLength: number,
): Float64Array {
  return native.computeMakeWindow(kind, winLength);
}

export function spectralConv1d(x: Tensor, wReal: Tensor, wImag: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeSpectralConv1D(
      unwrapNativeTensor(x),
      unwrapNativeTensor(wReal),
      unwrapNativeTensor(wImag),
    ),
  );
}

export function spectralConv2d(
  x: Tensor,
  wRe: Tensor,
  wIm: Tensor,
  modesH: number,
  modesW: number,
): Tensor {
  return wrapNativeTensor(
    native.computeSpectralConv2D(
      unwrapNativeTensor(x),
      unwrapNativeTensor(wRe),
      unwrapNativeTensor(wIm),
      modesH,
      modesW,
    ),
  );
}

export function sphericalHarmonicsL012(coords: Tensor): Tensor {
  return wrapNativeTensor(native.computeSphericalHarmonicsL012(unwrapNativeTensor(coords)));
}

export function e3CgTp(x: Tensor, ySh: Tensor, w: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeE3CgTp(unwrapNativeTensor(x), unwrapNativeTensor(ySh), unwrapNativeTensor(w)),
  );
}

export function gcnAggregate(
  x: Tensor,
  edgeSrc: Tensor,
  edgeDst: Tensor,
  edgeWeight: Tensor,
): Tensor {
  return wrapNativeTensor(
    native.computeGcnAggregate(
      unwrapNativeTensor(x),
      unwrapNativeTensor(edgeSrc),
      unwrapNativeTensor(edgeDst),
      unwrapNativeTensor(edgeWeight),
    ),
  );
}

export function tttLinearInnerStep(
  xk: Tensor,
  xv: Tensor,
  xq: Tensor,
  wFast: Tensor,
  bFast: Tensor,
  eta: Float32Array | readonly number[],
  eps = 1e-5,
): { output: Tensor; wNext: Tensor; bNext: Tensor } {
  const [output, wNext, bNext] = tripleTensors(
    native.computeTttLinearInnerStep(
      unwrapNativeTensor(xk),
      unwrapNativeTensor(xv),
      unwrapNativeTensor(xq),
      unwrapNativeTensor(wFast),
      unwrapNativeTensor(bFast),
      toF32(eta),
      eps,
    ),
  );
  return { output, wNext, bNext };
}

export function logSemiringDpScan(
  emissions: Float32Array | readonly number[],
  transitions: Float32Array | readonly number[],
  initScores: Float32Array | readonly number[],
  tLen: number,
  numStates: number,
  mode?: "logsumexp" | "forward" | "maxplus" | "viterbi",
): LogSemiringDpScanResult {
  return native.computeLogSemiringDpScan(
    toF32(emissions),
    toF32(transitions),
    toF32(initScores),
    tLen,
    numStates,
    mode ?? null,
  );
}

export function packSpikesBitpacked1(
  spikes: Float32Array | readonly number[],
  rows: number,
  cols: number,
): bigint[] {
  return native.computePackSpikesBitpacked1(toF32(spikes), rows, cols);
}

export function unpackSpikesBitpacked1(
  packed: readonly bigint[],
  rows: number,
  cols: number,
): Float32Array {
  return native.computeUnpackSpikesBitpacked1([...packed], rows, cols);
}

export function bitpackedSpikeMatmul(
  packedSpikes: readonly bigint[],
  m: number,
  k: number,
  weight: Tensor,
): BitpackedSpikeMatmulOutput {
  const res = native.computeBitpackedSpikeMatmul(
    [...packedSpikes],
    m,
    k,
    unwrapNativeTensor(weight),
  );
  return { output: wrapNativeTensor(res.output()), activeSpikes: res.activeSpikes };
}

export function eligibilityTraceUpdate(
  ePre: Float32Array | readonly number[],
  elig: Float32Array | readonly number[],
  dwAccum: Float32Array | readonly number[],
  xPre: Float32Array | readonly number[],
  pseudoDerivPost: Float32Array | readonly number[],
  learningSignalPost: Float32Array | readonly number[],
  decayPre: number,
  decayElig: number,
): EligibilityTraceUpdateResult {
  return native.computeEligibilityTraceUpdate(
    toF32(ePre),
    toF32(elig),
    toF32(dwAccum),
    toF32(xPre),
    toF32(pseudoDerivPost),
    toF32(learningSignalPost),
    decayPre,
    decayElig,
  );
}

export function sparseConv3dRulebook(
  coords: readonly (readonly [number, number, number, number])[],
  feats: Tensor,
  weight: Tensor,
  opts?: { kernelSize?: readonly [number, number, number]; bias?: Tensor },
): Tensor {
  return wrapNativeTensor(
    native.computeSparseConv3DRulebook(
      coords.map((c) => [...c]),
      unwrapNativeTensor(feats),
      unwrapNativeTensor(weight),
      opts?.kernelSize ? [...opts.kernelSize] : null,
      opts?.bias ? unwrapNativeTensor(opts.bias) : null,
    ),
  );
}

export function sparseConv3dRulebookBwd(
  coords: readonly (readonly [number, number, number, number])[],
  dy: Tensor,
  feats: Tensor,
  weight: Tensor,
  opts?: { kernelSize?: readonly [number, number, number]; hasBias?: boolean },
): ConvBwdOutput {
  const res = native.computeSparseConv3DRulebookBwd(
    coords.map((c) => [...c]),
    unwrapNativeTensor(dy),
    unwrapNativeTensor(feats),
    unwrapNativeTensor(weight),
    opts?.kernelSize ? [...opts.kernelSize] : null,
    opts?.hasBias ?? null,
  );
  const db = res.db();
  return {
    dx: wrapNativeTensor(res.dx()),
    dw: wrapNativeTensor(res.dw()),
    db: db ? wrapNativeTensor(db) : null,
  };
}

export function nerfVolumeRenderBwdTensor(
  dRgb: Tensor,
  sigmas: Tensor,
  rgbs: Tensor,
  deltas: Tensor,
  nRays: number,
  nSamples: number,
  bgRgb?: readonly [number, number, number],
): { dSigmas: Tensor; dRgbs: Tensor } {
  const [dSigmas, dRgbs] = pairTensors(
    native.computeNerfVolumeRenderBwdTensor(
      unwrapNativeTensor(dRgb),
      unwrapNativeTensor(sigmas),
      unwrapNativeTensor(rgbs),
      unwrapNativeTensor(deltas),
      nRays,
      nSamples,
      bgRgb ? [...bgRgb] : null,
    ),
  );
  return { dSigmas, dRgbs };
}

export function ballQueryGpu(
  points: Tensor,
  queries: Tensor,
  b: number,
  n: number,
  m: number,
  d: number,
  radius: number,
  maxSamples: number,
): Tensor | null {
  const res = native.computeBallQueryGpu(
    unwrapNativeTensor(points),
    unwrapNativeTensor(queries),
    b,
    n,
    m,
    d,
    radius,
    maxSamples,
  );
  return res ? wrapNativeTensor(res) : null;
}

export function scatterSumGpu(
  src: Tensor,
  index: readonly number[],
  numNodes: number,
): Tensor | null {
  const res = native.computeScatterSumGpu(unwrapNativeTensor(src), [...index], numNodes);
  return res ? wrapNativeTensor(res) : null;
}

// ============================================================================
// Loss Functions (Forward + Backward)
// ============================================================================

export function ctcLossFwdBwd(
  logits: Tensor,
  targets: readonly (readonly number[])[],
  blank = 0,
): LossGradOutput {
  const res = native.computeCtcLossFwdBwd(
    unwrapNativeTensor(logits),
    targets.map((t) => [...t]),
    blank,
  );
  return { loss: res.loss, grad: wrapNativeTensor(res.grad()) };
}

export function tripletMarginLossFwdBwd(
  anchor: Tensor,
  positive: Tensor,
  negative: Tensor,
  opts?: { margin?: number; eps?: number },
): TripletLossGradOutput {
  const res = native.computeTripletMarginLossFwdBwd(
    unwrapNativeTensor(anchor),
    unwrapNativeTensor(positive),
    unwrapNativeTensor(negative),
    opts?.margin ?? null,
    opts?.eps ?? null,
  );
  return {
    loss: res.loss,
    gradAnchor: wrapNativeTensor(res.gradAnchor()),
    gradPositive: wrapNativeTensor(res.gradPositive()),
    gradNegative: wrapNativeTensor(res.gradNegative()),
  };
}

export function l1LossFwdBwd(pred: Tensor, target: Tensor): LossGradOutput {
  const res = native.computeL1LossFwdBwd(unwrapNativeTensor(pred), unwrapNativeTensor(target));
  return { loss: res.loss, grad: wrapNativeTensor(res.grad()) };
}

export function bceWithLogitsFwdBwd(logits: Tensor, targets: Tensor): LossGradOutput {
  const res = native.computeBceWithLogitsFwdBwd(
    unwrapNativeTensor(logits),
    unwrapNativeTensor(targets),
  );
  return { loss: res.loss, grad: wrapNativeTensor(res.grad()) };
}

export function nllLossFwdBwd(
  logProbs: Tensor,
  targets: Tensor,
  opts?: { ignoreIndex?: number; reduction?: "mean" | "sum" | "none" },
): LossGradOutput {
  const res = native.computeNllLossFwdBwd(
    unwrapNativeTensor(logProbs),
    unwrapNativeTensor(targets),
    opts?.ignoreIndex ?? null,
    opts?.reduction ?? null,
  );
  return { loss: res.loss, grad: wrapNativeTensor(res.grad()) };
}

export function crossEntropyExFwdBwd(
  logits: Tensor,
  targets: Tensor,
  opts?: { ignoreIndex?: number; labelSmoothing?: number; reduction?: "mean" | "sum" | "none" },
): LossGradOutput {
  const res = native.computeCrossEntropyExFwdBwd(
    unwrapNativeTensor(logits),
    unwrapNativeTensor(targets),
    opts?.ignoreIndex ?? null,
    opts?.labelSmoothing ?? null,
    opts?.reduction ?? null,
  );
  return { loss: res.loss, grad: wrapNativeTensor(res.grad()) };
}

export function smoothL1LossFwdBwd(
  pred: Tensor,
  target: Tensor,
  opts?: { beta?: number; reduction?: "mean" | "sum" | "none" },
): LossGradOutput {
  const res = native.computeSmoothL1LossFwdBwd(
    unwrapNativeTensor(pred),
    unwrapNativeTensor(target),
    opts?.beta ?? null,
    opts?.reduction ?? null,
  );
  return { loss: res.loss, grad: wrapNativeTensor(res.grad()) };
}

export function cosineEmbeddingLossFwdBwd(
  x1: Tensor,
  x2: Tensor,
  ySign: Tensor,
  opts?: { margin?: number; eps?: number },
): PairLossGradOutput {
  const res = native.computeCosineEmbeddingLossFwdBwd(
    unwrapNativeTensor(x1),
    unwrapNativeTensor(x2),
    unwrapNativeTensor(ySign),
    opts?.margin ?? null,
    opts?.eps ?? null,
  );
  return {
    loss: res.loss,
    grad1: wrapNativeTensor(res.grad1()),
    grad2: wrapNativeTensor(res.grad2()),
  };
}

export function marginRankingLossFwdBwd(
  x1: Tensor,
  x2: Tensor,
  ySign: Tensor,
  margin = 0.0,
): PairLossGradOutput {
  const res = native.computeMarginRankingLossFwdBwd(
    unwrapNativeTensor(x1),
    unwrapNativeTensor(x2),
    unwrapNativeTensor(ySign),
    margin,
  );
  return {
    loss: res.loss,
    grad1: wrapNativeTensor(res.grad1()),
    grad2: wrapNativeTensor(res.grad2()),
  };
}

// ============================================================================
// RNG & Sampling Ops
// ============================================================================

export function multinomialRows(
  probs2d: Float32Array | readonly number[],
  rows: number,
  cols: number,
  numSamples: number,
  opts?: { replacement?: boolean; seed?: bigint | number },
): number[][] {
  return native.computeMultinomialRows(
    toF32(probs2d),
    rows,
    cols,
    numSamples,
    opts?.replacement ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
  );
}

export function addGumbelNoise(
  logits: Float32Array | readonly number[],
  opts?: { temperature?: number; seed?: bigint | number; nonce?: bigint | number },
): Float64Array {
  return native.computeAddGumbelNoise(
    toF32(logits),
    opts?.temperature ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
    opts?.nonce === undefined ? null : BigInt(opts.nonce),
  );
}

export function randUniformPhilox(
  shape: readonly number[],
  opts?: { low?: number; high?: number; seed?: bigint | number },
): Tensor {
  return wrapNativeTensor(
    native.computeRandUniformPhilox(
      [...shape],
      opts?.low ?? null,
      opts?.high ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    ),
  );
}

export function randnPhilox(
  shape: readonly number[],
  opts?: { mean?: number; std?: number; seed?: bigint | number },
): Tensor {
  return wrapNativeTensor(
    native.computeRandnPhilox(
      [...shape],
      opts?.mean ?? null,
      opts?.std ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    ),
  );
}

export function randLike(template: Tensor, seed?: bigint | number): Tensor {
  return wrapNativeTensor(
    native.computeRandLike(
      unwrapNativeTensor(template),
      seed === undefined ? null : BigInt(seed),
    ),
  );
}

export function randnLike(template: Tensor, seed?: bigint | number): Tensor {
  return wrapNativeTensor(
    native.computeRandnLike(
      unwrapNativeTensor(template),
      seed === undefined ? null : BigInt(seed),
    ),
  );
}

export function randintVec(
  low: number,
  high: number,
  count: number,
  seed?: bigint | number,
): number[] {
  return native.computeRandintVec(low, high, count, seed === undefined ? null : BigInt(seed));
}

export function sampleCategoricalProbsF64(
  probs: Float64Array | readonly number[],
  seed?: bigint | number,
): number | null {
  return native.computeSampleCategoricalProbsF64(
    toF64(probs),
    seed === undefined ? null : BigInt(seed),
  );
}

export function sampleGumbelMaxLogits(
  logits: Float32Array | readonly number[],
  opts?: { temperature?: number; forbiddenToken?: number; seed?: bigint | number },
): SampleGumbelMaxResult {
  return native.computeSampleGumbelMaxLogits(
    toF32(logits),
    opts?.temperature ?? null,
    opts?.forbiddenToken ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
  );
}

export function sampleLosslessResidualF64(
  targetProbs: Float32Array | readonly number[],
  rejectedTok: number,
  rejectedQ: number,
  opts?: { draftDist?: Float32Array | readonly number[]; seed?: bigint | number },
): number {
  return native.computeSampleLosslessResidualF64(
    toF32(targetProbs),
    rejectedTok,
    rejectedQ,
    opts?.draftDist ? toF32(opts.draftDist) : null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
  );
}

export function sampleLogitNormalTimesteps(
  count: number,
  opts?: { mean?: number; std?: number; seed?: bigint | number; stepIdx?: bigint | number },
): Float32Array {
  return native.computeSampleLogitNormalTimesteps(
    count,
    opts?.mean ?? null,
    opts?.std ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
    opts?.stepIdx === undefined ? null : BigInt(opts.stepIdx),
  );
}

// ============================================================================
// Standalone Backward Kernels
// ============================================================================

export function unaryMathBwd(
  dy: Tensor,
  x: Tensor,
  op: string,
  p1?: number,
  p2?: number,
): Tensor {
  return wrapNativeTensor(
    native.computeUnaryMathBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      op,
      p1 ?? null,
      p2 ?? null,
    ),
  );
}

export function binaryBroadcastBwd(
  dy: Tensor,
  a: Tensor,
  b: Tensor,
  op: "add" | "sub" | "mul" | "div" | string,
): { da: Tensor; db: Tensor } {
  const [da, db] = pairTensors(
    native.computeBinaryBroadcastBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(a),
      unwrapNativeTensor(b),
      op,
    ),
  );
  return { da, db };
}

export function logSoftmaxBwd(dy: Tensor, y: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeLogSoftmaxBwd(unwrapNativeTensor(dy), unwrapNativeTensor(y)),
  );
}

export function logsumexpDimBwd(dy: Tensor, x: Tensor, lse: Tensor, dim: number): Tensor {
  return wrapNativeTensor(
    native.computeLogsumexpDimBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      unwrapNativeTensor(lse),
      dim,
    ),
  );
}

export function layernormBwd(
  dy: Tensor,
  x: Tensor,
  gamma: Tensor,
  mean: Tensor,
  rstd: Tensor,
): { dx: Tensor; dGamma: Tensor; dBeta: Tensor } {
  const [dx, dGamma, dBeta] = tripleTensors(
    native.computeLayernormBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      unwrapNativeTensor(gamma),
      unwrapNativeTensor(mean),
      unwrapNativeTensor(rstd),
    ),
  );
  return { dx, dGamma, dBeta };
}

export function groupnormBwd(
  dy: Tensor,
  x: Tensor,
  gamma: Tensor,
  mean: Tensor,
  rstd: Tensor,
  numGroups: number,
): { dx: Tensor; dGamma: Tensor; dBeta: Tensor } {
  const [dx, dGamma, dBeta] = tripleTensors(
    native.computeGroupnormBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      unwrapNativeTensor(gamma),
      unwrapNativeTensor(mean),
      unwrapNativeTensor(rstd),
      numGroups,
    ),
  );
  return { dx, dGamma, dBeta };
}

export function batchnorm2dBwd(
  dy: Tensor,
  x: Tensor,
  gamma: Tensor,
  saveMean: Tensor,
  saveRstd: Tensor,
): { dx: Tensor; dGamma: Tensor; dBeta: Tensor } {
  const [dx, dGamma, dBeta] = tripleTensors(
    native.computeBatchnorm2DBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      unwrapNativeTensor(gamma),
      unwrapNativeTensor(saveMean),
      unwrapNativeTensor(saveRstd),
    ),
  );
  return { dx, dGamma, dBeta };
}

export function gegluBwd(
  dy: Tensor,
  gate: Tensor,
  up: Tensor,
): { dGate: Tensor; dUp: Tensor } {
  const [dGate, dUp] = pairTensors(
    native.computeGegluBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(gate),
      unwrapNativeTensor(up),
    ),
  );
  return { dGate, dUp };
}

export function preluBwd(dy: Tensor, x: Tensor, weight: Tensor): { dx: Tensor; dw: Tensor } {
  const [dx, dw] = pairTensors(
    native.computePreluBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      unwrapNativeTensor(weight),
    ),
  );
  return { dx, dw };
}

export function biasBwd(dy: Tensor, axis: number): Tensor {
  return wrapNativeTensor(native.computeBiasBwd(unwrapNativeTensor(dy), axis));
}

export function ropeBwd(dy: Tensor, theta = 10000.0, posOffset = 0): Tensor {
  return wrapNativeTensor(native.computeRopeBwd(unwrapNativeTensor(dy), theta, posOffset));
}

export function sumMeanDimBwd(
  dy: Tensor,
  inDims: readonly number[],
  dim: number,
  isMean = false,
): Tensor {
  return wrapNativeTensor(
    native.computeSumMeanDimBwd(unwrapNativeTensor(dy), [...inDims], dim, isMean),
  );
}

export function varDimBwd(dy: Tensor, x: Tensor, dim: number, unbiased = true): Tensor {
  return wrapNativeTensor(
    native.computeVarDimBwd(unwrapNativeTensor(dy), unwrapNativeTensor(x), dim, unbiased),
  );
}

export function maxMinDimBwd(
  dy: Tensor,
  indices: Tensor,
  inDims: readonly number[],
  dim: number,
): Tensor {
  return wrapNativeTensor(
    native.computeMaxMinDimBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(indices),
      [...inDims],
      dim,
    ),
  );
}

export function sliceDimBwd(
  dy: Tensor,
  inDims: readonly number[],
  dim: number,
  start: number,
  end: number,
): Tensor {
  return wrapNativeTensor(
    native.computeSliceDimBwd(unwrapNativeTensor(dy), [...inDims], dim, start, end),
  );
}

export function indexSelectBwd(
  dy: Tensor,
  indices: Tensor,
  inDims: readonly number[],
  dim: number,
): Tensor {
  return wrapNativeTensor(
    native.computeIndexSelectBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(indices),
      [...inDims],
      dim,
    ),
  );
}

export function whereSelectBwd(dy: Tensor, mask: Tensor): { dx: Tensor; dyIn: Tensor } {
  const [dx, dyIn] = pairTensors(
    native.computeWhereSelectBwd(unwrapNativeTensor(dy), unwrapNativeTensor(mask)),
  );
  return { dx, dyIn };
}

export function ssmScanBwd(
  dy: Tensor,
  x: Tensor,
  a: Tensor,
  bIn: Tensor,
  cOut: Tensor,
  hStates: Tensor,
): { dx: Tensor; da: Tensor; db: Tensor; dc: Tensor } {
  const [dx, da, db, dc] = quadTensors(
    native.computeSsmScanBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      unwrapNativeTensor(a),
      unwrapNativeTensor(bIn),
      unwrapNativeTensor(cOut),
      unwrapNativeTensor(hStates),
    ),
  );
  return { dx, da, db, dc };
}

export function sdpaBwd(
  doT: Tensor,
  q: Tensor,
  k: Tensor,
  v: Tensor,
  o: Tensor,
  lse: Tensor,
  isCausal = false,
): { dq: Tensor; dk: Tensor; dv: Tensor } {
  const [dq, dk, dv] = tripleTensors(
    native.computeSdpaBwd(
      unwrapNativeTensor(doT),
      unwrapNativeTensor(q),
      unwrapNativeTensor(k),
      unwrapNativeTensor(v),
      unwrapNativeTensor(o),
      unwrapNativeTensor(lse),
      isCausal,
    ),
  );
  return { dq, dk, dv };
}

export function embeddingBwd(dout: Tensor, ids: Tensor, vocab: number): Tensor {
  return wrapNativeTensor(
    native.computeEmbeddingBwd(unwrapNativeTensor(dout), unwrapNativeTensor(ids), vocab),
  );
}

export function conv1dBwd(
  dy: Tensor,
  x: Tensor,
  w: Tensor,
  opts?: {
    hasBias?: boolean;
    stride?: number;
    padding?: number;
    dilation?: number;
    groups?: number;
  },
): ConvBwdOutput {
  const res = native.computeConv1DBwd(
    unwrapNativeTensor(dy),
    unwrapNativeTensor(x),
    unwrapNativeTensor(w),
    opts?.hasBias ?? null,
    opts?.stride ?? null,
    opts?.padding ?? null,
    opts?.dilation ?? null,
    opts?.groups ?? null,
  );
  const db = res.db();
  return {
    dx: wrapNativeTensor(res.dx()),
    dw: wrapNativeTensor(res.dw()),
    db: db ? wrapNativeTensor(db) : null,
  };
}

export function conv2dBwd(
  dy: Tensor,
  x: Tensor,
  w: Tensor,
  opts?: {
    hasBias?: boolean;
    stride?: readonly [number, number];
    padding?: readonly [number, number];
    dilation?: readonly [number, number];
    groups?: number;
  },
): ConvBwdOutput {
  const res = native.computeConv2DBwd(
    unwrapNativeTensor(dy),
    unwrapNativeTensor(x),
    unwrapNativeTensor(w),
    opts?.hasBias ?? null,
    opts?.stride ? [...opts.stride] : null,
    opts?.padding ? [...opts.padding] : null,
    opts?.dilation ? [...opts.dilation] : null,
    opts?.groups ?? null,
  );
  const db = res.db();
  return {
    dx: wrapNativeTensor(res.dx()),
    dw: wrapNativeTensor(res.dw()),
    db: db ? wrapNativeTensor(db) : null,
  };
}

export function conv3dBwd(
  dy: Tensor,
  x: Tensor,
  w: Tensor,
  opts?: {
    hasBias?: boolean;
    stride?: readonly [number, number, number];
    padding?: readonly [number, number, number];
  },
): ConvBwdOutput {
  const res = native.computeConv3DBwd(
    unwrapNativeTensor(dy),
    unwrapNativeTensor(x),
    unwrapNativeTensor(w),
    opts?.hasBias ?? null,
    opts?.stride ? [...opts.stride] : null,
    opts?.padding ? [...opts.padding] : null,
  );
  const db = res.db();
  return {
    dx: wrapNativeTensor(res.dx()),
    dw: wrapNativeTensor(res.dw()),
    db: db ? wrapNativeTensor(db) : null,
  };
}

export function convTranspose2dBwd(
  dy: Tensor,
  x: Tensor,
  w: Tensor,
  opts?: {
    hasBias?: boolean;
    stride?: readonly [number, number];
    padding?: readonly [number, number];
  },
): ConvBwdOutput {
  const res = native.computeConvTranspose2DBwd(
    unwrapNativeTensor(dy),
    unwrapNativeTensor(x),
    unwrapNativeTensor(w),
    opts?.hasBias ?? null,
    opts?.stride ? [...opts.stride] : null,
    opts?.padding ? [...opts.padding] : null,
  );
  const db = res.db();
  return {
    dx: wrapNativeTensor(res.dx()),
    dw: wrapNativeTensor(res.dw()),
    db: db ? wrapNativeTensor(db) : null,
  };
}

export function deformConv2dBwd(
  dy: Tensor,
  x: Tensor,
  w: Tensor,
  offset: Tensor,
  mask: Tensor,
  opts?: {
    stride?: readonly [number, number];
    padding?: readonly [number, number];
  },
): { dx: Tensor; dw: Tensor; dOffset: Tensor; dMask: Tensor } {
  const [dx, dw, dOffset, dMask] = quadTensors(
    native.computeDeformConv2DBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      unwrapNativeTensor(w),
      unwrapNativeTensor(offset),
      unwrapNativeTensor(mask),
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
    ),
  );
  return { dx, dw, dOffset, dMask };
}

export function maxPool2dBwd(dy: Tensor, argmax: Tensor, inDims: readonly number[]): Tensor {
  return wrapNativeTensor(
    native.computeMaxPool2DBwd(unwrapNativeTensor(dy), unwrapNativeTensor(argmax), [...inDims]),
  );
}

export function avgPool2dBwd(
  dy: Tensor,
  kernel: readonly [number, number],
  stride: readonly [number, number],
  padding: readonly [number, number],
  inDims: readonly number[],
): Tensor {
  return wrapNativeTensor(
    native.computeAvgPool2DBwd(
      unwrapNativeTensor(dy),
      [...kernel],
      [...stride],
      [...padding],
      [...inDims],
    ),
  );
}

export function adaptiveAvgPool2dBwd(dy: Tensor, inDims: readonly number[]): Tensor {
  return wrapNativeTensor(
    native.computeAdaptiveAvgPool2DBwd(unwrapNativeTensor(dy), [...inDims]),
  );
}

export function interpolate2dBwd(
  dy: Tensor,
  inDims: readonly number[],
  opts?: { mode?: "nearest" | "bilinear"; alignCorners?: boolean },
): Tensor {
  return wrapNativeTensor(
    native.computeInterpolate2DBwd(
      unwrapNativeTensor(dy),
      [...inDims],
      opts?.mode ?? null,
      opts?.alignCorners ?? null,
    ),
  );
}

export function pad2dBwd(
  dy: Tensor,
  inDims: readonly number[],
  pad: readonly [number, number, number, number],
  mode?: "zero" | "constant" | "reflect" | "reflection" | "replicate" | "replication",
): Tensor {
  return wrapNativeTensor(
    native.computePad2DBwd(unwrapNativeTensor(dy), [...inDims], [...pad], mode ?? null),
  );
}

export function spectralConv1dBwd(
  dy: Tensor,
  x: Tensor,
  wReal: Tensor,
  wImag: Tensor,
): { dx: Tensor; dwReal: Tensor; dwImag: Tensor } {
  const [dx, dwReal, dwImag] = tripleTensors(
    native.computeSpectralConv1DBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      unwrapNativeTensor(wReal),
      unwrapNativeTensor(wImag),
    ),
  );
  return { dx, dwReal, dwImag };
}

export function spectralConv2dBwd(
  dy: Tensor,
  x: Tensor,
  wRe: Tensor,
  wIm: Tensor,
  modesH: number,
  modesW: number,
): { dx: Tensor; dwRe: Tensor; dwIm: Tensor } {
  const [dx, dwRe, dwIm] = tripleTensors(
    native.computeSpectralConv2DBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      unwrapNativeTensor(wRe),
      unwrapNativeTensor(wIm),
      modesH,
      modesW,
    ),
  );
  return { dx, dwRe, dwIm };
}

export function e3CgTpBwd(
  dy: Tensor,
  x: Tensor,
  ySh: Tensor,
  w: Tensor,
): { dx: Tensor; dYSh: Tensor; dw: Tensor } {
  const [dx, dYSh, dw] = tripleTensors(
    native.computeE3CgTpBwd(
      unwrapNativeTensor(dy),
      unwrapNativeTensor(x),
      unwrapNativeTensor(ySh),
      unwrapNativeTensor(w),
    ),
  );
  return { dx, dYSh, dw };
}

export function gcnAggregateBwd(
  dout: Tensor,
  edgeSrc: Tensor,
  edgeDst: Tensor,
  edgeWeight: Tensor,
): Tensor {
  return wrapNativeTensor(
    native.computeGcnAggregateBwd(
      unwrapNativeTensor(dout),
      unwrapNativeTensor(edgeSrc),
      unwrapNativeTensor(edgeDst),
      unwrapNativeTensor(edgeWeight),
    ),
  );
}

export function lifStepBwd(
  dspikes: Tensor,
  dvNext: Tensor,
  vPre: Tensor,
  opts?: { beta?: number; threshold?: number; surrogateAlpha?: number },
): { dx: Tensor; dvPrev: Tensor } {
  const [dx, dvPrev] = pairTensors(
    native.computeLifStepBwd(
      unwrapNativeTensor(dspikes),
      unwrapNativeTensor(dvNext),
      unwrapNativeTensor(vPre),
      opts?.beta ?? null,
      opts?.threshold ?? null,
      opts?.surrogateAlpha ?? null,
    ),
  );
  return { dx, dvPrev };
}

export function lifStepExBwd(
  ds: Tensor,
  dvNext: Tensor,
  vPrev: Tensor,
  vPre: Tensor,
  betaPerNeuron: Float32Array | readonly number[],
  thresholdPerNeuron: Float32Array | readonly number[],
  opts?: {
    surrogate?: "fast_sigmoid" | "atan" | "superspike" | "super_spike" | "triangular";
    surrogateAlpha?: number;
    resetMode?: "soft" | "hard";
  },
): LifStepExBwdOutput {
  const res = native.computeLifStepExBwd(
    unwrapNativeTensor(ds),
    unwrapNativeTensor(dvNext),
    unwrapNativeTensor(vPrev),
    unwrapNativeTensor(vPre),
    toF32(betaPerNeuron),
    toF32(thresholdPerNeuron),
    opts?.surrogate ?? null,
    opts?.surrogateAlpha ?? null,
    opts?.resetMode ?? null,
  );
  return {
    dx: wrapNativeTensor(res.dx()),
    dvPrev: wrapNativeTensor(res.dvPrev()),
    dbeta: res.dbeta(),
  };
}

export function aelifStepBwd(
  dSpikes: Tensor,
  dVNext: Tensor,
  dWNext: Tensor,
  vPrev: Tensor,
  vPre: Tensor,
  opts?: {
    preset?: "adapting" | "bursting" | "tonic";
    surrogate?: "fast_sigmoid" | "atan" | "superspike" | "super_spike" | "triangular";
    surrogateAlpha?: number;
  },
): { dCurrent: Tensor; dvPrev: Tensor; dwPrev: Tensor } {
  const [dCurrent, dvPrev, dwPrev] = tripleTensors(
    native.computeAelifStepBwd(
      unwrapNativeTensor(dSpikes),
      unwrapNativeTensor(dVNext),
      unwrapNativeTensor(dWNext),
      unwrapNativeTensor(vPrev),
      unwrapNativeTensor(vPre),
      opts?.preset ?? null,
      opts?.surrogate ?? null,
      opts?.surrogateAlpha ?? null,
    ),
  );
  return { dCurrent, dvPrev, dwPrev };
}

export function parallelAssociativeScanBwd(
  a: Tensor,
  h: Tensor,
  dh: Tensor,
): { da: Tensor; db: Tensor } {
  const [da, db] = pairTensors(
    native.computeParallelAssociativeScanBwd(
      unwrapNativeTensor(a),
      unwrapNativeTensor(h),
      unwrapNativeTensor(dh),
    ),
  );
  return { da, db };
}

// ============================================================================
// Stateless Fused Optimizer Step Kernels
// ============================================================================

export function adamFusedStep(
  param: Tensor,
  grad: Tensor,
  m: Tensor,
  v: Tensor,
  lr: number,
  opts?: {
    beta1?: number;
    beta2?: number;
    eps?: number;
    weightDecay?: number;
    decoupledWd?: boolean;
    step?: number;
  },
): void {
  native.computeAdamFusedStep(
    unwrapNativeTensor(param),
    unwrapNativeTensor(grad),
    unwrapNativeTensor(m),
    unwrapNativeTensor(v),
    lr,
    opts?.beta1 ?? null,
    opts?.beta2 ?? null,
    opts?.eps ?? null,
    opts?.weightDecay ?? null,
    opts?.decoupledWd ?? null,
    opts?.step ?? null,
  );
}

export function rmspropFusedStep(
  param: Tensor,
  grad: Tensor,
  v: Tensor,
  buf: Tensor,
  gAvg: Tensor,
  lr: number,
  opts?: {
    alpha?: number;
    eps?: number;
    weightDecay?: number;
    momentum?: number;
    centered?: boolean;
  },
): void {
  native.computeRmspropFusedStep(
    unwrapNativeTensor(param),
    unwrapNativeTensor(grad),
    unwrapNativeTensor(v),
    unwrapNativeTensor(buf),
    unwrapNativeTensor(gAvg),
    lr,
    opts?.alpha ?? null,
    opts?.eps ?? null,
    opts?.weightDecay ?? null,
    opts?.momentum ?? null,
    opts?.centered ?? null,
  );
}

export function adagradFusedStep(
  param: Tensor,
  grad: Tensor,
  sumSq: Tensor,
  lr: number,
  opts?: { lrDecay?: number; weightDecay?: number; eps?: number; step?: number },
): void {
  native.computeAdagradFusedStep(
    unwrapNativeTensor(param),
    unwrapNativeTensor(grad),
    unwrapNativeTensor(sumSq),
    lr,
    opts?.lrDecay ?? null,
    opts?.weightDecay ?? null,
    opts?.eps ?? null,
    opts?.step ?? null,
  );
}

export function adadeltaFusedStep(
  param: Tensor,
  grad: Tensor,
  sqAvg: Tensor,
  accDelta: Tensor,
  opts?: { lr?: number; rho?: number; eps?: number; weightDecay?: number },
): void {
  native.computeAdadeltaFusedStep(
    unwrapNativeTensor(param),
    unwrapNativeTensor(grad),
    unwrapNativeTensor(sqAvg),
    unwrapNativeTensor(accDelta),
    opts?.lr ?? null,
    opts?.rho ?? null,
    opts?.eps ?? null,
    opts?.weightDecay ?? null,
  );
}

export function nadamFusedStep(
  param: Tensor,
  grad: Tensor,
  m: Tensor,
  v: Tensor,
  lr: number,
  opts?: {
    beta1?: number;
    beta2?: number;
    eps?: number;
    weightDecay?: number;
    muT?: number;
    muNext?: number;
    prodMuT?: number;
    prodMuNext?: number;
    step?: number;
  },
): void {
  native.computeNadamFusedStep(
    unwrapNativeTensor(param),
    unwrapNativeTensor(grad),
    unwrapNativeTensor(m),
    unwrapNativeTensor(v),
    lr,
    opts?.beta1 ?? null,
    opts?.beta2 ?? null,
    opts?.eps ?? null,
    opts?.weightDecay ?? null,
    opts?.muT ?? null,
    opts?.muNext ?? null,
    opts?.prodMuT ?? null,
    opts?.prodMuNext ?? null,
    opts?.step ?? null,
  );
}

export function radamFusedStep(
  param: Tensor,
  grad: Tensor,
  m: Tensor,
  v: Tensor,
  lr: number,
  opts?: { beta1?: number; beta2?: number; eps?: number; weightDecay?: number; step?: number },
): void {
  native.computeRadamFusedStep(
    unwrapNativeTensor(param),
    unwrapNativeTensor(grad),
    unwrapNativeTensor(m),
    unwrapNativeTensor(v),
    lr,
    opts?.beta1 ?? null,
    opts?.beta2 ?? null,
    opts?.eps ?? null,
    opts?.weightDecay ?? null,
    opts?.step ?? null,
  );
}

export function adafactorStep(
  param: Tensor,
  grad: Tensor,
  vRow: Tensor,
  lr: number,
  opts?: { beta2T?: number; eps1?: number; clipThreshold?: number; weightDecay?: number },
): void {
  native.computeAdafactorStep(
    unwrapNativeTensor(param),
    unwrapNativeTensor(grad),
    unwrapNativeTensor(vRow),
    lr,
    opts?.beta2T ?? null,
    opts?.eps1 ?? null,
    opts?.clipThreshold ?? null,
    opts?.weightDecay ?? null,
  );
}

// ============================================================================
// FP8 Scaled Linear, Fused Decode Micro-Ops, GGUF & Group-INT4 Quantized Linear
// ============================================================================

export function quantizeFp8E4m3(w: Tensor, perChannel = false): Fp8QuantizedWeightOutput {
  const res = native.computeQuantizeFp8E4m3(unwrapNativeTensor(w), perChannel);
  return {
    wFp8: wrapNativeTensor(res.wFp8),
    scale: wrapNativeTensor(res.scale),
  };
}

export function quantizeFp8E5m2(w: Tensor, perChannel = false): Fp8QuantizedWeightOutput {
  const res = native.computeQuantizeFp8E5m2(unwrapNativeTensor(w), perChannel);
  return {
    wFp8: wrapNativeTensor(res.wFp8),
    scale: wrapNativeTensor(res.scale),
  };
}

export function fp8ScaledLinear(
  x: Tensor,
  wFp8: Tensor,
  wScale: Tensor,
  isE5m2 = false,
  bias?: Tensor | null,
): Tensor {
  return wrapNativeTensor(
    native.computeFp8ScaledLinear(
      unwrapNativeTensor(x),
      unwrapNativeTensor(wFp8),
      unwrapNativeTensor(wScale),
      isE5m2,
      bias ? unwrapNativeTensor(bias) : null,
    ),
  );
}

export function fusedResidualRmsnorm(
  residual: Tensor,
  delta: Tensor,
  weight: Tensor,
  eps = 1e-6,
): FusedResidualRmsnormOutput {
  const res = native.computeFusedResidualRmsnorm(
    unwrapNativeTensor(residual),
    unwrapNativeTensor(delta),
    unwrapNativeTensor(weight),
    eps,
  );
  return {
    residual: wrapNativeTensor(res.residual),
    normed: wrapNativeTensor(res.normed),
  };
}

export function fusedSiluMul(gate: Tensor, up: Tensor): Tensor {
  return wrapNativeTensor(
    native.computeFusedSiluMul(unwrapNativeTensor(gate), unwrapNativeTensor(up)),
  );
}

export function ggufPackQ40(w: Tensor): Tensor {
  return wrapNativeTensor(native.computeGgufPackQ40(unwrapNativeTensor(w)));
}

export function ggufPackQ80(w: Tensor): Tensor {
  return wrapNativeTensor(native.computeGgufPackQ80(unwrapNativeTensor(w)));
}

export function ggufPackQ4K(w: Tensor): Tensor {
  return wrapNativeTensor(native.computeGgufPackQ4K(unwrapNativeTensor(w)));
}

export function ggufPackQ6K(w: Tensor): Tensor {
  return wrapNativeTensor(native.computeGgufPackQ6K(unwrapNativeTensor(w)));
}

export function ggufLinear(
  x: Tensor,
  rawBlocks: Tensor,
  outFeatures: number,
  inFeatures: number,
  scheme: GgufQuantSchemeName,
  bias?: Tensor | null,
): Tensor {
  return wrapNativeTensor(
    native.computeGgufLinear(
      unwrapNativeTensor(x),
      unwrapNativeTensor(rawBlocks),
      outFeatures,
      inFeatures,
      scheme,
      bias ? unwrapNativeTensor(bias) : null,
    ),
  );
}

export function groupInt4Pack(
  w: Tensor,
  groupSize: number,
  symmetric = false,
): GroupInt4PackedOutput {
  const res = native.computeGroupInt4Pack(unwrapNativeTensor(w), groupSize, symmetric);
  return {
    qweight: wrapNativeTensor(res.qweight),
    scales: wrapNativeTensor(res.scales),
    qzeros: res.qzeros ? wrapNativeTensor(res.qzeros) : null,
  };
}

export function groupInt4Linear(
  x: Tensor,
  qweight: Tensor,
  scales: Tensor,
  groupSize: number,
  qzeros?: Tensor | null,
  bias?: Tensor | null,
): Tensor {
  return wrapNativeTensor(
    native.computeGroupInt4Linear(
      unwrapNativeTensor(x),
      unwrapNativeTensor(qweight),
      unwrapNativeTensor(scales),
      groupSize,
      qzeros ? unwrapNativeTensor(qzeros) : null,
      bias ? unwrapNativeTensor(bias) : null,
    ),
  );
}

// ============================================================================
// Householder Gated DeltaProduct (GDP), AdaLN RMSNorm & Adaptive-Delta Looping
// ============================================================================

export function gatedDeltaProductRecurrence(
  q: Tensor,
  k: Tensor,
  v: Tensor,
  a: Tensor,
  b: Tensor,
  aLog: Tensor,
  dtBias: Tensor,
  state: Tensor,
  allowNegEigval = false,
): GatedDeltaProductOutput {
  const res = native.computeGatedDeltaProductRecurrence(
    unwrapNativeTensor(q),
    unwrapNativeTensor(k),
    unwrapNativeTensor(v),
    unwrapNativeTensor(a),
    unwrapNativeTensor(b),
    unwrapNativeTensor(aLog),
    unwrapNativeTensor(dtBias),
    unwrapNativeTensor(state),
    allowNegEigval,
  );
  return {
    out: wrapNativeTensor(res.out),
    state: wrapNativeTensor(res.state),
  };
}

export function adalnRmsnorm(
  x: Tensor,
  weight: Tensor,
  scale: Tensor,
  shift: Tensor,
  eps = 1e-6,
): Tensor {
  return wrapNativeTensor(
    native.computeAdalnRmsnorm(
      unwrapNativeTensor(x),
      unwrapNativeTensor(weight),
      unwrapNativeTensor(scale),
      unwrapNativeTensor(shift),
      eps,
    ),
  );
}

export function adaptiveDeltaStateUpdate(
  state: Tensor,
  proposal: Tensor,
  gateLogits: Tensor,
  baseAlphaRaw: Tensor,
): Tensor {
  return wrapNativeTensor(
    native.computeAdaptiveDeltaStateUpdate(
      unwrapNativeTensor(state),
      unwrapNativeTensor(proposal),
      unwrapNativeTensor(gateLogits),
      unwrapNativeTensor(baseAlphaRaw),
    ),
  );
}

// ============================================================================
// Multimodal Frontier: Radial/SVG2/Sage Attention, TDT ASR, FAST DCT Action Codec
// ============================================================================

export function radialSpatiotemporalAttn(
  q: Tensor,
  k: Tensor,
  v: Tensor,
  frames: number,
  spatialTokens: number,
  baseBandWidth: number,
  causalTemporal = false,
): SparseAttnOutput {
  const res = native.computeRadialSpatiotemporalAttn(
    unwrapNativeTensor(q),
    unwrapNativeTensor(k),
    unwrapNativeTensor(v),
    frames,
    spatialTokens,
    baseBandWidth,
    causalTemporal,
  );
  return {
    out: wrapNativeTensor(res.out),
    activeDensity: res.activeDensity,
  };
}

export function svg2SemanticBlockSparseAttn(
  q: Tensor,
  k: Tensor,
  v: Tensor,
  numClusters: number,
  topKClusters: number,
  kmeansIters = 4,
  causal = false,
): SparseAttnOutput {
  const res = native.computeSvg2SemanticBlockSparseAttn(
    unwrapNativeTensor(q),
    unwrapNativeTensor(k),
    unwrapNativeTensor(v),
    numClusters,
    topKClusters,
    kmeansIters,
    causal,
  );
  return {
    out: wrapNativeTensor(res.out),
    activeDensity: res.activeDensity,
  };
}

export function sageSmoothQuantAttn(
  q: Tensor,
  k: Tensor,
  v: Tensor,
  blockSize = 64,
  causal = false,
): Tensor {
  return wrapNativeTensor(
    native.computeSageSmoothQuantAttn(
      unwrapNativeTensor(q),
      unwrapNativeTensor(k),
      unwrapNativeTensor(v),
      blockSize,
      causal,
    ),
  );
}

export function tdtTransducerForwardLoss(
  tokenLogits: Tensor,
  durationLogits: Tensor,
  targets: readonly (readonly number[])[],
  inputLengths: readonly number[],
  durations: readonly number[],
  blankId = 0,
): number {
  return native.computeTdtTransducerForwardLoss(
    unwrapNativeTensor(tokenLogits),
    unwrapNativeTensor(durationLogits),
    targets.map((row) => [...row]),
    [...inputLengths],
    [...durations],
    blankId,
  );
}

export function tdtGreedyDecode(
  tokenLogits: Tensor,
  durationLogits: Tensor,
  durations: readonly number[],
  blankId = 0,
  maxSymbolsPerStep = 10,
): TdtGreedyDecodeResult {
  return native.computeTdtGreedyDecode(
    unwrapNativeTensor(tokenLogits),
    unwrapNativeTensor(durationLogits),
    [...durations],
    blankId,
    maxSymbolsPerStep,
  );
}

export function fastDctActionEncode(actions: Tensor, scale = 10.0): FastDctActionEncodeOutput {
  const res = native.computeFastDctActionEncode(unwrapNativeTensor(actions), scale);
  return {
    tokens: wrapNativeTensor(res.tokens),
    coeffs: wrapNativeTensor(res.coeffs),
  };
}

export function fastDctActionDecode(tokens: Tensor, scale = 10.0): Tensor {
  return wrapNativeTensor(native.computeFastDctActionDecode(unwrapNativeTensor(tokens), scale));
}

// ============================================================================
// Native CUTLASS 3.x CuTe, Composable EVT, and SubCubic-LLM (arXiv:2612.40290)
// ============================================================================

export type EvtActivationName = "none" | "relu" | "gelu" | "silu" | "swiglu_interleaved";

export interface EvtMatmulOptions {
  transposeB?: boolean;
  bias?: Tensor | null;
  residual?: Tensor | null;
  alpha?: number;
  beta?: number;
  activation?: EvtActivationName;
  roundBf16?: boolean;
}

export type SubCubicRecursionName = "auto" | "cubic" | "sw_level1" | "sw_level2";

export type SubCubicPrecisionModeName =
  | "fp32"
  | "bf16"
  | "fp8_e4m3_bf16_out"
  | "fp4_e2m1_bf16_out";

export interface SubCubicOptions {
  recursion?: SubCubicRecursionName;
  precision?: SubCubicPrecisionModeName;
  enablePermutation?: boolean;
  cubicCutoffMinDim?: number;
  sw2MinDim?: number;
  seed?: bigint | number;
}

export interface SubCubicPlanOptions extends SubCubicOptions {
  cudaSmMajor?: number;
  cudaSmMinor?: number;
}

/** Evaluates the exact CuTe involutive XOR SMEM swizzle `Swizzle<B, M, S>(offset)`. */
export function cuteSwizzleOffset(
  bBits: number,
  mBase: number,
  sShift: number,
  offset: number,
): number {
  return native.computeCuteSwizzleOffset(bBits, mBase, sShift, offset);
}

/** Executes a fused CUTLASS 3.x Epilogue Visitor Tree GEMM. */
export function evtMatmul(a: Tensor, b: Tensor, options?: EvtMatmulOptions): Tensor {
  return wrapNativeTensor(
    native.computeEvtMatmul(
      unwrapNativeTensor(a),
      unwrapNativeTensor(b),
      options?.transposeB ?? null,
      options?.bias ? unwrapNativeTensor(options.bias) : null,
      options?.residual ? unwrapNativeTensor(options.residual) : null,
      options?.alpha ?? null,
      options?.beta ?? null,
      options?.activation ?? null,
      options?.roundBf16 ?? null,
    ),
  );
}

/** Selects the SubCubic-LLM Strassen-Winograd recursion plan and CUTLASS mainloop schedule. */
export function subcubicSelectPlan(
  m: number,
  n: number,
  k: number,
  options?: SubCubicPlanOptions,
): SubCubicPlanInfo {
  return native.computeSubcubicSelectPlan(
    m,
    n,
    k,
    options?.recursion ?? null,
    options?.precision ?? null,
    options?.enablePermutation ?? null,
    options?.cubicCutoffMinDim ?? null,
    options?.sw2MinDim ?? null,
    options?.seed === undefined ? null : BigInt(options.seed),
    options?.cudaSmMajor ?? null,
    options?.cudaSmMinor ?? null,
  );
}

/** Executes SubCubic-LLM (`arXiv:2612.40290`) Strassen-Winograd GEMM `C = A @ B`. */
export function subcubicMatmul(a: Tensor, b: Tensor, options?: SubCubicOptions): Tensor {
  return wrapNativeTensor(
    native.computeSubcubicMatmul(
      unwrapNativeTensor(a),
      unwrapNativeTensor(b),
      options?.recursion ?? null,
      options?.precision ?? null,
      options?.enablePermutation ?? null,
      options?.cubicCutoffMinDim ?? null,
      options?.sw2MinDim ?? null,
      options?.seed === undefined ? null : BigInt(options.seed),
    ),
  );
}

/** Executes fused SubCubic-LLM SwiGLU `out[i, j] = silu((x @ wGate)[i, j]) * (x @ wUp)[i, j]`. */
export function subcubicMatmulSwigluFused(
  x: Tensor,
  wUp: Tensor,
  wGate: Tensor,
  options?: SubCubicOptions,
): Tensor {
  return wrapNativeTensor(
    native.computeSubcubicMatmulSwigluFused(
      unwrapNativeTensor(x),
      unwrapNativeTensor(wUp),
      unwrapNativeTensor(wGate),
      options?.recursion ?? null,
      options?.precision ?? null,
      options?.enablePermutation ?? null,
      options?.cubicCutoffMinDim ?? null,
      options?.sw2MinDim ?? null,
      options?.seed === undefined ? null : BigInt(options.seed),
    ),
  );
}
