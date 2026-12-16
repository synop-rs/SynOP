import {
  native,
  type NativeAdafactorHandle,
  type NativeAdamWHandle,
  type NativeDualTensorHandle,
  type NativeGradAccumulatorHandle,
  type NativeGradScalerHandle,
  type NativeGradStoreHandle,
  type NativeLrOptimizerHandle,
  type NativeMuonHandle,
  type NativeReduceLrOnPlateauHandle,
  type NativeStepOptimizerHandle,
  type NativeTapeHandle,
  type NativeTrackedTensorHandle,
  type TapeLossNode,
} from "./native.js";
import type {
  AutogradRuntimeCatalog,
  LbfgsEvalResult,
  LbfgsStepResult,
  NativeAdamWCtorExt,
  NativeForwardDualGuardHandle,
  NativeImplicitIftSolverHandle,
  NativeLbfgsHandle,
  NativeLrSchedulerHandle,
  NativeNeuralOdeAdjointHandle,
  NativeOptimizerStateDictHandle,
  NativeParamGroupHandle,
  OptimizerStateTensorEntry,
} from "./native_wave_b.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export type {
  AutogradRuntimeCatalog,
  LbfgsEvalResult,
  LbfgsStepResult,
  OptimizerStateTensorEntry,
  TapeLossNode,
};

function toF32(v: Float32Array | readonly number[]): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

const TRACKED_HANDLE = Symbol("synop.autograd.tracked");
const TAPE_HANDLE = Symbol("synop.autograd.tape");
const PARAM_GROUP_HANDLE = Symbol("synop.autograd.paramGroup");
const OPT_STATE_HANDLE = Symbol("synop.autograd.optState");
const ADAMW_HANDLE = Symbol("synop.autograd.adamw");
const DUAL_HANDLE = Symbol("synop.autograd.dual");

export class TrackedTensor {
  readonly [TRACKED_HANDLE]: NativeTrackedTensorHandle;

  /** @internal */
  static _fromNative(handle: NativeTrackedTensorHandle): TrackedTensor {
    return new TrackedTensor(handle);
  }

  private constructor(handle: NativeTrackedTensorHandle) {
    this[TRACKED_HANDLE] = handle;
  }

  get id(): number {
    return this[TRACKED_HANDLE].id;
  }
  get requiresGrad(): boolean {
    return this[TRACKED_HANDLE].requiresGrad;
  }
  get shape(): number[] {
    return this[TRACKED_HANDLE].shape;
  }
  tensor(): Tensor {
    return wrapNativeTensor(this[TRACKED_HANDLE].tensor());
  }
}

/** @internal */
export function unwrapTracked(t: TrackedTensor): NativeTrackedTensorHandle {
  return t[TRACKED_HANDLE];
}

/** @internal */
export function unwrapTape(t: Tape): NativeTapeHandle {
  return t[TAPE_HANDLE];
}

export class GradStore {
  readonly #inner: NativeGradStoreHandle;

  /** @internal */
  static _fromNative(handle: NativeGradStoreHandle): GradStore {
    return new GradStore(handle);
  }

  private constructor(handle: NativeGradStoreHandle) {
    this.#inner = handle;
  }

  get(tracked: TrackedTensor): Tensor | null {
    const h = this.#inner.get(tracked[TRACKED_HANDLE]);
    return h ? wrapNativeTensor(h) : null;
  }

  getById(nodeId: number): Tensor | null {
    const h = this.#inner.getById(nodeId);
    return h ? wrapNativeTensor(h) : null;
  }
}

export class Tape {
  readonly [TAPE_HANDLE]: NativeTapeHandle;

  constructor() {
    this[TAPE_HANDLE] = new native.NativeTape();
  }

  leaf(tensor: Tensor, requiresGrad = true): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].leaf(unwrapNativeTensor(tensor), requiresGrad),
    );
  }
  add(a: TrackedTensor, b: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].add(a[TRACKED_HANDLE], b[TRACKED_HANDLE]),
    );
  }
  sub(a: TrackedTensor, b: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].sub(a[TRACKED_HANDLE], b[TRACKED_HANDLE]),
    );
  }
  mul(a: TrackedTensor, b: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].mul(a[TRACKED_HANDLE], b[TRACKED_HANDLE]),
    );
  }
  div(a: TrackedTensor, b: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].div(a[TRACKED_HANDLE], b[TRACKED_HANDLE]),
    );
  }
  scale(x: TrackedTensor, factor: number): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].scale(x[TRACKED_HANDLE], factor));
  }
  matmul(a: TrackedTensor, b: TrackedTensor, transposeB = false): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].matmul(a[TRACKED_HANDLE], b[TRACKED_HANDLE], transposeB),
    );
  }
  addBias(x: TrackedTensor, bias: TrackedTensor, axis: number): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].addBias(x[TRACKED_HANDLE], bias[TRACKED_HANDLE], axis),
    );
  }
  reshape(x: TrackedTensor, newDims: readonly number[]): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].reshape(x[TRACKED_HANDLE], [...newDims]));
  }
  permute(x: TrackedTensor, perm: readonly number[]): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].permute(x[TRACKED_HANDLE], [...perm]));
  }
  cat(tensors: readonly TrackedTensor[], dim: number): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].cat(
        tensors.map((t) => t[TRACKED_HANDLE]),
        dim,
      ),
    );
  }
  stack(tensors: readonly TrackedTensor[], dim: number): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].stack(
        tensors.map((t) => t[TRACKED_HANDLE]),
        dim,
      ),
    );
  }
  sumDim(x: TrackedTensor, dim: number, keepdim = false): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].sumDim(x[TRACKED_HANDLE], dim, keepdim));
  }
  meanDim(x: TrackedTensor, dim: number, keepdim = false): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].meanDim(x[TRACKED_HANDLE], dim, keepdim));
  }
  rmsnorm(x: TrackedTensor, w: TrackedTensor, eps = 1e-5): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].rmsnorm(x[TRACKED_HANDLE], w[TRACKED_HANDLE], eps),
    );
  }
  layernorm(
    x: TrackedTensor,
    gamma: TrackedTensor,
    beta: TrackedTensor,
    eps = 1e-5,
  ): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].layernorm(x[TRACKED_HANDLE], gamma[TRACKED_HANDLE], beta[TRACKED_HANDLE], eps),
    );
  }
  groupnorm(
    x: TrackedTensor,
    gamma: TrackedTensor,
    beta: TrackedTensor,
    numGroups: number,
    eps = 1e-5,
  ): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].groupnorm(
        x[TRACKED_HANDLE],
        gamma[TRACKED_HANDLE],
        beta[TRACKED_HANDLE],
        numGroups,
        eps,
      ),
    );
  }
  softmax(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].softmax(x[TRACKED_HANDLE]));
  }
  logSoftmax(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].logSoftmax(x[TRACKED_HANDLE]));
  }
  swiglu(gate: TrackedTensor, up: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].swiglu(gate[TRACKED_HANDLE], up[TRACKED_HANDLE]),
    );
  }
  sdpa(q: TrackedTensor, k: TrackedTensor, v: TrackedTensor, isCausal = false): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].sdpa(q[TRACKED_HANDLE], k[TRACKED_HANDLE], v[TRACKED_HANDLE], isCausal),
    );
  }
  conv1d(
    x: TrackedTensor,
    w: TrackedTensor,
    opts?: {
      bias?: TrackedTensor;
      stride?: number;
      padding?: number;
      dilation?: number;
      groups?: number;
    },
  ): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].conv1D(
        x[TRACKED_HANDLE],
        w[TRACKED_HANDLE],
        opts?.bias ? opts.bias[TRACKED_HANDLE] : null,
        opts?.stride ?? null,
        opts?.padding ?? null,
        opts?.dilation ?? null,
        opts?.groups ?? null,
      ),
    );
  }
  conv2d(
    x: TrackedTensor,
    w: TrackedTensor,
    opts?: {
      bias?: TrackedTensor;
      stride?: readonly [number, number];
      padding?: readonly [number, number];
      dilation?: readonly [number, number];
      groups?: number;
    },
  ): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].conv2D(
        x[TRACKED_HANDLE],
        w[TRACKED_HANDLE],
        opts?.bias ? opts.bias[TRACKED_HANDLE] : null,
        opts?.stride ? [...opts.stride] : null,
        opts?.padding ? [...opts.padding] : null,
        opts?.dilation ? [...opts.dilation] : null,
        opts?.groups ?? null,
      ),
    );
  }
  maxPool2d(
    x: TrackedTensor,
    kernel: readonly [number, number],
    opts?: { stride?: readonly [number, number]; padding?: readonly [number, number] },
  ): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].maxPool2D(
        x[TRACKED_HANDLE],
        [...kernel],
        opts?.stride ? [...opts.stride] : null,
        opts?.padding ? [...opts.padding] : null,
      ),
    );
  }
  avgPool2d(
    x: TrackedTensor,
    kernel: readonly [number, number],
    opts?: { stride?: readonly [number, number]; padding?: readonly [number, number] },
  ): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].avgPool2D(
        x[TRACKED_HANDLE],
        [...kernel],
        opts?.stride ? [...opts.stride] : null,
        opts?.padding ? [...opts.padding] : null,
      ),
    );
  }
  adaptiveAvgPool2d(x: TrackedTensor, outHw: readonly [number, number]): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].adaptiveAvgPool2D(x[TRACKED_HANDLE], [...outHw]),
    );
  }
  lifStep(
    x: TrackedTensor,
    vPrev: TrackedTensor,
    opts?: { beta?: number; threshold?: number; surrogateAlpha?: number },
  ): { spikes: TrackedTensor; vNext: TrackedTensor } {
    const res = this[TAPE_HANDLE].lifStep(
      x[TRACKED_HANDLE],
      vPrev[TRACKED_HANDLE],
      opts?.beta ?? null,
      opts?.threshold ?? null,
      opts?.surrogateAlpha ?? null,
    );
    return {
      spikes: TrackedTensor._fromNative(res.spikes()),
      vNext: TrackedTensor._fromNative(res.vNext()),
    };
  }
  ssmScan(
    x: TrackedTensor,
    a: TrackedTensor,
    bIn: TrackedTensor,
    cOut: TrackedTensor,
  ): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].ssmScan(
        x[TRACKED_HANDLE],
        a[TRACKED_HANDLE],
        bIn[TRACKED_HANDLE],
        cOut[TRACKED_HANDLE],
      ),
    );
  }
  dropout(x: TrackedTensor, p = 0.1, seed?: bigint | number): TrackedTensor {
    return TrackedTensor._fromNative(
      this[TAPE_HANDLE].dropout(x[TRACKED_HANDLE], p, seed === undefined ? null : BigInt(seed)),
    );
  }
  relu(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].relu(x[TRACKED_HANDLE]));
  }
  gelu(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].gelu(x[TRACKED_HANDLE]));
  }
  silu(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].silu(x[TRACKED_HANDLE]));
  }
  sigmoid(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].sigmoid(x[TRACKED_HANDLE]));
  }
  tanh(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].tanh(x[TRACKED_HANDLE]));
  }
  exp(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].exp(x[TRACKED_HANDLE]));
  }
  log(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].log(x[TRACKED_HANDLE]));
  }
  sqrt(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].sqrt(x[TRACKED_HANDLE]));
  }
  abs(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].abs(x[TRACKED_HANDLE]));
  }
  neg(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].neg(x[TRACKED_HANDLE]));
  }
  sin(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].sin(x[TRACKED_HANDLE]));
  }
  cos(x: TrackedTensor): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].cos(x[TRACKED_HANDLE]));
  }
  powScalar(x: TrackedTensor, p: number): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].powScalar(x[TRACKED_HANDLE], p));
  }
  clamp(x: TrackedTensor, lo: number, hi: number): TrackedTensor {
    return TrackedTensor._fromNative(this[TAPE_HANDLE].clamp(x[TRACKED_HANDLE], lo, hi));
  }
  crossEntropyLoss(logits: TrackedTensor, targets: Tensor): TapeLossNode {
    return this[TAPE_HANDLE].crossEntropyLoss(logits[TRACKED_HANDLE], unwrapNativeTensor(targets));
  }
  nllLoss(
    logProbs: TrackedTensor,
    targets: Tensor,
    opts?: { ignoreIndex?: number; reduction?: "mean" | "sum" | "none" },
  ): TapeLossNode {
    return this[TAPE_HANDLE].nllLoss(
      logProbs[TRACKED_HANDLE],
      unwrapNativeTensor(targets),
      opts?.ignoreIndex ?? null,
      opts?.reduction ?? null,
    );
  }
  mseLoss(pred: TrackedTensor, target: Tensor): TapeLossNode {
    return this[TAPE_HANDLE].mseLoss(pred[TRACKED_HANDLE], unwrapNativeTensor(target));
  }
  l1Loss(pred: TrackedTensor, target: Tensor): TapeLossNode {
    return this[TAPE_HANDLE].l1Loss(pred[TRACKED_HANDLE], unwrapNativeTensor(target));
  }
  huberLoss(pred: TrackedTensor, target: Tensor, delta = 1.0): TapeLossNode {
    return this[TAPE_HANDLE].huberLoss(pred[TRACKED_HANDLE], unwrapNativeTensor(target), delta);
  }
  smoothL1Loss(
    pred: TrackedTensor,
    target: Tensor,
    beta = 1.0,
    reduction: "mean" | "sum" | "none" = "mean",
  ): TapeLossNode {
    return this[TAPE_HANDLE].smoothL1Loss(
      pred[TRACKED_HANDLE],
      unwrapNativeTensor(target),
      beta,
      reduction,
    );
  }
  bceWithLogitsLoss(logits: TrackedTensor, targets: Tensor): TapeLossNode {
    return this[TAPE_HANDLE].bceWithLogitsLoss(logits[TRACKED_HANDLE], unwrapNativeTensor(targets));
  }
  klDivLoss(logProbs: TrackedTensor, targetProbs: Tensor): TapeLossNode {
    return this[TAPE_HANDLE].klDivLoss(logProbs[TRACKED_HANDLE], unwrapNativeTensor(targetProbs));
  }
  backward(root: TrackedTensor, gradOut?: Tensor): GradStore {
    return GradStore._fromNative(
      this[TAPE_HANDLE].backward(
        root[TRACKED_HANDLE],
        gradOut ? unwrapNativeTensor(gradOut) : null,
      ),
    );
  }
  backwardFromLoss(lossId: number): GradStore {
    return GradStore._fromNative(this[TAPE_HANDLE].backwardFromLoss(lossId));
  }
}

export class ParamGroup {
  readonly [PARAM_GROUP_HANDLE]: NativeParamGroupHandle;
  constructor(paramIndices: readonly number[], lr: number, weightDecay?: number) {
    this[PARAM_GROUP_HANDLE] = new native.NativeParamGroup(
      [...paramIndices],
      lr,
      weightDecay ?? null,
    );
  }
  get paramIndices(): number[] {
    return this[PARAM_GROUP_HANDLE].paramIndices;
  }
  get lr(): number {
    return this[PARAM_GROUP_HANDLE].lr;
  }
  get weightDecay(): number {
    return this[PARAM_GROUP_HANDLE].weightDecay;
  }
}

export class OptimizerStateDict {
  readonly [OPT_STATE_HANDLE]: NativeOptimizerStateDictHandle;
  /** @internal */
  static _fromNative(handle: NativeOptimizerStateDictHandle): OptimizerStateDict {
    return new OptimizerStateDict(handle);
  }
  constructor(optimizerTypeOrHandle: string | NativeOptimizerStateDictHandle, stepCount?: number) {
    if (typeof optimizerTypeOrHandle === "string") {
      this[OPT_STATE_HANDLE] = new native.NativeOptimizerStateDict(
        optimizerTypeOrHandle,
        stepCount ?? null,
      );
    } else {
      this[OPT_STATE_HANDLE] = optimizerTypeOrHandle;
    }
  }
  get optimizerType(): string {
    return this[OPT_STATE_HANDLE].optimizerType;
  }
  get stepCount(): number {
    return this[OPT_STATE_HANDLE].stepCount;
  }
  tensorKeys(): string[] {
    return this[OPT_STATE_HANDLE].tensorKeys();
  }
  tensorEntries(): OptimizerStateTensorEntry[] {
    return this[OPT_STATE_HANDLE].tensorEntries();
  }
  insertTensor(
    key: string,
    shape: readonly number[],
    values: Float32Array | readonly number[],
  ): void {
    this[OPT_STATE_HANDLE].insertTensor(key, [...shape], toF32(values));
  }
}

export class AdamW {
  readonly [ADAMW_HANDLE]: NativeAdamWHandle;
  private static _fromNative(handle: NativeAdamWHandle): AdamW {
    const inst = Object.create(AdamW.prototype) as AdamW;
    (inst as { [ADAMW_HANDLE]: NativeAdamWHandle })[ADAMW_HANDLE] = handle;
    return inst;
  }
  constructor(
    params: readonly Tensor[],
    opts?: {
      lr?: number;
      beta1?: number;
      beta2?: number;
      eps?: number;
      weightDecay?: number;
      amsgrad?: boolean;
    },
  ) {
    this[ADAMW_HANDLE] = new native.NativeAdamW(
      params.map(unwrapNativeTensor),
      opts?.lr ?? null,
      opts?.beta1 ?? null,
      opts?.beta2 ?? null,
      opts?.eps ?? null,
      opts?.weightDecay ?? null,
      opts?.amsgrad ?? null,
    );
  }
  static withParamGroups(
    params: readonly Tensor[],
    paramGroups: readonly ParamGroup[],
    opts?: {
      lr?: number;
      beta1?: number;
      beta2?: number;
      eps?: number;
      weightDecay?: number;
      amsgrad?: boolean;
    },
  ): AdamW {
    const ctor = native.NativeAdamW as unknown as NativeAdamWCtorExt;
    return AdamW._fromNative(
      ctor.withParamGroups(
        params.map(unwrapNativeTensor),
        paramGroups.map((g) => g[PARAM_GROUP_HANDLE]),
        opts?.lr ?? null,
        opts?.beta1 ?? null,
        opts?.beta2 ?? null,
        opts?.eps ?? null,
        opts?.weightDecay ?? null,
        opts?.amsgrad ?? null,
      ),
    );
  }
  get lr(): number {
    return this[ADAMW_HANDLE].lr;
  }
  setLr(lr: number): void {
    this[ADAMW_HANDLE].setLr(lr);
  }
  setGroupLr(groupIdx: number, lr: number): void {
    this[ADAMW_HANDLE].setGroupLr(groupIdx, lr);
  }
  get stepCount(): number {
    return this[ADAMW_HANDLE].stepCount;
  }
  stateDict(): OptimizerStateDict {
    return OptimizerStateDict._fromNative(this[ADAMW_HANDLE].stateDict());
  }
  loadStateDict(state: OptimizerStateDict): void {
    this[ADAMW_HANDLE].loadStateDict(state[OPT_STATE_HANDLE]);
  }
  step(params: readonly Tensor[], grads: readonly Tensor[]): Tensor[] {
    return this[ADAMW_HANDLE]
      .step(params.map(unwrapNativeTensor), grads.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}

export class Adam {
  readonly #inner: NativeLrOptimizerHandle;
  constructor(
    params: readonly Tensor[],
    opts?: {
      lr?: number;
      beta1?: number;
      beta2?: number;
      eps?: number;
      weightDecay?: number;
      amsgrad?: boolean;
    },
  ) {
    this.#inner = new native.NativeAdam(
      params.map(unwrapNativeTensor),
      opts?.lr ?? null,
      opts?.beta1 ?? null,
      opts?.beta2 ?? null,
      opts?.eps ?? null,
      opts?.weightDecay ?? null,
      opts?.amsgrad ?? null,
    );
  }
  get lr(): number {
    return this.#inner.lr;
  }
  setLr(lr: number): void {
    this.#inner.setLr(lr);
  }
  stateDict(): OptimizerStateDict {
    return OptimizerStateDict._fromNative(this.#inner.stateDict());
  }
  loadStateDict(state: OptimizerStateDict): void {
    this.#inner.loadStateDict(state[OPT_STATE_HANDLE]);
  }
  step(params: readonly Tensor[], grads: readonly Tensor[]): Tensor[] {
    return this.#inner
      .step(params.map(unwrapNativeTensor), grads.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}

export class Sgd {
  readonly #inner: NativeLrOptimizerHandle;
  constructor(
    params: readonly Tensor[],
    opts?: { lr?: number; momentum?: number; weightDecay?: number; nesterov?: boolean },
  ) {
    this.#inner = new native.NativeSgd(
      params.map(unwrapNativeTensor),
      opts?.lr ?? null,
      opts?.momentum ?? null,
      opts?.weightDecay ?? null,
      opts?.nesterov ?? null,
    );
  }
  get lr(): number {
    return this.#inner.lr;
  }
  setLr(lr: number): void {
    this.#inner.setLr(lr);
  }
  stateDict(): OptimizerStateDict {
    return OptimizerStateDict._fromNative(this.#inner.stateDict());
  }
  loadStateDict(state: OptimizerStateDict): void {
    this.#inner.loadStateDict(state[OPT_STATE_HANDLE]);
  }
  step(params: readonly Tensor[], grads: readonly Tensor[]): Tensor[] {
    return this.#inner
      .step(params.map(unwrapNativeTensor), grads.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}

export class Rmsprop {
  readonly #inner: NativeStepOptimizerHandle;
  constructor(
    params: readonly Tensor[],
    opts?: {
      lr?: number;
      alpha?: number;
      eps?: number;
      weightDecay?: number;
      momentum?: number;
      centered?: boolean;
    },
  ) {
    this.#inner = new native.NativeRmsprop(
      params.map(unwrapNativeTensor),
      opts?.lr ?? null,
      opts?.alpha ?? null,
      opts?.eps ?? null,
      opts?.weightDecay ?? null,
      opts?.momentum ?? null,
      opts?.centered ?? null,
    );
  }
  get lr(): number {
    return this.#inner.lr;
  }
  setLr(lr: number): void {
    this.#inner.setLr(lr);
  }
  stateDict(): OptimizerStateDict {
    return OptimizerStateDict._fromNative(this.#inner.stateDict());
  }
  loadStateDict(state: OptimizerStateDict): void {
    this.#inner.loadStateDict(state[OPT_STATE_HANDLE]);
  }
  step(params: readonly Tensor[], grads: readonly Tensor[]): Tensor[] {
    return this.#inner
      .step(params.map(unwrapNativeTensor), grads.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}

export class Adagrad {
  readonly #inner: NativeStepOptimizerHandle;
  constructor(
    params: readonly Tensor[],
    opts?: { lr?: number; lrDecay?: number; weightDecay?: number; eps?: number },
  ) {
    this.#inner = new native.NativeAdagrad(
      params.map(unwrapNativeTensor),
      opts?.lr ?? null,
      opts?.lrDecay ?? null,
      opts?.weightDecay ?? null,
      opts?.eps ?? null,
    );
  }
  get lr(): number {
    return this.#inner.lr;
  }
  setLr(lr: number): void {
    this.#inner.setLr(lr);
  }
  stateDict(): OptimizerStateDict {
    return OptimizerStateDict._fromNative(this.#inner.stateDict());
  }
  loadStateDict(state: OptimizerStateDict): void {
    this.#inner.loadStateDict(state[OPT_STATE_HANDLE]);
  }
  step(params: readonly Tensor[], grads: readonly Tensor[]): Tensor[] {
    return this.#inner
      .step(params.map(unwrapNativeTensor), grads.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}

export class Adadelta {
  readonly #inner: NativeStepOptimizerHandle;
  constructor(
    params: readonly Tensor[],
    opts?: { lr?: number; rho?: number; eps?: number; weightDecay?: number },
  ) {
    this.#inner = new native.NativeAdadelta(
      params.map(unwrapNativeTensor),
      opts?.lr ?? null,
      opts?.rho ?? null,
      opts?.eps ?? null,
      opts?.weightDecay ?? null,
    );
  }
  get lr(): number {
    return this.#inner.lr;
  }
  setLr(lr: number): void {
    this.#inner.setLr(lr);
  }
  stateDict(): OptimizerStateDict {
    return OptimizerStateDict._fromNative(this.#inner.stateDict());
  }
  loadStateDict(state: OptimizerStateDict): void {
    this.#inner.loadStateDict(state[OPT_STATE_HANDLE]);
  }
  step(params: readonly Tensor[], grads: readonly Tensor[]): Tensor[] {
    return this.#inner
      .step(params.map(unwrapNativeTensor), grads.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}

export class NAdam {
  readonly #inner: NativeStepOptimizerHandle;
  constructor(
    params: readonly Tensor[],
    opts?: {
      lr?: number;
      beta1?: number;
      beta2?: number;
      eps?: number;
      weightDecay?: number;
      momentumDecay?: number;
    },
  ) {
    this.#inner = new native.NativeNAdam(
      params.map(unwrapNativeTensor),
      opts?.lr ?? null,
      opts?.beta1 ?? null,
      opts?.beta2 ?? null,
      opts?.eps ?? null,
      opts?.weightDecay ?? null,
      opts?.momentumDecay ?? null,
    );
  }
  get lr(): number {
    return this.#inner.lr;
  }
  setLr(lr: number): void {
    this.#inner.setLr(lr);
  }
  stateDict(): OptimizerStateDict {
    return OptimizerStateDict._fromNative(this.#inner.stateDict());
  }
  loadStateDict(state: OptimizerStateDict): void {
    this.#inner.loadStateDict(state[OPT_STATE_HANDLE]);
  }
  step(params: readonly Tensor[], grads: readonly Tensor[]): Tensor[] {
    return this.#inner
      .step(params.map(unwrapNativeTensor), grads.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}

export class RAdam {
  readonly #inner: NativeStepOptimizerHandle;
  constructor(
    params: readonly Tensor[],
    opts?: {
      lr?: number;
      beta1?: number;
      beta2?: number;
      eps?: number;
      weightDecay?: number;
    },
  ) {
    this.#inner = new native.NativeRAdam(
      params.map(unwrapNativeTensor),
      opts?.lr ?? null,
      opts?.beta1 ?? null,
      opts?.beta2 ?? null,
      opts?.eps ?? null,
      opts?.weightDecay ?? null,
    );
  }
  get lr(): number {
    return this.#inner.lr;
  }
  setLr(lr: number): void {
    this.#inner.setLr(lr);
  }
  stateDict(): OptimizerStateDict {
    return OptimizerStateDict._fromNative(this.#inner.stateDict());
  }
  loadStateDict(state: OptimizerStateDict): void {
    this.#inner.loadStateDict(state[OPT_STATE_HANDLE]);
  }
  step(params: readonly Tensor[], grads: readonly Tensor[]): Tensor[] {
    return this.#inner
      .step(params.map(unwrapNativeTensor), grads.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}

export class Lion {
  readonly #inner: NativeStepOptimizerHandle;
  constructor(
    params: readonly Tensor[],
    opts?: { lr?: number; beta1?: number; beta2?: number; weightDecay?: number },
  ) {
    this.#inner = new native.NativeLion(
      params.map(unwrapNativeTensor),
      opts?.lr ?? null,
      opts?.beta1 ?? null,
      opts?.beta2 ?? null,
      opts?.weightDecay ?? null,
    );
  }
  get lr(): number {
    return this.#inner.lr;
  }
  setLr(lr: number): void {
    this.#inner.setLr(lr);
  }
  stateDict(): OptimizerStateDict {
    return OptimizerStateDict._fromNative(this.#inner.stateDict());
  }
  loadStateDict(state: OptimizerStateDict): void {
    this.#inner.loadStateDict(state[OPT_STATE_HANDLE]);
  }
  step(params: readonly Tensor[], grads: readonly Tensor[]): Tensor[] {
    return this.#inner
      .step(params.map(unwrapNativeTensor), grads.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}

export class Adafactor {
  readonly #inner: NativeAdafactorHandle;
  constructor(
    params: readonly Tensor[],
    opts?: {
      lr?: number;
      decayRate?: number;
      eps1?: number;
      clipThreshold?: number;
      weightDecay?: number;
    },
  ) {
    this.#inner = new native.NativeAdafactor(
      params.map(unwrapNativeTensor),
      opts?.lr ?? null,
      opts?.decayRate ?? null,
      opts?.eps1 ?? null,
      opts?.clipThreshold ?? null,
      opts?.weightDecay ?? null,
    );
  }
  get lr(): number {
    return this.#inner.lr;
  }
  setLr(lr: number): void {
    this.#inner.setLr(lr);
  }
  get stateNumel(): number {
    return this.#inner.stateNumel;
  }
  stateDict(): OptimizerStateDict {
    return OptimizerStateDict._fromNative(this.#inner.stateDict());
  }
  loadStateDict(state: OptimizerStateDict): void {
    this.#inner.loadStateDict(state[OPT_STATE_HANDLE]);
  }
  step(params: readonly Tensor[], grads: readonly Tensor[]): Tensor[] {
    return this.#inner
      .step(params.map(unwrapNativeTensor), grads.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}

export class Muon {
  readonly #inner: NativeMuonHandle;
  constructor(opts?: {
    lr?: number;
    momentum?: number;
    nesterov?: boolean;
    nsSteps?: number;
    weightDecay?: number;
    eps?: number;
    matchRmsScale?: boolean;
  }) {
    this.#inner = new native.NativeMuon(
      opts?.lr ?? null,
      opts?.momentum ?? null,
      opts?.nesterov ?? null,
      opts?.nsSteps ?? null,
      opts?.weightDecay ?? null,
      opts?.eps ?? null,
      opts?.matchRmsScale ?? null,
    );
  }
  get stepCount(): bigint {
    return this.#inner.stepCount;
  }
  step(params: readonly Tensor[], grads: readonly Tensor[]): Tensor[] {
    return this.#inner
      .step(params.map(unwrapNativeTensor), grads.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}

export class Lbfgs {
  readonly #inner: NativeLbfgsHandle;
  constructor(opts?: {
    lr?: number;
    historySize?: number;
    maxLineSearch?: number;
    c1Armijo?: number;
    tolGrad?: number;
  }) {
    this.#inner = new native.NativeLbfgs(
      opts?.lr ?? null,
      opts?.historySize ?? null,
      opts?.maxLineSearch ?? null,
      opts?.c1Armijo ?? null,
      opts?.tolGrad ?? null,
    );
  }
  reset(): void {
    this.#inner.reset();
  }
  stepClosure(
    x: readonly number[],
    evalFn: (cur: number[]) => LbfgsEvalResult,
  ): LbfgsStepResult {
    return this.#inner.stepClosure([...x], evalFn);
  }
}

export function muonNewtonSchulz5(
  g: Float32Array | readonly number[],
  rows: number,
  cols: number,
  steps = 5,
  eps = 1e-7,
): Float32Array {
  return native.autogradMuonNewtonSchulz5(toF32(g), rows, cols, steps, eps);
}

export function clipGradNorm(
  grads: readonly Tensor[],
  maxNorm: number,
): { totalNorm: number; grads: Tensor[] } {
  const res = native.autogradClipGradNorm(grads.map(unwrapNativeTensor), maxNorm);
  return { totalNorm: res.totalNorm, grads: res.grads().map(wrapNativeTensor) };
}

export class GradScaler {
  readonly #inner: NativeGradScalerHandle;
  constructor(opts?: {
    initScale?: number;
    growthFactor?: number;
    backoffFactor?: number;
    growthInterval?: number;
  }) {
    this.#inner = new native.NativeGradScaler(
      opts?.initScale ?? null,
      opts?.growthFactor ?? null,
      opts?.backoffFactor ?? null,
      opts?.growthInterval ?? null,
    );
  }
  get scale(): number {
    return this.#inner.scale;
  }
  get skippedSteps(): number {
    return this.#inner.skippedSteps;
  }
  scaleGrads(grads: readonly Tensor[]): Tensor[] {
    return this.#inner.scaleGrads(grads.map(unwrapNativeTensor)).map(wrapNativeTensor);
  }
  stepAdamw(
    opt: AdamW,
    params: readonly Tensor[],
    grads: readonly Tensor[],
  ): { applied: boolean; params: Tensor[] } {
    const res = this.#inner.stepAdamw(
      opt[ADAMW_HANDLE],
      params.map(unwrapNativeTensor),
      grads.map(unwrapNativeTensor),
    );
    return { applied: res.applied, params: res.params().map(wrapNativeTensor) };
  }
}

export class GradAccumulator {
  readonly #inner: NativeGradAccumulatorHandle;
  constructor() {
    this.#inner = new native.NativeGradAccumulator();
  }
  get microSteps(): number {
    return this.#inner.microSteps;
  }
  addMicroGrads(grads: readonly Tensor[]): void {
    this.#inner.addMicroGrads(grads.map(unwrapNativeTensor));
  }
  finishMean(): Tensor[] {
    return this.#inner.finishMean().map(wrapNativeTensor);
  }
}

export function cosineWarmupLr(
  baseLr: number,
  minLr: number,
  warmupSteps: number,
  totalSteps: number,
  step: number,
): number {
  return native.autogradCosineWarmupLr(baseLr, minLr, warmupSteps, totalSteps, step);
}

export function stepLr(baseLr: number, stepSize: number, gamma: number, step: number): number {
  return native.autogradStepLr(baseLr, stepSize, gamma, step);
}

export function multiStepLr(
  baseLr: number,
  milestones: readonly number[],
  gamma: number,
  step: number,
): number {
  return native.autogradMultiStepLr(baseLr, [...milestones], gamma, step);
}

export function exponentialLr(baseLr: number, gamma: number, step: number): number {
  return native.autogradExponentialLr(baseLr, gamma, step);
}

export function linearLr(
  baseLr: number,
  startFactor: number,
  endFactor: number,
  totalIters: number,
  step: number,
): number {
  return native.autogradLinearLr(baseLr, startFactor, endFactor, totalIters, step);
}

export function polynomialLr(
  baseLr: number,
  endLr: number,
  totalIters: number,
  power: number,
  step: number,
): number {
  return native.autogradPolynomialLr(baseLr, endLr, totalIters, power, step);
}

export function oneCycleLr(
  maxLr: number,
  totalSteps: number,
  step: number,
  opts?: { pctStart?: number; divFactor?: number; finalDivFactor?: number },
): number {
  return native.autogradOneCycleLr(
    maxLr,
    totalSteps,
    opts?.pctStart ?? null,
    opts?.divFactor ?? null,
    opts?.finalDivFactor ?? null,
    step,
  );
}

export function cosineWarmRestartsLr(
  baseLr: number,
  t0: number,
  step: number,
  opts?: { tMult?: number; etaMin?: number },
): number {
  return native.autogradCosineWarmRestartsLr(
    baseLr,
    t0,
    opts?.tMult ?? null,
    opts?.etaMin ?? null,
    step,
  );
}

export class CosineWarmupScheduler {
  readonly #inner: NativeLrSchedulerHandle;
  constructor(baseLr: number, minLr: number, warmupSteps: number, totalSteps: number) {
    this.#inner = new native.NativeCosineWarmupScheduler(baseLr, minLr, warmupSteps, totalSteps);
  }
  lrAt(step: number): number {
    return this.#inner.lrAt(step);
  }
}

export class StepLr {
  readonly #inner: NativeLrSchedulerHandle;
  constructor(baseLr: number, stepSize: number, gamma: number) {
    this.#inner = new native.NativeStepLr(baseLr, stepSize, gamma);
  }
  lrAt(step: number): number {
    return this.#inner.lrAt(step);
  }
}

export class MultiStepLr {
  readonly #inner: NativeLrSchedulerHandle;
  constructor(baseLr: number, milestones: readonly number[], gamma: number) {
    this.#inner = new native.NativeMultiStepLr(baseLr, [...milestones], gamma);
  }
  lrAt(step: number): number {
    return this.#inner.lrAt(step);
  }
}

export class ExponentialLr {
  readonly #inner: NativeLrSchedulerHandle;
  constructor(baseLr: number, gamma: number) {
    this.#inner = new native.NativeExponentialLr(baseLr, gamma);
  }
  lrAt(step: number): number {
    return this.#inner.lrAt(step);
  }
}

export class LinearLr {
  readonly #inner: NativeLrSchedulerHandle;
  constructor(
    baseLr: number,
    opts?: { startFactor?: number; endFactor?: number; totalIters?: number },
  ) {
    this.#inner = new native.NativeLinearLr(
      baseLr,
      opts?.startFactor ?? null,
      opts?.endFactor ?? null,
      opts?.totalIters ?? null,
    );
  }
  lrAt(step: number): number {
    return this.#inner.lrAt(step);
  }
}

export class PolynomialLr {
  readonly #inner: NativeLrSchedulerHandle;
  constructor(
    baseLr: number,
    opts?: { endLr?: number; totalIters?: number; power?: number },
  ) {
    this.#inner = new native.NativePolynomialLr(
      baseLr,
      opts?.endLr ?? null,
      opts?.totalIters ?? null,
      opts?.power ?? null,
    );
  }
  lrAt(step: number): number {
    return this.#inner.lrAt(step);
  }
}

export class OneCycleLr {
  readonly #inner: NativeLrSchedulerHandle;
  constructor(
    maxLr: number,
    totalSteps: number,
    opts?: { pctStart?: number; divFactor?: number; finalDivFactor?: number },
  ) {
    this.#inner = new native.NativeOneCycleLr(
      maxLr,
      totalSteps,
      opts?.pctStart ?? null,
      opts?.divFactor ?? null,
      opts?.finalDivFactor ?? null,
    );
  }
  lrAt(step: number): number {
    return this.#inner.lrAt(step);
  }
}

export class CosineAnnealingWarmRestarts {
  readonly #inner: NativeLrSchedulerHandle;
  constructor(baseLr: number, t0: number, opts?: { tMult?: number; etaMin?: number }) {
    this.#inner = new native.NativeCosineAnnealingWarmRestarts(
      baseLr,
      t0,
      opts?.tMult ?? null,
      opts?.etaMin ?? null,
    );
  }
  lrAt(step: number): number {
    return this.#inner.lrAt(step);
  }
}

export class ReduceLrOnPlateau {
  readonly #inner: NativeReduceLrOnPlateauHandle;
  constructor(
    initialLr: number,
    opts?: { factor?: number; patience?: number; minLr?: number },
  ) {
    this.#inner = new native.NativeReduceLrOnPlateau(
      initialLr,
      opts?.factor ?? null,
      opts?.patience ?? null,
      opts?.minLr ?? null,
    );
  }
  get lr(): number {
    return this.#inner.lr;
  }
  stepMetric(metric: number): number {
    return this.#inner.stepMetric(metric);
  }
}

export {
  ExponentialLr as ExponentialLR,
  LinearLr as LinearLR,
  MultiStepLr as MultiStepLR,
  OneCycleLr as OneCycleLR,
  PolynomialLr as PolynomialLR,
  ReduceLrOnPlateau as ReduceLROnPlateau,
  StepLr as StepLR,
};

export class DualTensor {
  readonly [DUAL_HANDLE]: NativeDualTensorHandle;
  /** @internal */
  static _fromNative(handle: NativeDualTensorHandle): DualTensor {
    return new DualTensor(handle);
  }
  private constructor(handle: NativeDualTensorHandle) {
    this[DUAL_HANDLE] = handle;
  }
  static constant(primal: Tensor): DualTensor {
    return new DualTensor(native.NativeDualTensor.constant(unwrapNativeTensor(primal)));
  }
  static newDual(primal: Tensor, tangent: Tensor, level = 1): DualTensor {
    return new DualTensor(
      native.NativeDualTensor.newDual(
        unwrapNativeTensor(primal),
        unwrapNativeTensor(tangent),
        level,
      ),
    );
  }
  get nestingOrder(): number {
    return this[DUAL_HANDLE].nestingOrder;
  }
  primal(): Tensor {
    return wrapNativeTensor(this[DUAL_HANDLE].primal());
  }
  tangent(level = 1): Tensor | null {
    const h = this[DUAL_HANDLE].tangent(level);
    return h ? wrapNativeTensor(h) : null;
  }
  add(rhs: DualTensor): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].add(rhs[DUAL_HANDLE]));
  }
  sub(rhs: DualTensor): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].sub(rhs[DUAL_HANDLE]));
  }
  mul(rhs: DualTensor): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].mul(rhs[DUAL_HANDLE]));
  }
  div(rhs: DualTensor): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].div(rhs[DUAL_HANDLE]));
  }
  matmul(rhs: DualTensor): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].matmul(rhs[DUAL_HANDLE]));
  }
  scale(s: number): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].scale(s));
  }
  addScalar(c: number): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].addScalar(c));
  }
  recip(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].recip());
  }
  sin(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].sin());
  }
  cos(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].cos());
  }
  exp(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].exp());
  }
  log(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].log());
  }
  sqrt(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].sqrt());
  }
  tanh(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].tanh());
  }
  sigmoid(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].sigmoid());
  }
  silu(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].silu());
  }
  gelu(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].gelu());
  }
  relu(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].relu());
  }
  softmaxLast(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].softmaxLast());
  }
  sumAxis(dim: number, keepdim = false): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].sumAxis(dim, keepdim));
  }
  reshape(dims: readonly number[]): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].reshape([...dims]));
  }
  transpose(dim0: number, dim1: number): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].transpose(dim0, dim1));
  }
  powU32(exp: number): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].powU32(exp));
  }
  sumAll(): DualTensor {
    return new DualTensor(this[DUAL_HANDLE].sumAll());
  }
}

export class ForwardDualGuard {
  readonly #inner: NativeForwardDualGuardHandle;
  constructor() {
    this.#inner = new native.NativeForwardDualGuard();
  }
  static maxNestingDepth(): number {
    return native.NativeForwardDualGuard.maxNestingDepth();
  }
  static currentLevel(): number | null {
    return native.NativeForwardDualGuard.currentLevel();
  }
  static verifyNestedEnter(depth?: number): number {
    return native.NativeForwardDualGuard.verifyNestedEnter(depth ?? null);
  }
  get maxDepth(): number {
    return this.#inner.maxDepth;
  }
}

export function jvp(
  func: (d: DualTensor) => DualTensor,
  primal: Tensor,
  tangent: Tensor,
): { primal: Tensor; tangent: Tensor } {
  const res = native.autogradJvp(
    (d) => func(DualTensor._fromNative(d))[DUAL_HANDLE],
    unwrapNativeTensor(primal),
    unwrapNativeTensor(tangent),
  );
  return {
    primal: wrapNativeTensor(res.primal()),
    tangent: wrapNativeTensor(res.tangent()),
  };
}

export function kthDirectionalDerivative(
  func: (d: DualTensor) => DualTensor,
  primal: Tensor,
  direction: Tensor,
  order = 2,
): Tensor {
  return wrapNativeTensor(
    native.autogradKthDirectionalDerivative(
      (d) => func(DualTensor._fromNative(d))[DUAL_HANDLE],
      unwrapNativeTensor(primal),
      unwrapNativeTensor(direction),
      order,
    ),
  );
}

export function pinnPdeDerivatives(
  func: (d: DualTensor) => DualTensor,
  coords: Tensor,
  direction: Tensor,
): { u: Tensor; d1: Tensor; d2: Tensor } {
  const res = native.autogradPinnPdeDerivatives(
    (d) => func(DualTensor._fromNative(d))[DUAL_HANDLE],
    unwrapNativeTensor(coords),
    unwrapNativeTensor(direction),
  );
  return {
    u: wrapNativeTensor(res.u()),
    d1: wrapNativeTensor(res.d1()),
    d2: wrapNativeTensor(res.d2()),
  };
}

export function hvp(
  gradFn: (d: DualTensor) => DualTensor,
  point: Tensor,
  vector: Tensor,
): Tensor {
  return wrapNativeTensor(
    native.autogradHvp(
      (d) => gradFn(DualTensor._fromNative(d))[DUAL_HANDLE],
      unwrapNativeTensor(point),
      unwrapNativeTensor(vector),
    ),
  );
}

export function hvpQuadratic(hessianMatrix: Tensor, point: Tensor, vector: Tensor): Tensor {
  return wrapNativeTensor(
    native.autogradHvpQuadratic(
      unwrapNativeTensor(hessianMatrix),
      unwrapNativeTensor(point),
      unwrapNativeTensor(vector),
    ),
  );
}

export class ImplicitIftSolver {
  readonly #inner: NativeImplicitIftSolverHandle;
  constructor(opts?: { maxFwdIters?: number; fwdTol?: number }) {
    this.#inner = new native.NativeImplicitIftSolver(
      opts?.maxFwdIters ?? null,
      opts?.fwdTol ?? null,
    );
  }
  solveFixedPoint(
    z0: Tensor,
    gFn: (z: Tensor) => Tensor,
  ): { zStar: Tensor; iterations: number; residual: number } {
    const res = this.#inner.solveFixedPoint(unwrapNativeTensor(z0), (z) =>
      unwrapNativeTensor(gFn(wrapNativeTensor(z))),
    );
    return {
      zStar: wrapNativeTensor(res.zStar()),
      iterations: res.iterations,
      residual: res.residual,
    };
  }
  implicitVjpLinear(
    zStar: Tensor,
    dlDz: Tensor,
    jacobianZT: Tensor,
    jacobianThetaT: Tensor,
  ): { gradTheta: Tensor; gmresIters: number; residual: number } {
    const res = this.#inner.implicitVjpLinear(
      unwrapNativeTensor(zStar),
      unwrapNativeTensor(dlDz),
      unwrapNativeTensor(jacobianZT),
      unwrapNativeTensor(jacobianThetaT),
    );
    return {
      gradTheta: wrapNativeTensor(res.gradTheta()),
      gmresIters: res.gmresIters,
      residual: res.residual,
    };
  }
}

export class NeuralOdeAdjoint {
  readonly #inner: NativeNeuralOdeAdjointHandle;
  constructor(numSteps?: number) {
    this.#inner = new native.NativeNeuralOdeAdjoint(numSteps ?? null);
  }
  get numSteps(): number {
    return this.#inner.numSteps;
  }
  integrateRk4(
    z0: Tensor,
    t0: number,
    t1: number,
    fFn: (z: Tensor, t: number) => Tensor,
  ): Tensor {
    return wrapNativeTensor(
      this.#inner.integrateRk4(unwrapNativeTensor(z0), t0, t1, (z, t) =>
        unwrapNativeTensor(fFn(wrapNativeTensor(z), t)),
      ),
    );
  }
  backwardAdjoint(
    z1: Tensor,
    dlDz1: Tensor,
    thetaShape: readonly number[],
    t0: number,
    t1: number,
    fFn: (z: Tensor, t: number) => Tensor,
    vjpZFn: (z: Tensor, az: Tensor, t: number) => Tensor,
    vjpThetaFn: (z: Tensor, az: Tensor, t: number) => Tensor,
  ): { z0Reconstructed: Tensor; gradZ0: Tensor; gradTheta: Tensor } {
    const res = this.#inner.backwardAdjoint(
      unwrapNativeTensor(z1),
      unwrapNativeTensor(dlDz1),
      [...thetaShape],
      t0,
      t1,
      (z, t) => unwrapNativeTensor(fFn(wrapNativeTensor(z), t)),
      (z, az, t) => unwrapNativeTensor(vjpZFn(wrapNativeTensor(z), wrapNativeTensor(az), t)),
      (z, az, t) => unwrapNativeTensor(vjpThetaFn(wrapNativeTensor(z), wrapNativeTensor(az), t)),
    );
    return {
      z0Reconstructed: wrapNativeTensor(res.z0Reconstructed()),
      gradZ0: wrapNativeTensor(res.gradZ0()),
      gradTheta: wrapNativeTensor(res.gradTheta()),
    };
  }
}

export function autogradRuntimeCatalog(): AutogradRuntimeCatalog {
  return native.autogradRuntimeCatalog();
}

export function clipAndVerifyGrads(grads: readonly Tensor[], maxNorm: number): number {
  return native.autogradClipAndVerifyGrads(
    grads.map((g) => unwrapNativeTensor(g)),
    maxNorm,
  );
}
