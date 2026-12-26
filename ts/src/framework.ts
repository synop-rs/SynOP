import {
  native,
  type CheckpointMetricEntry,
  type CheckpointParamEntry,
  type CheckpointSnapshotObj,
  type ClipL2Result,
  type DepthDistillationStepResult,
  type MeanFlowStepResult,
  type NativeCallbackChainHandle,
  type NativeGradAccumControllerHandle,
  type NativeHistoryCallbackHandle,
  type NativeInMemoryCheckpointStoreHandle,
  type NativeTrainConfigHandle,
  type StepHistoryItem,
} from "./native.js";
import type {
  FrameworkRuntimeCatalogInfo,
  NativeStepSummaryHandle,
  NativeTrainRunSummaryHandle,
  StepSummaryInfo,
  TrainRunSummaryInfo,
} from "./native_wave_c.js";

export type DepthDistillationModeName = "ladder" | "top_teacher";

export type DepthDistillationDivergenceName =
  | "forward_kl"
  | "reverse_kl"
  | "jsd"
  | "generalized_jsd"
  | "skew_kl";

export interface DepthDistillationOptions {
  studentDepth?: number;
  teacherDepth?: number;
  maxLoops?: number;
  temperature?: number;
  mode?: DepthDistillationModeName;
  divergence?: DepthDistillationDivergenceName;
  jsdBeta?: number;
  skewAlpha?: number;
  klWeight?: number;
  ceWeight?: number;
  anchorKlWeight?: number;
  anchorLogits?: readonly number[] | null;
  targetToken?: number | null;
}

export interface MeanFlowOptions {
  adaptiveP?: number;
  adaptiveC?: number;
  jvpClipNorm?: number | null;
}

export interface ShortcutScfmOptions {
  sBase?: readonly number[] | null;
  vTrue?: readonly number[] | null;
  cumulativeTarget?: readonly number[] | null;
  scWeight?: number;
  fmWeight?: number;
  cumulativeWeight?: number;
}

export interface ShortcutScfmStepResult {
  t: number;
  stepSizeD: number;
  sTarget: number[];
  scLoss: number;
  fmLoss: number;
  cumulativeLoss: number;
  totalLoss: number;
  dS2d: number[];
  dSBase: number[] | null;
}

export type {
  CheckpointMetricEntry,
  CheckpointParamEntry,
  CheckpointSnapshotObj,
  ClipL2Result,
  DepthDistillationStepResult,
  FrameworkRuntimeCatalogInfo,
  MeanFlowStepResult,
  StepHistoryItem,
  StepSummaryInfo,
  TrainRunSummaryInfo,
};

const HIST_CB_HANDLE = Symbol("synop.framework.historyCb");

function toF32(v: Float32Array | readonly number[]): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

export class TrainConfig {
  readonly #inner: NativeTrainConfigHandle;
  constructor(opts?: {
    maxSteps?: number;
    gradAccumSteps?: number;
    learningRate?: number;
    maxGradNorm?: number | null;
    seed?: bigint | number;
    logEvery?: number;
    evalEvery?: number | null;
    checkpointEvery?: number | null;
    weightSyncEvery?: number | null;
  }) {
    this.#inner = new native.NativeTrainConfig(
      opts?.maxSteps ?? null,
      opts?.gradAccumSteps ?? null,
      opts?.learningRate ?? null,
      opts?.maxGradNorm ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
      opts?.logEvery ?? null,
      opts?.evalEvery ?? null,
      opts?.checkpointEvery ?? null,
      opts?.weightSyncEvery ?? null,
    );
  }
  get maxSteps(): number {
    return this.#inner.maxSteps;
  }
  get gradAccumSteps(): number {
    return this.#inner.gradAccumSteps;
  }
  get learningRate(): number {
    return this.#inner.learningRate;
  }
  get maxGradNorm(): number | null {
    return this.#inner.maxGradNorm;
  }
  get seed(): bigint {
    return this.#inner.seed;
  }
  get logEvery(): number {
    return this.#inner.logEvery;
  }
  get evalEvery(): number | null {
    return this.#inner.evalEvery;
  }
  get checkpointEvery(): number | null {
    return this.#inner.checkpointEvery;
  }
  get weightSyncEvery(): number | null {
    return this.#inner.weightSyncEvery;
  }
  validate(): void {
    this.#inner.validate();
  }
}

export class GradAccumController {
  readonly #inner: NativeGradAccumControllerHandle;
  constructor(accumSteps: number) {
    this.#inner = new native.NativeGradAccumController(accumSteps);
  }
  recordMicroStep(): boolean {
    return this.#inner.recordMicroStep();
  }
  get optimizerStep(): number {
    return this.#inner.optimizerStep;
  }
  get accumScale(): number {
    return this.#inner.accumScale;
  }
}

export function clipGradNormL2(
  grads: Float32Array | readonly number[],
  maxNorm: number,
): ClipL2Result {
  return native.frameworkClipGradNormL2(toF32(grads), maxNorm);
}

export class InMemoryCheckpointStore {
  readonly #inner: NativeInMemoryCheckpointStoreHandle;
  constructor() {
    this.#inner = new native.NativeInMemoryCheckpointStore();
  }
  save(
    tag: string,
    step: number,
    weightGeneration: bigint | number,
    params: Record<string, Float32Array | readonly number[]>,
    metrics?: Record<string, number>,
  ): string {
    const pEntries = Object.entries(params);
    const mEntries = metrics ? Object.entries(metrics) : [];
    return this.#inner.save(
      tag,
      step,
      BigInt(weightGeneration),
      pEntries.map(([k]) => k),
      pEntries.map(([, v]) => toF32(v)),
      mEntries.length > 0 ? mEntries.map(([k]) => k) : null,
      mEntries.length > 0 ? mEntries.map(([, v]) => v) : null,
    );
  }
  load(tag: string): CheckpointSnapshotObj {
    return this.#inner.load(tag);
  }
  listTags(): string[] {
    return this.#inner.listTags();
  }
}

export class HistoryCallback {
  readonly [HIST_CB_HANDLE]: NativeHistoryCallbackHandle;
  constructor() {
    this[HIST_CB_HANDLE] = new native.NativeHistoryCallback();
  }
  recordStep(step: number, loss: number, metrics?: Record<string, number>): void {
    const mEntries = metrics ? Object.entries(metrics) : [];
    this[HIST_CB_HANDLE].recordStep(
      step,
      loss,
      mEntries.length > 0 ? mEntries.map(([k]) => k) : null,
      mEntries.length > 0 ? mEntries.map(([, v]) => v) : null,
    );
  }
  stepHistory(): StepHistoryItem[] {
    return this[HIST_CB_HANDLE].stepHistory();
  }
}

export class CallbackChain {
  readonly #inner: NativeCallbackChainHandle;
  constructor() {
    this.#inner = new native.NativeCallbackChain();
  }
  pushHistory(hist: HistoryCallback): void {
    this.#inner.pushHistory(hist[HIST_CB_HANDLE]);
  }
  get isEmpty(): boolean {
    return this.#inner.isEmpty;
  }
  emitStepEnd(
    step: number,
    loss: number,
    metrics?: Record<string, number>,
  ): "continue" | "stop" {
    const mEntries = metrics ? Object.entries(metrics) : [];
    return this.#inner.emitStepEnd(
      step,
      loss,
      mEntries.length > 0 ? mEntries.map(([k]) => k) : null,
      mEntries.length > 0 ? mEntries.map(([, v]) => v) : null,
    ) === "stop"
      ? "stop"
      : "continue";
  }
}

export class StepSummary {
  readonly #inner: NativeStepSummaryHandle;
  constructor(
    step: number,
    loss: number,
    opts?: {
      gradNorm?: number;
      weightGeneration?: bigint | number;
      metrics?: Record<string, number>;
    },
  ) {
    const mEntries = opts?.metrics ? Object.entries(opts.metrics) : [];
    this.#inner = new native.NativeStepSummary(
      step,
      loss,
      opts?.gradNorm ?? null,
      opts?.weightGeneration === undefined ? null : BigInt(opts.weightGeneration),
      mEntries.length > 0 ? mEntries.map(([k]) => k) : null,
      mEntries.length > 0 ? mEntries.map(([, v]) => v) : null,
    );
  }
  get step(): number {
    return this.#inner.step;
  }
  get loss(): number {
    return this.#inner.loss;
  }
  get gradNorm(): number {
    return this.#inner.gradNorm;
  }
  get weightGeneration(): bigint {
    return this.#inner.weightGeneration;
  }
  get metrics(): CheckpointMetricEntry[] {
    return this.#inner.metrics;
  }
  toInfo(): StepSummaryInfo {
    return this.#inner.toInfo();
  }
}

export class TrainRunSummary {
  readonly #inner: NativeTrainRunSummaryHandle;
  constructor(
    totalSteps: number,
    stoppedEarly: boolean,
    finalLoss: number,
    opts?: {
      finalWeightGeneration?: bigint | number;
      metrics?: Record<string, number>;
    },
  ) {
    const mEntries = opts?.metrics ? Object.entries(opts.metrics) : [];
    this.#inner = new native.NativeTrainRunSummary(
      totalSteps,
      stoppedEarly,
      finalLoss,
      opts?.finalWeightGeneration === undefined ? null : BigInt(opts.finalWeightGeneration),
      mEntries.length > 0 ? mEntries.map(([k]) => k) : null,
      mEntries.length > 0 ? mEntries.map(([, v]) => v) : null,
    );
  }
  get totalSteps(): number {
    return this.#inner.totalSteps;
  }
  get stoppedEarly(): boolean {
    return this.#inner.stoppedEarly;
  }
  get finalLoss(): number {
    return this.#inner.finalLoss;
  }
  get finalWeightGeneration(): bigint {
    return this.#inner.finalWeightGeneration;
  }
  get lastMetrics(): CheckpointMetricEntry[] {
    return this.#inner.lastMetrics;
  }
  toInfo(): TrainRunSummaryInfo {
    return this.#inner.toInfo();
  }
}

export function frameworkRuntimeCatalog(): FrameworkRuntimeCatalogInfo {
  return native.frameworkRuntimeCatalog();
}

// ============================================================================
// Model-Agnostic Elastic Depth Distillation
// ============================================================================

export function depthLadderSchedule(
  maxLoops: number,
  mode: DepthDistillationModeName = "ladder",
): Array<[number, number]> {
  const raw = native.frameworkDepthLadderSchedule(maxLoops, mode);
  return raw.map((pair) => [pair[0]!, pair[1]!]);
}

export function depthDistillationStep(
  studentLogits: readonly number[],
  teacherLogits: readonly number[],
  opts?: DepthDistillationOptions,
): DepthDistillationStepResult {
  return native.frameworkDepthDistillationStep(
    [...studentLogits],
    [...teacherLogits],
    opts?.studentDepth ?? null,
    opts?.teacherDepth ?? null,
    opts?.maxLoops ?? null,
    opts?.temperature ?? null,
    opts?.mode ?? null,
    opts?.divergence ?? null,
    opts?.jsdBeta ?? null,
    opts?.skewAlpha ?? null,
    opts?.klWeight ?? null,
    opts?.ceWeight ?? null,
    opts?.anchorKlWeight ?? null,
    opts?.anchorLogits ? [...opts.anchorLogits] : null,
    opts?.targetToken ?? null,
  );
}

// ============================================================================
// MeanFlow & Shortcut/SCFM Diffusion/Flow Velocity Distillation
// ============================================================================

export function meanFlowStep(
  uPred: readonly number[],
  vT: readonly number[],
  jvpDuDt: readonly number[],
  r: number,
  t: number,
  opts?: MeanFlowOptions,
): MeanFlowStepResult {
  return native.frameworkMeanFlowStep(
    [...uPred],
    [...vT],
    [...jvpDuDt],
    r,
    t,
    opts?.adaptiveP ?? null,
    opts?.adaptiveC ?? null,
    opts?.jvpClipNorm ?? null,
  );
}

export function shortcutScfmStep(
  s2d: readonly number[],
  s1: readonly number[],
  s2: readonly number[],
  t: number,
  stepSizeD: number,
  opts?: ShortcutScfmOptions,
): ShortcutScfmStepResult {
  const res = native.frameworkShortcutScfmStep(
    [...s2d],
    [...s1],
    [...s2],
    t,
    stepSizeD,
    opts?.sBase ? [...opts.sBase] : null,
    opts?.vTrue ? [...opts.vTrue] : null,
    opts?.cumulativeTarget ? [...opts.cumulativeTarget] : null,
    opts?.scWeight ?? null,
    opts?.fmWeight ?? null,
    opts?.cumulativeWeight ?? null,
  );
  return {
    ...res,
    dSBase: res.dSBase ?? null,
  };
}
