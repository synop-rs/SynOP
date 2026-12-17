import { native, type AlignmentSpanInput } from "./native.js";
import type {
  AudioLmPreferencePairObj,
  AudioLmRolloutObj,
  AudioLmSampleViewObj,
  ControlUpdateBatchObj,
  DenoisingPreferencePairObj,
  DenoisingSampleViewObj,
  DenoisingTrajectoryObj,
  DmdBatchItemObj,
  DqnUpdateBatchObj,
  DreamerAcUpdateBatchObj,
  DreamerWorldUpdateBatchObj,
  GanCriticUpdateBatchObj,
  GeneratorStepBatchObj,
  NativeAudioLmDpoTrainerHandle,
  NativeAudioLmGrpoTrainerHandle,
  NativeAudioLmOpdTrainerHandle,
  NativeDiffusionDpoTrainerHandle,
  NativeDmdTrainerHandle,
  NativeDpoTrainerHandle,
  NativeDqnTrainerHandle,
  NativeDreamerTrainerHandle,
  NativeEnvPpoTrainerHandle,
  NativeFlowGrpoTrainerHandle,
  NativeGrpoTrainerHandle,
  NativeOpdTrainerHandle,
  NativePpoTrainerHandle,
  NativeReflTrainerHandle,
  NativeRewardTrainerHandle,
  NativeSacTrainerHandle,
  NativeScmTrainerHandle,
  NativeSelfForcingVideoTrainerHandle,
  NativeSftTrainerHandle,
  NativeVideoGrpoTrainerHandle,
  RlStepSummaryObj,
  RolloutPromptObj,
  SacCriticUpdateBatchObj,
  ScmBatchItemObj,
  ScoreCriticUpdateBatchObj,
  SelfForcingVideoItemObj,
  SftSampleObj,
  TokenKtoSampleObj,
  TokenPreferencePairObj,
  TokenRolloutObj,
  TokenSampleViewObj,
  VideoSampleViewObj,
  VideoTrajectoryObj,
  WorldImaginationRolloutObj,
  WorldModelUpdateStatsObj,
} from "./native_rl_trainers.js";

export type {
  AudioLmSampleViewObj as AudioLmSampleView,
  ControlUpdateBatchObj as ControlUpdateBatch,
  DenoisingSampleViewObj as DenoisingSampleView,
  DqnUpdateBatchObj as DqnUpdateBatch,
  DreamerAcUpdateBatchObj as DreamerAcUpdateBatch,
  DreamerWorldUpdateBatchObj as DreamerWorldUpdateBatch,
  GanCriticUpdateBatchObj as GanCriticUpdateBatch,
  GeneratorStepBatchObj as GeneratorStepBatch,
  RlStepSummaryObj as RlStepSummary,
  SacCriticUpdateBatchObj as SacCriticUpdateBatch,
  ScoreCriticUpdateBatchObj as ScoreCriticUpdateBatch,
  TokenSampleViewObj as TokenSampleView,
  VideoSampleViewObj as VideoSampleView,
  WorldModelUpdateStatsObj as WorldModelUpdateStats,
};

type F32Input = Float32Array | readonly number[];

function toF32(v: F32Input): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

export type KlKind = "k1" | "k2" | "k3";
export type GrpoAdvantageKind = "standard" | "dr_grpo" | "rloo";
export type DpoLossKind = "sigmoid" | "ipo" | "cdpo" | "simpo";
export type DpoAlgorithm = "dpo" | "sigmoid" | "ipo" | "cdpo" | "simpo" | "orpo" | "kto";
export type OpdDivergenceKind = "reverse_kl" | "forward_kl" | "jsd" | "skew_kl";
export type AudioLmOpdMode = "speech_to_speech" | "text_to_audio";

export type ApplyStepReturn =
  | number
  | {
      gradNorm: number;
      weightGeneration?: bigint | number;
    };

export interface RolloutPromptInput {
  promptId: bigint | number;
  tokenIds?: readonly number[];
  conditioning?: F32Input;
  text?: string | null;
  groundTruth?: string | null;
}

export interface TokenRolloutInput {
  promptIds: readonly number[];
  responseIds: readonly number[];
  oldLogProbs: F32Input;
  refLogProbs?: F32Input | null;
  values?: F32Input | null;
  finishReason?: string | null;
}

export interface TokenPreferencePairInput {
  promptId: bigint | number;
  chosen: TokenRolloutInput;
  rejected: TokenRolloutInput;
}

export interface TokenKtoSampleInput {
  promptId: bigint | number;
  sample: TokenRolloutInput;
  desirable: boolean;
}

export interface SftSampleInput {
  inputIds: readonly number[];
  targetIds: readonly number[];
  lossMask: readonly boolean[];
}

export interface DenoisingTrajectoryInput {
  latentShape?: readonly number[];
  timesteps: F32Input;
  stepLogProbs: F32Input;
  stepRefLogProbs?: F32Input | null;
  stepWeights?: F32Input | null;
  predVelocityOrEps?: F32Input | null;
  refVelocityOrEps?: F32Input | null;
  targetVelocityOrEps?: F32Input | null;
  finalSample: F32Input;
  promptEmbedding?: F32Input | null;
}

export interface DenoisingPreferencePairInput {
  promptId: bigint | number;
  chosen: DenoisingTrajectoryInput;
  rejected: DenoisingTrajectoryInput;
}

export interface VideoTrajectoryInput {
  latentShape?: readonly number[];
  perFrameTimesteps?: F32Input | null;
  chunkBoundaries?: readonly number[] | null;
  chunkLogProbs: F32Input;
  chunkRefLogProbs?: F32Input | null;
  frameLatents: readonly F32Input[];
  motionMagnitudes?: F32Input | null;
  conditioning?: F32Input | null;
  fps?: number;
}

export interface AudioLmRolloutInput {
  textIds: readonly number[];
  textOldLogProbs: F32Input;
  textRefLogProbs?: F32Input | null;
  codebookTokens: readonly (readonly number[])[];
  codebookOldLogProbs: readonly F32Input[];
  codebookRefLogProbs?: readonly F32Input[] | null;
  alignmentSpans?: readonly AlignmentSpanInput[] | null;
  sampleRateHz?: number;
  frameRateHz?: number;
  transcript?: string | null;
  speakerEmbedding?: F32Input | null;
}

export interface AudioLmPreferencePairInput {
  promptId: bigint | number;
  chosen: AudioLmRolloutInput;
  rejected: AudioLmRolloutInput;
}

export interface SelfForcingVideoItemInput {
  chunkNoises: readonly F32Input[];
  chunkDiffNoises: readonly F32Input[];
  chunkTimesteps: F32Input;
  promptConditioning: F32Input;
}

export interface DmdBatchItemInput {
  noise: F32Input;
  conditioning: F32Input;
  diffusionNoise: F32Input;
  timestep: number;
  realSample?: F32Input | null;
  odeAnchor?: F32Input | null;
}

export interface ScmBatchItemInput {
  cleanSample: F32Input;
  noise: F32Input;
  conditioning: F32Input;
  tHigh: number;
  tLow: number;
}

export interface EnvStepResult {
  obs: F32Input;
  reward: number;
  terminated: boolean;
  truncated?: boolean;
}

export interface WorldImaginationRolloutInput {
  latentStates: readonly F32Input[];
  actions: readonly F32Input[];
  predictedRewards: F32Input;
  predictedContinues: F32Input;
  values: F32Input;
  logProbs: F32Input;
}

// --- Normalization Helpers ---

function normPrompt(p: RolloutPromptInput): RolloutPromptObj {
  const out: RolloutPromptObj = { promptId: BigInt(p.promptId) };
  if (p.tokenIds !== undefined) out.tokenIds = [...p.tokenIds];
  if (p.conditioning !== undefined) out.conditioning = toF32(p.conditioning);
  if (p.text !== undefined && p.text !== null) out.text = p.text;
  if (p.groundTruth !== undefined && p.groundTruth !== null) out.groundTruth = p.groundTruth;
  return out;
}

function normTokenRollout(r: TokenRolloutInput): TokenRolloutObj {
  const out: TokenRolloutObj = {
    promptIds: [...r.promptIds],
    responseIds: [...r.responseIds],
    oldLogProbs: toF32(r.oldLogProbs),
  };
  if (r.refLogProbs !== undefined && r.refLogProbs !== null) {
    out.refLogProbs = toF32(r.refLogProbs);
  }
  if (r.values !== undefined && r.values !== null) {
    out.values = toF32(r.values);
  }
  if (r.finishReason !== undefined && r.finishReason !== null) {
    out.finishReason = r.finishReason;
  }
  return out;
}

function normDenoising(t: DenoisingTrajectoryInput): DenoisingTrajectoryObj {
  const out: DenoisingTrajectoryObj = {
    timesteps: toF32(t.timesteps),
    stepLogProbs: toF32(t.stepLogProbs),
    finalSample: toF32(t.finalSample),
  };
  if (t.latentShape !== undefined) out.latentShape = [...t.latentShape];
  if (t.stepRefLogProbs !== undefined && t.stepRefLogProbs !== null) {
    out.stepRefLogProbs = toF32(t.stepRefLogProbs);
  }
  if (t.stepWeights !== undefined && t.stepWeights !== null) {
    out.stepWeights = toF32(t.stepWeights);
  }
  if (t.predVelocityOrEps !== undefined && t.predVelocityOrEps !== null) {
    out.predVelocityOrEps = toF32(t.predVelocityOrEps);
  }
  if (t.refVelocityOrEps !== undefined && t.refVelocityOrEps !== null) {
    out.refVelocityOrEps = toF32(t.refVelocityOrEps);
  }
  if (t.targetVelocityOrEps !== undefined && t.targetVelocityOrEps !== null) {
    out.targetVelocityOrEps = toF32(t.targetVelocityOrEps);
  }
  if (t.promptEmbedding !== undefined && t.promptEmbedding !== null) {
    out.promptEmbedding = toF32(t.promptEmbedding);
  }
  return out;
}

function normVideo(v: VideoTrajectoryInput): VideoTrajectoryObj {
  const out: VideoTrajectoryObj = {
    chunkLogProbs: toF32(v.chunkLogProbs),
    frameLatents: v.frameLatents.map(toF32),
  };
  if (v.latentShape !== undefined) out.latentShape = [...v.latentShape];
  if (v.perFrameTimesteps !== undefined && v.perFrameTimesteps !== null) {
    out.perFrameTimesteps = toF32(v.perFrameTimesteps);
  }
  if (v.chunkBoundaries !== undefined && v.chunkBoundaries !== null) {
    out.chunkBoundaries = [...v.chunkBoundaries];
  }
  if (v.chunkRefLogProbs !== undefined && v.chunkRefLogProbs !== null) {
    out.chunkRefLogProbs = toF32(v.chunkRefLogProbs);
  }
  if (v.motionMagnitudes !== undefined && v.motionMagnitudes !== null) {
    out.motionMagnitudes = toF32(v.motionMagnitudes);
  }
  if (v.conditioning !== undefined && v.conditioning !== null) {
    out.conditioning = toF32(v.conditioning);
  }
  if (v.fps !== undefined) out.fps = v.fps;
  return out;
}

function normAudio(a: AudioLmRolloutInput): AudioLmRolloutObj {
  const out: AudioLmRolloutObj = {
    textIds: [...a.textIds],
    textOldLogProbs: toF32(a.textOldLogProbs),
    codebookTokens: a.codebookTokens.map((c) => [...c]),
    codebookOldLogProbs: a.codebookOldLogProbs.map(toF32),
  };
  if (a.textRefLogProbs !== undefined && a.textRefLogProbs !== null) {
    out.textRefLogProbs = toF32(a.textRefLogProbs);
  }
  if (a.codebookRefLogProbs !== undefined && a.codebookRefLogProbs !== null) {
    out.codebookRefLogProbs = a.codebookRefLogProbs.map(toF32);
  }
  if (a.alignmentSpans !== undefined && a.alignmentSpans !== null) {
    out.alignmentSpans = [...a.alignmentSpans];
  }
  if (a.sampleRateHz !== undefined) out.sampleRateHz = a.sampleRateHz;
  if (a.frameRateHz !== undefined) out.frameRateHz = a.frameRateHz;
  if (a.transcript !== undefined && a.transcript !== null) out.transcript = a.transcript;
  if (a.speakerEmbedding !== undefined && a.speakerEmbedding !== null) {
    out.speakerEmbedding = toF32(a.speakerEmbedding);
  }
  return out;
}

function normWorldImagination(r: WorldImaginationRolloutInput): WorldImaginationRolloutObj {
  return {
    latentStates: r.latentStates.map(toF32),
    actions: r.actions.map(toF32),
    predictedRewards: toF32(r.predictedRewards),
    predictedContinues: toF32(r.predictedContinues),
    values: toF32(r.values),
    logProbs: toF32(r.logProbs),
  };
}

function normalizeConfig(config?: Record<string, unknown>): object | null {
  if (!config) return null;
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(config)) {
    if (v === undefined || v === null) continue;
    if (k === "seed") {
      out[k] = BigInt(v as bigint | number);
    } else {
      out[k] = v;
    }
  }
  return out;
}

// ============================================================================
// Callback & Config Interfaces for All 20 RL Trainers
// ============================================================================

export interface BaseTrainConfig {
  learningRate?: number;
  maxGradNorm?: number | null;
  seed?: bigint | number;
  weightSyncEvery?: number | null;
}

// 1. GrpoTrainer
export interface GrpoCallbacks {
  generate(prompt: RolloutPromptObj, groupMemberIdx: number): TokenRolloutInput;
  score(sample: TokenSampleViewObj): number;
  computeLogProbs(sample: TokenSampleViewObj): F32Input;
  applyStep(
    samples: TokenSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
  refLogProbs?: (sample: TokenSampleViewObj) => F32Input;
}

export interface GrpoTrainerConfig extends BaseTrainConfig {
  groupSize?: number;
  ppoEpochs?: number;
  clipLow?: number;
  clipHigh?: number;
  klBeta?: number;
  klKind?: KlKind;
  advantageKind?: GrpoAdvantageKind;
  useCachedRef?: boolean;
}

export class GrpoTrainer implements Disposable {
  readonly #inner: NativeGrpoTrainerHandle;

  constructor(callbacks: GrpoCallbacks, config?: GrpoTrainerConfig) {
    const wrapped = {
      ...callbacks,
      generate: (prompt: RolloutPromptObj, idx: number) =>
        normTokenRollout(callbacks.generate(prompt, idx)),
    };
    this.#inner = new native.NativeGrpoTrainer(
      wrapped,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(prompts: readonly RolloutPromptInput[]): RlStepSummaryObj {
    return this.#inner.step(prompts.map(normPrompt));
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 2. PpoTrainer
export interface PpoCallbacks {
  generate(prompt: RolloutPromptObj, groupMemberIdx: number): TokenRolloutInput;
  score(sample: TokenSampleViewObj): number;
  computeLogProbs(sample: TokenSampleViewObj): F32Input;
  computeValues?: (sample: TokenSampleViewObj) => F32Input;
  applyStep(
    samples: TokenSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
  refLogProbs?: (sample: TokenSampleViewObj) => F32Input;
}

export interface PpoTrainerConfig extends BaseTrainConfig {
  ppoEpochs?: number;
  gamma?: number;
  gaeLambda?: number;
  clipRange?: number;
  vfCoef?: number;
  entropyCoef?: number;
  klCoef?: number;
  klKind?: KlKind;
  useCachedRef?: boolean;
}

export class PpoTrainer implements Disposable {
  readonly #inner: NativePpoTrainerHandle;

  constructor(callbacks: PpoCallbacks, config?: PpoTrainerConfig) {
    const wrapped = {
      ...callbacks,
      generate: (prompt: RolloutPromptObj, idx: number) =>
        normTokenRollout(callbacks.generate(prompt, idx)),
    };
    this.#inner = new native.NativePpoTrainer(
      wrapped,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(prompts: readonly RolloutPromptInput[]): RlStepSummaryObj {
    return this.#inner.step(prompts.map(normPrompt));
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 3. DpoTrainer
export interface DpoCallbacks {
  computeLogProbs(sample: TokenSampleViewObj): F32Input;
  applyStep(
    samples: TokenSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
  refLogProbs?: (sample: TokenSampleViewObj) => F32Input;
}

export interface DpoTrainerConfig extends Omit<BaseTrainConfig, "weightSyncEvery"> {
  beta?: number;
  algorithm?: DpoAlgorithm;
  labelSmoothing?: number;
  simpoGamma?: number;
  orpoLambda?: number;
  ktoDesirableWeight?: number;
  ktoUndesirableWeight?: number;
  lengthNormalize?: boolean;
  useCachedRef?: boolean;
}

export class DpoTrainer implements Disposable {
  readonly #inner: NativeDpoTrainerHandle;

  constructor(callbacks: DpoCallbacks, config?: DpoTrainerConfig) {
    this.#inner = new native.NativeDpoTrainer(
      callbacks,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(pairs: readonly TokenPreferencePairInput[]): RlStepSummaryObj {
    const nativePairs: TokenPreferencePairObj[] = pairs.map((p) => ({
      promptId: BigInt(p.promptId),
      chosen: normTokenRollout(p.chosen),
      rejected: normTokenRollout(p.rejected),
    }));
    return this.#inner.step(nativePairs);
  }

  stepKto(batch: readonly TokenKtoSampleInput[]): RlStepSummaryObj {
    const nativeBatch: TokenKtoSampleObj[] = batch.map((s) => ({
      promptId: BigInt(s.promptId),
      sample: normTokenRollout(s.sample),
      desirable: s.desirable,
    }));
    return this.#inner.stepKto(nativeBatch);
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 4. SftTrainer
export interface SftCallbacks {
  computeLogProbs(sample: TokenSampleViewObj): F32Input;
  applyStep(
    samples: TokenSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
}

export interface SftTrainerConfig extends Omit<BaseTrainConfig, "weightSyncEvery"> {
  completionOnly?: boolean;
}

export class SftTrainer implements Disposable {
  readonly #inner: NativeSftTrainerHandle;

  constructor(callbacks: SftCallbacks, config?: SftTrainerConfig) {
    this.#inner = new native.NativeSftTrainer(
      callbacks,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(batch: readonly SftSampleInput[]): RlStepSummaryObj {
    const nativeBatch: SftSampleObj[] = batch.map((s) => ({
      inputIds: [...s.inputIds],
      targetIds: [...s.targetIds],
      lossMask: [...s.lossMask],
    }));
    return this.#inner.step(nativeBatch);
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 5. OpdTrainer
export interface OpdCallbacks {
  generate(prompt: RolloutPromptObj, groupMemberIdx: number): TokenRolloutInput;
  computeLogProbs(sample: TokenSampleViewObj): F32Input;
  teacherLogProbs(sample: TokenSampleViewObj): F32Input;
  applyStep(
    samples: TokenSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
  score?: (sample: TokenSampleViewObj) => number;
}

export interface OpdTrainerConfig extends BaseTrainConfig {
  groupSize?: number;
  divergence?: OpdDivergenceKind;
  jsdBeta?: number;
  skewAlpha?: number;
  distillWeight?: number;
  rlWeight?: number;
  clipRange?: number;
}

export class OpdTrainer implements Disposable {
  readonly #inner: NativeOpdTrainerHandle;

  constructor(callbacks: OpdCallbacks, config?: OpdTrainerConfig) {
    const wrapped = {
      ...callbacks,
      generate: (prompt: RolloutPromptObj, idx: number) =>
        normTokenRollout(callbacks.generate(prompt, idx)),
    };
    this.#inner = new native.NativeOpdTrainer(
      wrapped,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(prompts: readonly RolloutPromptInput[]): RlStepSummaryObj {
    return this.#inner.step(prompts.map(normPrompt));
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 6. RewardTrainer
export interface RewardCallbacks {
  computeLogProbs?: (sample: TokenSampleViewObj) => F32Input;
  computeValues?: (sample: TokenSampleViewObj) => F32Input;
  applyStep(
    samples: TokenSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
}

export interface RewardTrainerConfig extends Omit<BaseTrainConfig, "weightSyncEvery"> {
  margin?: number;
}

export class RewardTrainer implements Disposable {
  readonly #inner: NativeRewardTrainerHandle;

  constructor(callbacks: RewardCallbacks, config?: RewardTrainerConfig) {
    this.#inner = new native.NativeRewardTrainer(
      callbacks,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(pairs: readonly TokenPreferencePairInput[]): RlStepSummaryObj {
    const nativePairs: TokenPreferencePairObj[] = pairs.map((p) => ({
      promptId: BigInt(p.promptId),
      chosen: normTokenRollout(p.chosen),
      rejected: normTokenRollout(p.rejected),
    }));
    return this.#inner.step(nativePairs);
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 7. EnvPpoTrainer
export interface EnvPpoCallbacks {
  envReset(envIdx: number, seed: bigint | null): F32Input;
  envStep(envIdx: number, action: Float32Array): EnvStepResult;
  act(obs: Float32Array): { action: F32Input | number; logProb: number; value: number };
  value(obs: Float32Array): number;
  evaluate(
    obs: Float32Array,
    action: Float32Array,
  ): { logProb: number; value: number; entropy: number };
  update(batch: ControlUpdateBatchObj): ApplyStepReturn;
}

export interface EnvPpoTrainerConfig extends Omit<BaseTrainConfig, "weightSyncEvery"> {
  obsDim?: number;
  actionDim?: number;
  isDiscrete?: boolean;
  numEnvs?: number;
  rolloutSteps?: number;
  ppoEpochs?: number;
  gamma?: number;
  gaeLambda?: number;
  clipRange?: number;
  vfCoef?: number;
  entropyCoef?: number;
}

export class EnvPpoTrainer implements Disposable {
  readonly #inner: NativeEnvPpoTrainerHandle;

  constructor(callbacks: EnvPpoCallbacks, config?: EnvPpoTrainerConfig) {
    this.#inner = new native.NativeEnvPpoTrainer(
      callbacks,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(): RlStepSummaryObj {
    return this.#inner.step();
  }

  get envStepsTotal(): number {
    return this.#inner.envStepsTotal;
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 8. SacTrainer
export interface SacCallbacks {
  envReset(seed: bigint | null): F32Input;
  envStep(action: Float32Array): EnvStepResult;
  sampleAction(obs: Float32Array, deterministic: boolean): { action: F32Input; logProb: number };
  evalQPair(obs: Float32Array, action: Float32Array): [number, number] | { q1: number; q2: number };
  evalTargetQPair(
    obs: Float32Array,
    action: Float32Array,
  ): [number, number] | { q1: number; q2: number };
  updateCritics(batch: SacCriticUpdateBatchObj): ApplyStepReturn;
  updateActor(obsBatch: Float32Array[], alpha: number, learningRate: number): ApplyStepReturn;
  softUpdateTargets(tau: number): void;
}

export interface SacTrainerConfig extends Omit<BaseTrainConfig, "weightSyncEvery"> {
  obsDim?: number;
  actionDim?: number;
  gamma?: number;
  tau?: number;
  batchSize?: number;
  learningStarts?: number;
  initialAlpha?: number;
  autoAlpha?: boolean;
  targetEntropy?: number;
  alphaLr?: number;
  replayCapacity?: number;
  usePrioritizedReplay?: boolean;
  perAlpha?: number;
  perBeta?: number;
}

export class SacTrainer implements Disposable {
  readonly #inner: NativeSacTrainerHandle;

  constructor(callbacks: SacCallbacks, config?: SacTrainerConfig) {
    this.#inner = new native.NativeSacTrainer(
      callbacks,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(collectSteps = 1): RlStepSummaryObj {
    return this.#inner.step(collectSteps);
  }

  get alpha(): number {
    return this.#inner.alpha;
  }

  get replayLen(): number {
    return this.#inner.replayLen;
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 9. DqnTrainer
export interface DqnCallbacks {
  envReset(seed: bigint | null): F32Input;
  envStep(action: number): EnvStepResult;
  qValues(obs: Float32Array): F32Input;
  targetQValues(obs: Float32Array): F32Input;
  updateQNetwork(batch: DqnUpdateBatchObj): ApplyStepReturn;
  syncTargetNetwork(tau: number): void;
}

export interface DqnTrainerConfig extends Omit<BaseTrainConfig, "weightSyncEvery"> {
  obsDim?: number;
  numActions?: number;
  gamma?: number;
  batchSize?: number;
  learningStarts?: number;
  targetUpdateEvery?: number;
  targetTau?: number;
  huberDelta?: number;
  epsStart?: number;
  epsEnd?: number;
  epsDecaySteps?: number;
  replayCapacity?: number;
  usePrioritizedReplay?: boolean;
  perAlpha?: number;
  perBeta?: number;
}

export class DqnTrainer implements Disposable {
  readonly #inner: NativeDqnTrainerHandle;

  constructor(callbacks: DqnCallbacks, config?: DqnTrainerConfig) {
    this.#inner = new native.NativeDqnTrainer(
      callbacks,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(collectSteps = 1): RlStepSummaryObj {
    return this.#inner.step(collectSteps);
  }

  get epsilon(): number {
    return this.#inner.epsilon;
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 10. DreamerTrainer
export interface DreamerCallbacks {
  envReset(seed: bigint | null): F32Input;
  envStep(action: Float32Array): EnvStepResult;
  actReal(obs: Float32Array): { action: F32Input; logProb: number; value: number };
  updateWorldModel(batch: DreamerWorldUpdateBatchObj): WorldModelUpdateStatsObj;
  imagineRollouts(startObs: Float32Array[], horizon: number): WorldImaginationRolloutInput[];
  updateActorCriticImagined(batch: DreamerAcUpdateBatchObj): {
    actorLoss: number;
    criticLoss: number;
    gradNorm: number;
    weightGeneration?: bigint | number;
  };
}

export interface DreamerTrainerConfig extends Omit<BaseTrainConfig, "weightSyncEvery"> {
  obsDim?: number;
  actionDim?: number;
  worldModelLr?: number;
  batchSize?: number;
  learningStarts?: number;
  imaginationHorizon?: number;
  gamma?: number;
  gaeLambda?: number;
  replayCapacity?: number;
  usePrioritizedReplay?: boolean;
  perAlpha?: number;
  perBeta?: number;
}

export class DreamerTrainer implements Disposable {
  readonly #inner: NativeDreamerTrainerHandle;

  constructor(callbacks: DreamerCallbacks, config?: DreamerTrainerConfig) {
    const wrapped = {
      ...callbacks,
      imagineRollouts: (startObs: Float32Array[], horizon: number) =>
        callbacks.imagineRollouts(startObs, horizon).map(normWorldImagination),
    };
    this.#inner = new native.NativeDreamerTrainer(
      wrapped,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(collectSteps = 1): RlStepSummaryObj {
    return this.#inner.step(collectSteps);
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 11. FlowGrpoTrainer
export interface FlowGrpoCallbacks {
  generate(prompt: RolloutPromptObj, groupMemberIdx: number): DenoisingTrajectoryInput;
  score(sample: DenoisingSampleViewObj): number;
  computeLogProbs(sample: DenoisingSampleViewObj): F32Input;
  applyStep(
    samples: DenoisingSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
  refLogProbs?: (sample: DenoisingSampleViewObj) => F32Input;
}

export interface FlowGrpoTrainerConfig extends BaseTrainConfig {
  groupSize?: number;
  ppoEpochs?: number;
  clipLow?: number;
  clipHigh?: number;
  klBeta?: number;
  klKind?: KlKind;
  advantageKind?: GrpoAdvantageKind;
  videoEarlyStepBoost?: number;
  useCachedRef?: boolean;
}

export class FlowGrpoTrainer implements Disposable {
  readonly #inner: NativeFlowGrpoTrainerHandle;

  constructor(callbacks: FlowGrpoCallbacks, config?: FlowGrpoTrainerConfig) {
    const wrapped = {
      ...callbacks,
      generate: (prompt: RolloutPromptObj, idx: number) =>
        normDenoising(callbacks.generate(prompt, idx)),
    };
    this.#inner = new native.NativeFlowGrpoTrainer(
      wrapped,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(prompts: readonly RolloutPromptInput[]): RlStepSummaryObj {
    return this.#inner.step(prompts.map(normPrompt));
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 12. DiffusionDpoTrainer
export interface DiffusionDpoCallbacks {
  computeLogProbs(sample: DenoisingSampleViewObj): F32Input;
  applyStep(
    samples: DenoisingSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
}

export interface DiffusionDpoTrainerConfig extends Omit<BaseTrainConfig, "weightSyncEvery"> {
  beta?: number;
}

export class DiffusionDpoTrainer implements Disposable {
  readonly #inner: NativeDiffusionDpoTrainerHandle;

  constructor(callbacks: DiffusionDpoCallbacks, config?: DiffusionDpoTrainerConfig) {
    this.#inner = new native.NativeDiffusionDpoTrainer(
      callbacks,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(pairs: readonly DenoisingPreferencePairInput[]): RlStepSummaryObj {
    const nativePairs: DenoisingPreferencePairObj[] = pairs.map((p) => ({
      promptId: BigInt(p.promptId),
      chosen: normDenoising(p.chosen),
      rejected: normDenoising(p.rejected),
    }));
    return this.#inner.step(nativePairs);
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 13. ReflTrainer
export interface ReflCallbacks {
  computeLogProbs(sample: DenoisingSampleViewObj): F32Input;
  scoreAndGrad(
    traj: DenoisingSampleViewObj,
    pred: Float32Array,
  ): { reward: number; grad: F32Input };
  applyStep(
    samples: DenoisingSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
}

export interface ReflTrainerConfig extends Omit<BaseTrainConfig, "weightSyncEvery"> {
  rewardScale?: number;
  anchorWeight?: number;
  truncBackpropSteps?: number;
}

export class ReflTrainer implements Disposable {
  readonly #inner: NativeReflTrainerHandle;

  constructor(callbacks: ReflCallbacks, config?: ReflTrainerConfig) {
    this.#inner = new native.NativeReflTrainer(
      callbacks,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(trajectories: readonly DenoisingTrajectoryInput[]): RlStepSummaryObj {
    return this.#inner.step(trajectories.map(normDenoising));
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 14. VideoGrpoTrainer
export interface VideoGrpoCallbacks {
  generate(prompt: RolloutPromptObj, groupMemberIdx: number): VideoTrajectoryInput;
  score(sample: VideoSampleViewObj): number;
  computeLogProbs(sample: VideoSampleViewObj): F32Input;
  applyStep(
    samples: VideoSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
  refLogProbs?: (sample: VideoSampleViewObj) => F32Input;
}

export interface VideoGrpoTrainerConfig extends BaseTrainConfig {
  groupSize?: number;
  ppoEpochs?: number;
  clipLow?: number;
  clipHigh?: number;
  klBeta?: number;
  klKind?: KlKind;
  advantageKind?: GrpoAdvantageKind;
  temporalSmoothnessPenalty?: number;
  flickerPenalty?: number;
  earlyChunkWeight?: number;
  useCachedRef?: boolean;
}

export class VideoGrpoTrainer implements Disposable {
  readonly #inner: NativeVideoGrpoTrainerHandle;

  constructor(callbacks: VideoGrpoCallbacks, config?: VideoGrpoTrainerConfig) {
    const wrapped = {
      ...callbacks,
      generate: (prompt: RolloutPromptObj, idx: number) =>
        normVideo(callbacks.generate(prompt, idx)),
    };
    this.#inner = new native.NativeVideoGrpoTrainer(
      wrapped,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(prompts: readonly RolloutPromptInput[]): RlStepSummaryObj {
    return this.#inner.step(prompts.map(normPrompt));
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 15. SelfForcingVideoTrainer
export interface SelfForcingVideoCallbacks {
  generate(noise: Float32Array, conditioning: Float32Array, timestep: number): F32Input;
  applyGeneratorStep(batch: GeneratorStepBatchObj): ApplyStepReturn;
  predictRealScore(noisyX: Float32Array, conditioning: Float32Array, timestep: number): F32Input;
  predictFakeScore(noisyX: Float32Array, conditioning: Float32Array, timestep: number): F32Input;
  updateFakeScore(batch: ScoreCriticUpdateBatchObj): number;
}

export interface SelfForcingTrainerConfig extends BaseTrainConfig {
  fakeScoreLr?: number;
  fakeScoreStepsPerGenStep?: number;
  normalizeDmdGrad?: boolean;
  boundaryContinuityWeight?: number;
  gradHorizonChunks?: number | null;
}

export class SelfForcingVideoTrainer implements Disposable {
  readonly #inner: NativeSelfForcingVideoTrainerHandle;

  constructor(callbacks: SelfForcingVideoCallbacks, config?: SelfForcingTrainerConfig) {
    this.#inner = new native.NativeSelfForcingVideoTrainer(
      callbacks,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(batch: readonly SelfForcingVideoItemInput[]): RlStepSummaryObj {
    const nativeBatch: SelfForcingVideoItemObj[] = batch.map((it) => ({
      chunkNoises: it.chunkNoises.map(toF32),
      chunkDiffNoises: it.chunkDiffNoises.map(toF32),
      chunkTimesteps: toF32(it.chunkTimesteps),
      promptConditioning: toF32(it.promptConditioning),
    }));
    return this.#inner.step(nativeBatch);
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 16. AudioLmGrpoTrainer
export interface AudioLmGrpoCallbacks {
  generate(prompt: RolloutPromptObj, groupMemberIdx: number): AudioLmRolloutInput;
  score(sample: AudioLmSampleViewObj): number;
  computeLogProbs(sample: AudioLmSampleViewObj): F32Input;
  applyStep(
    samples: AudioLmSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
  refLogProbs?: (sample: AudioLmSampleViewObj) => F32Input;
}

export interface AudioLmGrpoTrainerConfig extends BaseTrainConfig {
  groupSize?: number;
  ppoEpochs?: number;
  clipLow?: number;
  clipHigh?: number;
  klBeta?: number;
  klKind?: KlKind;
  advantageKind?: GrpoAdvantageKind;
  textWeight?: number;
  codebookWeights?: readonly number[];
  alignmentPenaltyWeight?: number;
  minFramesPerTok?: number;
  maxFramesPerTok?: number;
  useCachedRef?: boolean;
}

export class AudioLmGrpoTrainer implements Disposable {
  readonly #inner: NativeAudioLmGrpoTrainerHandle;

  constructor(callbacks: AudioLmGrpoCallbacks, config?: AudioLmGrpoTrainerConfig) {
    const wrapped = {
      ...callbacks,
      generate: (prompt: RolloutPromptObj, idx: number) =>
        normAudio(callbacks.generate(prompt, idx)),
    };
    const cfg = config?.codebookWeights
      ? { ...config, codebookWeights: [...config.codebookWeights] }
      : config;
    this.#inner = new native.NativeAudioLmGrpoTrainer(
      wrapped,
      normalizeConfig(cfg as Record<string, unknown> | undefined),
    );
  }

  step(prompts: readonly RolloutPromptInput[]): RlStepSummaryObj {
    return this.#inner.step(prompts.map(normPrompt));
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 17. AudioLmDpoTrainer
export interface AudioLmDpoCallbacks {
  computeLogProbs(sample: AudioLmSampleViewObj): F32Input;
  applyStep(
    samples: AudioLmSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
  refLogProbs?: (sample: AudioLmSampleViewObj) => F32Input;
}

export interface AudioLmDpoTrainerConfig extends Omit<BaseTrainConfig, "weightSyncEvery"> {
  beta?: number;
  lossKind?: DpoLossKind;
  labelSmoothing?: number;
  simpoGamma?: number;
  textWeight?: number;
  codebookWeights?: readonly number[];
  lengthNormalize?: boolean;
  useCachedRef?: boolean;
}

export class AudioLmDpoTrainer implements Disposable {
  readonly #inner: NativeAudioLmDpoTrainerHandle;

  constructor(callbacks: AudioLmDpoCallbacks, config?: AudioLmDpoTrainerConfig) {
    const cfg = config?.codebookWeights
      ? { ...config, codebookWeights: [...config.codebookWeights] }
      : config;
    this.#inner = new native.NativeAudioLmDpoTrainer(
      callbacks,
      normalizeConfig(cfg as Record<string, unknown> | undefined),
    );
  }

  step(pairs: readonly AudioLmPreferencePairInput[]): RlStepSummaryObj {
    const nativePairs: AudioLmPreferencePairObj[] = pairs.map((p) => ({
      promptId: BigInt(p.promptId),
      chosen: normAudio(p.chosen),
      rejected: normAudio(p.rejected),
    }));
    return this.#inner.step(nativePairs);
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 18. AudioLmOpdTrainer
export interface AudioLmOpdCallbacks {
  generate(prompt: RolloutPromptObj, groupMemberIdx: number): AudioLmRolloutInput;
  computeLogProbs(sample: AudioLmSampleViewObj): F32Input;
  teacherLogProbs(sample: AudioLmSampleViewObj): F32Input;
  applyStep(
    samples: AudioLmSampleViewObj[],
    grads: Float32Array[],
    learningRate: number,
    maxGradNorm: number | null,
  ): ApplyStepReturn;
  acousticRefLogProbs?: (sample: AudioLmSampleViewObj) => F32Input;
}

export interface AudioLmOpdTrainerConfig extends BaseTrainConfig {
  groupSize?: number;
  mode?: AudioLmOpdMode;
  divergence?: OpdDivergenceKind;
  jsdBeta?: number;
  skewAlpha?: number;
  textWeight?: number;
  codebookWeights?: readonly number[];
  acousticAnchorWeight?: number;
}

export class AudioLmOpdTrainer implements Disposable {
  readonly #inner: NativeAudioLmOpdTrainerHandle;

  constructor(callbacks: AudioLmOpdCallbacks, config?: AudioLmOpdTrainerConfig) {
    const wrapped = {
      ...callbacks,
      generate: (prompt: RolloutPromptObj, idx: number) =>
        normAudio(callbacks.generate(prompt, idx)),
    };
    const cfg = config?.codebookWeights
      ? { ...config, codebookWeights: [...config.codebookWeights] }
      : config;
    this.#inner = new native.NativeAudioLmOpdTrainer(
      wrapped,
      normalizeConfig(cfg as Record<string, unknown> | undefined),
    );
  }

  step(prompts: readonly RolloutPromptInput[]): RlStepSummaryObj {
    return this.#inner.step(prompts.map(normPrompt));
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 19. DmdTrainer
export interface DmdCallbacks {
  generate(noise: Float32Array, conditioning: Float32Array, timestep: number): F32Input;
  applyGeneratorStep(batch: GeneratorStepBatchObj): ApplyStepReturn;
  predictRealScore(noisyX: Float32Array, conditioning: Float32Array, timestep: number): F32Input;
  predictFakeScore(noisyX: Float32Array, conditioning: Float32Array, timestep: number): F32Input;
  updateFakeScore(batch: ScoreCriticUpdateBatchObj): number;
  ganLogit?: (noisyX: Float32Array, conditioning: Float32Array, timestep: number) => number | null;
  updateGanCritic?: (batch: GanCriticUpdateBatchObj) => number;
}

export interface DmdTrainerConfig extends BaseTrainConfig {
  fakeScoreLr?: number;
  fakeScoreStepsPerGenStep?: number;
  normalizeDmdGrad?: boolean;
  ganWeight?: number;
  regressionAnchorWeight?: number;
}

export class DmdTrainer implements Disposable {
  readonly #inner: NativeDmdTrainerHandle;

  constructor(callbacks: DmdCallbacks, config?: DmdTrainerConfig) {
    this.#inner = new native.NativeDmdTrainer(
      callbacks,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(batch: readonly DmdBatchItemInput[]): RlStepSummaryObj {
    const nativeBatch: DmdBatchItemObj[] = batch.map((it) => {
      const obj: DmdBatchItemObj = {
        noise: toF32(it.noise),
        conditioning: toF32(it.conditioning),
        diffusionNoise: toF32(it.diffusionNoise),
        timestep: it.timestep,
      };
      if (it.realSample !== undefined && it.realSample !== null) {
        obj.realSample = toF32(it.realSample);
      }
      if (it.odeAnchor !== undefined && it.odeAnchor !== null) {
        obj.odeAnchor = toF32(it.odeAnchor);
      }
      return obj;
    });
    return this.#inner.step(nativeBatch);
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// 20. ScmTrainer
export interface ScmCallbacks {
  generate(noise: Float32Array, conditioning: Float32Array, timestep: number): F32Input;
  applyGeneratorStep(batch: GeneratorStepBatchObj): ApplyStepReturn;
}

export interface ScmTrainerConfig extends Omit<BaseTrainConfig, "weightSyncEvery"> {
  huberC?: number;
  tangentWarmupSteps?: number;
}

export class ScmTrainer implements Disposable {
  readonly #inner: NativeScmTrainerHandle;

  constructor(callbacks: ScmCallbacks, config?: ScmTrainerConfig) {
    this.#inner = new native.NativeScmTrainer(
      callbacks,
      normalizeConfig(config as Record<string, unknown> | undefined),
    );
  }

  step(batch: readonly ScmBatchItemInput[]): RlStepSummaryObj {
    const nativeBatch: ScmBatchItemObj[] = batch.map((it) => ({
      cleanSample: toF32(it.cleanSample),
      noise: toF32(it.noise),
      conditioning: toF32(it.conditioning),
      tHigh: it.tHigh,
      tLow: it.tLow,
    }));
    return this.#inner.step(nativeBatch);
  }

  get stepCount(): number {
    return this.#inner.stepCount;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}
