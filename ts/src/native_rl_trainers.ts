import type { AlignmentSpanInput } from "./native.js";

// ============================================================================
// Layer 6: 20 Real Callback-Bridged RL Trainer Native Addon Interfaces
// ============================================================================

export interface RlStepSummaryObj {
  step: number;
  loss: number;
  gradNorm: number;
  weightGeneration: bigint;
  metrics: Record<string, number>;
}

export interface RolloutPromptObj {
  promptId: bigint;
  tokenIds?: number[] | null | undefined;
  conditioning?: Float32Array | null | undefined;
  text?: string | null | undefined;
  groundTruth?: string | null | undefined;
}

export interface TokenRolloutObj {
  promptIds: number[];
  responseIds: number[];
  oldLogProbs: Float32Array;
  refLogProbs?: Float32Array | null | undefined;
  values?: Float32Array | null | undefined;
  finishReason?: string | null | undefined;
}

export interface TokenSampleViewObj {
  sampleId: bigint;
  groupId: bigint;
  promptIds: number[];
  responseIds: number[];
  oldLogProbs: Float32Array;
  refLogProbs?: Float32Array | null | undefined;
  values?: Float32Array | null | undefined;
}

export interface TokenPreferencePairObj {
  promptId: bigint;
  chosen: TokenRolloutObj;
  rejected: TokenRolloutObj;
}

export interface TokenKtoSampleObj {
  promptId: bigint;
  sample: TokenRolloutObj;
  desirable: boolean;
}

export interface SftSampleObj {
  inputIds: number[];
  targetIds: number[];
  lossMask: boolean[];
}

export interface DenoisingTrajectoryObj {
  latentShape?: number[] | null | undefined;
  timesteps: Float32Array;
  stepLogProbs: Float32Array;
  stepRefLogProbs?: Float32Array | null | undefined;
  stepWeights?: Float32Array | null | undefined;
  predVelocityOrEps?: Float32Array | null | undefined;
  refVelocityOrEps?: Float32Array | null | undefined;
  targetVelocityOrEps?: Float32Array | null | undefined;
  finalSample: Float32Array;
  promptEmbedding?: Float32Array | null | undefined;
}

export interface DenoisingSampleViewObj {
  sampleId: bigint;
  groupId: bigint;
  latentShape: number[];
  timesteps: Float32Array;
  stepLogProbs: Float32Array;
  predVelocityOrEps: Float32Array;
  targetVelocityOrEps: Float32Array;
  finalSample: Float32Array;
  promptEmbedding: Float32Array;
}

export interface DenoisingPreferencePairObj {
  promptId: bigint;
  chosen: DenoisingTrajectoryObj;
  rejected: DenoisingTrajectoryObj;
}

export interface VideoTrajectoryObj {
  latentShape?: number[] | null | undefined;
  perFrameTimesteps?: Float32Array | null | undefined;
  chunkBoundaries?: number[] | null | undefined;
  chunkLogProbs: Float32Array;
  chunkRefLogProbs?: Float32Array | null | undefined;
  frameLatents: Float32Array[];
  motionMagnitudes?: Float32Array | null | undefined;
  conditioning?: Float32Array | null | undefined;
  fps?: number | null | undefined;
}

export interface VideoSampleViewObj {
  sampleId: bigint;
  groupId: bigint;
  latentShape: number[];
  chunkLogProbs: Float32Array;
  frameLatents: Float32Array[];
  conditioning: Float32Array;
  fps: number;
}

export interface AudioLmRolloutObj {
  textIds: number[];
  textOldLogProbs: Float32Array;
  textRefLogProbs?: Float32Array | null | undefined;
  codebookTokens: number[][];
  codebookOldLogProbs: Float32Array[];
  codebookRefLogProbs?: Float32Array[] | null | undefined;
  alignmentSpans?: AlignmentSpanInput[] | null | undefined;
  sampleRateHz?: number | null | undefined;
  frameRateHz?: number | null | undefined;
  transcript?: string | null | undefined;
  speakerEmbedding?: Float32Array | null | undefined;
}

export interface AudioLmSampleViewObj {
  sampleId: bigint;
  groupId: bigint;
  textIds: number[];
  textOldLogProbs: Float32Array;
  codebookTokens: number[][];
  codebookOldLogProbs: Float32Array[];
  sampleRateHz: number;
  frameRateHz: number;
}

export interface AudioLmPreferencePairObj {
  promptId: bigint;
  chosen: AudioLmRolloutObj;
  rejected: AudioLmRolloutObj;
}

export interface SelfForcingVideoItemObj {
  chunkNoises: Float32Array[];
  chunkDiffNoises: Float32Array[];
  chunkTimesteps: Float32Array;
  promptConditioning: Float32Array;
}

export interface DmdBatchItemObj {
  noise: Float32Array;
  conditioning: Float32Array;
  diffusionNoise: Float32Array;
  timestep: number;
  realSample?: Float32Array | null | undefined;
  odeAnchor?: Float32Array | null | undefined;
}

export interface ScmBatchItemObj {
  cleanSample: Float32Array;
  noise: Float32Array;
  conditioning: Float32Array;
  tHigh: number;
  tLow: number;
}

export interface ControlUpdateBatchObj {
  obs: Float32Array[];
  actions: Float32Array[];
  logProbGrads: Float32Array;
  returns: Float32Array;
  vfCoef: number;
  learningRate: number;
  maxGradNorm: number | null;
}

export interface SacCriticUpdateBatchObj {
  obs: Float32Array[];
  actions: Float32Array[];
  targets: Float32Array;
  isWeights: Float32Array;
  learningRate: number;
}

export interface DqnUpdateBatchObj {
  obs: Float32Array[];
  actions: number[];
  targets: Float32Array;
  isWeights: Float32Array;
  huberDelta: number;
  learningRate: number;
}

export interface DreamerWorldUpdateBatchObj {
  obs: Float32Array[];
  actions: Float32Array[];
  rewards: Float32Array;
  nextObs: Float32Array[];
  terminated: boolean[];
  learningRate: number;
}

export interface WorldModelUpdateStatsObj {
  dynamicsKl: number;
  reconLoss: number;
  rewardLoss: number;
  continueLoss: number;
  gradNorm: number;
}

export interface WorldImaginationRolloutObj {
  latentStates: Float32Array[];
  actions: Float32Array[];
  predictedRewards: Float32Array;
  predictedContinues: Float32Array;
  values: Float32Array;
  logProbs: Float32Array;
}

export interface DreamerAcUpdateBatchObj {
  imaginations: WorldImaginationRolloutObj[];
  lambdaReturns: Float32Array[];
  advantages: Float32Array[];
  learningRate: number;
}

export interface GeneratorStepBatchObj {
  noiseBatch: Float32Array[];
  conditioningBatch: Float32Array[];
  timesteps: Float32Array;
  outputGrads: Float32Array[];
  learningRate: number;
  maxGradNorm: number | null;
}

export interface ScoreCriticUpdateBatchObj {
  noisyBatch: Float32Array[];
  conditioningBatch: Float32Array[];
  timesteps: Float32Array;
  targets: Float32Array[];
  learningRate: number;
}

export interface GanCriticUpdateBatchObj {
  realNoisy: Float32Array[];
  fakeNoisy: Float32Array[];
  conditioning: Float32Array[];
  timesteps: Float32Array;
  learningRate: number;
}

// --- Native Trainer Handle Interfaces ---

export interface NativeBaseTrainerHandle {
  readonly stepCount: number;
  readonly isDisposed: boolean;
  dispose(): void;
}

export interface NativeGrpoTrainerHandle extends NativeBaseTrainerHandle {
  step(prompts: RolloutPromptObj[]): RlStepSummaryObj;
}

export interface NativePpoTrainerHandle extends NativeBaseTrainerHandle {
  step(prompts: RolloutPromptObj[]): RlStepSummaryObj;
}

export interface NativeDpoTrainerHandle extends NativeBaseTrainerHandle {
  step(pairs: TokenPreferencePairObj[]): RlStepSummaryObj;
  stepKto(batch: TokenKtoSampleObj[]): RlStepSummaryObj;
}

export interface NativeSftTrainerHandle extends NativeBaseTrainerHandle {
  step(batch: SftSampleObj[]): RlStepSummaryObj;
}

export interface NativeOpdTrainerHandle extends NativeBaseTrainerHandle {
  step(prompts: RolloutPromptObj[]): RlStepSummaryObj;
}

export interface NativeRewardTrainerHandle extends NativeBaseTrainerHandle {
  step(pairs: TokenPreferencePairObj[]): RlStepSummaryObj;
}

export interface NativeEnvPpoTrainerHandle extends NativeBaseTrainerHandle {
  readonly envStepsTotal: number;
  step(): RlStepSummaryObj;
}

export interface NativeSacTrainerHandle extends NativeBaseTrainerHandle {
  readonly alpha: number;
  readonly replayLen: number;
  step(collectSteps?: number | null): RlStepSummaryObj;
}

export interface NativeDqnTrainerHandle extends NativeBaseTrainerHandle {
  readonly epsilon: number;
  step(collectSteps?: number | null): RlStepSummaryObj;
}

export interface NativeDreamerTrainerHandle extends NativeBaseTrainerHandle {
  step(collectSteps?: number | null): RlStepSummaryObj;
}

export interface NativeFlowGrpoTrainerHandle extends NativeBaseTrainerHandle {
  step(prompts: RolloutPromptObj[]): RlStepSummaryObj;
}

export interface NativeDiffusionDpoTrainerHandle extends NativeBaseTrainerHandle {
  step(pairs: DenoisingPreferencePairObj[]): RlStepSummaryObj;
}

export interface NativeReflTrainerHandle extends NativeBaseTrainerHandle {
  step(trajectories: DenoisingTrajectoryObj[]): RlStepSummaryObj;
}

export interface NativeVideoGrpoTrainerHandle extends NativeBaseTrainerHandle {
  step(prompts: RolloutPromptObj[]): RlStepSummaryObj;
}

export interface NativeSelfForcingVideoTrainerHandle extends NativeBaseTrainerHandle {
  step(batch: SelfForcingVideoItemObj[]): RlStepSummaryObj;
}

export interface NativeAudioLmGrpoTrainerHandle extends NativeBaseTrainerHandle {
  step(prompts: RolloutPromptObj[]): RlStepSummaryObj;
}

export interface NativeAudioLmDpoTrainerHandle extends NativeBaseTrainerHandle {
  step(pairs: AudioLmPreferencePairObj[]): RlStepSummaryObj;
}

export interface NativeAudioLmOpdTrainerHandle extends NativeBaseTrainerHandle {
  step(prompts: RolloutPromptObj[]): RlStepSummaryObj;
}

export interface NativeDmdTrainerHandle extends NativeBaseTrainerHandle {
  step(batch: DmdBatchItemObj[]): RlStepSummaryObj;
}

export interface NativeScmTrainerHandle extends NativeBaseTrainerHandle {
  step(batch: ScmBatchItemObj[]): RlStepSummaryObj;
}

export interface NativeRlTrainersAddon {
  NativeGrpoTrainer: new (callbacks: object, config?: object | null) => NativeGrpoTrainerHandle;
  NativePpoTrainer: new (callbacks: object, config?: object | null) => NativePpoTrainerHandle;
  NativeDpoTrainer: new (callbacks: object, config?: object | null) => NativeDpoTrainerHandle;
  NativeSftTrainer: new (callbacks: object, config?: object | null) => NativeSftTrainerHandle;
  NativeOpdTrainer: new (callbacks: object, config?: object | null) => NativeOpdTrainerHandle;
  NativeRewardTrainer: new (callbacks: object, config?: object | null) => NativeRewardTrainerHandle;
  NativeEnvPpoTrainer: new (callbacks: object, config?: object | null) => NativeEnvPpoTrainerHandle;
  NativeSacTrainer: new (callbacks: object, config?: object | null) => NativeSacTrainerHandle;
  NativeDqnTrainer: new (callbacks: object, config?: object | null) => NativeDqnTrainerHandle;
  NativeDreamerTrainer: new (
    callbacks: object,
    config?: object | null,
  ) => NativeDreamerTrainerHandle;
  NativeFlowGrpoTrainer: new (
    callbacks: object,
    config?: object | null,
  ) => NativeFlowGrpoTrainerHandle;
  NativeDiffusionDpoTrainer: new (
    callbacks: object,
    config?: object | null,
  ) => NativeDiffusionDpoTrainerHandle;
  NativeReflTrainer: new (callbacks: object, config?: object | null) => NativeReflTrainerHandle;
  NativeVideoGrpoTrainer: new (
    callbacks: object,
    config?: object | null,
  ) => NativeVideoGrpoTrainerHandle;
  NativeSelfForcingVideoTrainer: new (
    callbacks: object,
    config?: object | null,
  ) => NativeSelfForcingVideoTrainerHandle;
  NativeAudioLmGrpoTrainer: new (
    callbacks: object,
    config?: object | null,
  ) => NativeAudioLmGrpoTrainerHandle;
  NativeAudioLmDpoTrainer: new (
    callbacks: object,
    config?: object | null,
  ) => NativeAudioLmDpoTrainerHandle;
  NativeAudioLmOpdTrainer: new (
    callbacks: object,
    config?: object | null,
  ) => NativeAudioLmOpdTrainerHandle;
  NativeDmdTrainer: new (callbacks: object, config?: object | null) => NativeDmdTrainerHandle;
  NativeScmTrainer: new (callbacks: object, config?: object | null) => NativeScmTrainerHandle;
}
