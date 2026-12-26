import {
  native,
  type AlignmentSpanInput,
  type CalibratedLossResult,
  type DiffusionDpoResult,
  type DpoLossResult,
  type FqlStepResult,
  type GaeResult,
  type GrpoGuardRatioResult,
  type GrpoLossResult,
  type MaskedPolicyLossResult,
  type NativePrioritizedReplayBufferHandle,
  type NativeUniformReplayBufferHandle,
  type OpdDivergenceResult,
  type PolicyStepLossResult,
  type PpoClipLossResult,
  type PreferenceMarginResult,
  type ReinFlowStepResult,
  type ReplayBatchObj,
  type SacAlphaResult,
  type ScalarGradResult,
} from "./native.js";

export type ProperScoringRuleName = "log" | "brier" | "spherical" | "hybrid";

export interface GrpoGuardOptions {
  targetStd?: number;
  varianceEps?: number;
  epsLow?: number;
  epsHigh?: number;
  centerLogRatios?: boolean;
  alwaysNormalize?: boolean;
}

export interface ReinFlowOptions {
  refLogProb?: number | null;
  clipLow?: number;
  clipHigh?: number;
  entropyCoef?: number;
  klBeta?: number;
  klKind?: "k1" | "k2" | "k3";
  minLogSigma?: number;
  maxLogSigma?: number;
}

export interface FqlStepInput {
  vPred: readonly number[];
  a0Noise: readonly number[];
  a1Data: readonly number[];
  qPred: number;
  reward: number;
  done: boolean;
  nextTargetQ: number;
  a1Step: readonly number[];
  aFlowSg: readonly number[];
  q1Step: number;
  dQDa: readonly number[];
}

export interface FqlOptions {
  gamma?: number;
  alphaDistill?: number;
  bcWeight?: number;
  criticWeight?: number;
  actorWeight?: number;
}

export type {
  AlignmentSpanInput,
  CalibratedLossResult,
  DiffusionDpoResult,
  DpoLossResult,
  FqlStepResult,
  GaeResult,
  GrpoGuardRatioResult,
  GrpoLossResult,
  MaskedPolicyLossResult,
  OpdDivergenceResult,
  PolicyStepLossResult,
  PpoClipLossResult,
  PreferenceMarginResult,
  ReinFlowStepResult,
  ReplayBatchObj,
  SacAlphaResult,
  ScalarGradResult,
};
export {
  depthLadderSchedule,
  depthDistillationStep,
  meanFlowStep,
  shortcutScfmStep,
  type DepthDistillationModeName,
  type DepthDistillationDivergenceName,
  type DepthDistillationOptions,
  type DepthDistillationStepResult,
  type MeanFlowOptions,
  type MeanFlowStepResult,
  type ShortcutScfmOptions,
  type ShortcutScfmStepResult,
} from "./framework.js";

type F32Input = Float32Array | readonly number[];

function toF32(v: F32Input): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

export function grpoLoss(
  policyLogprobs: F32Input,
  oldLogprobs: F32Input,
  advantages: F32Input,
  opts?: { refLogprobs?: F32Input; clipLow?: number; clipHigh?: number; klBeta?: number },
): GrpoLossResult {
  return native.rlGrpoLoss(
    toF32(policyLogprobs),
    toF32(oldLogprobs),
    toF32(advantages),
    opts?.refLogprobs ? toF32(opts.refLogprobs) : null,
    opts?.clipLow ?? null,
    opts?.clipHigh ?? null,
    opts?.klBeta ?? null,
  );
}

export function opdDivergenceLoss(studentLogProbs: F32Input, teacherLogProbs: F32Input): number {
  return native.rlOpdDivergenceLoss(toF32(studentLogProbs), toF32(teacherLogProbs));
}

export function opdDivergenceLossEx(
  studentLogProbs: F32Input,
  teacherLogProbs: F32Input,
  opts?: {
    weights?: F32Input;
    kind?: "reverse_kl" | "forward_kl" | "jsd" | "skew_kl";
    beta?: number;
    alpha?: number;
  },
): OpdDivergenceResult {
  return native.rlOpdDivergenceLossEx(
    toF32(studentLogProbs),
    toF32(teacherLogProbs),
    opts?.weights ? toF32(opts.weights) : null,
    opts?.kind ?? null,
    opts?.beta ?? null,
    opts?.alpha ?? null,
  );
}

export function grpoAdvantages(
  groupIds: readonly (bigint | number)[],
  rewards: F32Input,
  opts?: { scaleByStd?: boolean; eps?: number },
): Float32Array {
  return native.rlGrpoAdvantages(
    groupIds.map((g) => BigInt(g)),
    toF32(rewards),
    opts?.scaleByStd ?? null,
    opts?.eps ?? null,
  );
}

export function rlooAdvantages(
  groupIds: readonly (bigint | number)[],
  rewards: F32Input,
): Float32Array {
  return native.rlRlooAdvantages(
    groupIds.map((g) => BigInt(g)),
    toF32(rewards),
  );
}

export function gaeAdvantages(
  rewards: F32Input,
  values: F32Input,
  dones: readonly boolean[],
  opts?: { lastValue?: number; gamma?: number; gaeLambda?: number; normalize?: boolean },
): GaeResult {
  return native.rlGaeAdvantages(
    toF32(rewards),
    toF32(values),
    [...dones],
    opts?.lastValue ?? null,
    opts?.gamma ?? null,
    opts?.gaeLambda ?? null,
    opts?.normalize ?? null,
  );
}

export function monteCarloReturns(
  rewards: F32Input,
  dones: readonly boolean[],
  gamma = 0.99,
): Float32Array {
  return native.rlMonteCarloReturns(toF32(rewards), [...dones], gamma);
}

export function nStepTdTargets(
  rewards: F32Input,
  dones: readonly boolean[],
  bootstrapValues: F32Input,
  opts?: { gamma?: number; nStep?: number },
): Float32Array {
  return native.rlNStepTdTargets(
    toF32(rewards),
    [...dones],
    toF32(bootstrapValues),
    opts?.gamma ?? null,
    opts?.nStep ?? null,
  );
}

export function klDivergence(
  logPi: number,
  logRef: number,
  klKind: "k1" | "k2" | "k3" = "k3",
): number {
  return native.rlKlDivergence(logPi, logRef, klKind);
}

export function ppoClipLoss(
  newLogProbs: F32Input,
  oldLogProbs: F32Input,
  advantages: F32Input,
  opts?: {
    clipLow?: number;
    clipHigh?: number;
    entropyCoef?: number;
    refLogProbs?: F32Input;
    klCoef?: number;
    klKind?: "k1" | "k2" | "k3";
  },
): PpoClipLossResult {
  return native.rlPpoClipLoss(
    toF32(newLogProbs),
    toF32(oldLogProbs),
    toF32(advantages),
    opts?.clipLow ?? null,
    opts?.clipHigh ?? null,
    opts?.entropyCoef ?? null,
    opts?.refLogProbs ? toF32(opts.refLogProbs) : null,
    opts?.klCoef ?? null,
    opts?.klKind ?? null,
  );
}

export function dpoLoss(
  policyChosenLogp: F32Input,
  policyRejectedLogp: F32Input,
  opts?: {
    refChosenLogp?: F32Input;
    refRejectedLogp?: F32Input;
    beta?: number;
    kind?: "sigmoid" | "ipo" | "cdpo" | "simpo";
    labelSmoothing?: number;
    simpoGamma?: number;
  },
): DpoLossResult {
  return native.rlDpoLoss(
    toF32(policyChosenLogp),
    toF32(policyRejectedLogp),
    opts?.refChosenLogp ? toF32(opts.refChosenLogp) : null,
    opts?.refRejectedLogp ? toF32(opts.refRejectedLogp) : null,
    opts?.beta ?? null,
    opts?.kind ?? null,
    opts?.labelSmoothing ?? null,
    opts?.simpoGamma ?? null,
  );
}

export function sftMaskedCeLoss(
  tokenLogProbs: F32Input,
  lossMask: readonly boolean[],
): ScalarGradResult {
  return native.rlSftMaskedCeLoss(toF32(tokenLogProbs), [...lossMask]);
}

export function ktoLoss(
  policyLogp: F32Input,
  refLogp: F32Input,
  desirable: readonly boolean[],
  opts?: { beta?: number; desirableWeight?: number; undesirableWeight?: number },
): ScalarGradResult {
  return native.rlKtoLoss(
    toF32(policyLogp),
    toF32(refLogp),
    [...desirable],
    opts?.beta ?? null,
    opts?.desirableWeight ?? null,
    opts?.undesirableWeight ?? null,
  );
}

export function orpoLoss(
  chosenAvgLogp: F32Input,
  rejectedAvgLogp: F32Input,
  lam = 0.1,
): PreferenceMarginResult {
  return native.rlOrpoLoss(toF32(chosenAvgLogp), toF32(rejectedAvgLogp), lam);
}

export function bradleyTerryRewardLoss(
  chosenScores: F32Input,
  rejectedScores: F32Input,
  margin = 0.0,
): PreferenceMarginResult {
  return native.rlBradleyTerryRewardLoss(toF32(chosenScores), toF32(rejectedScores), margin);
}

export function opdHybridAdvantage(
  studentLogProbs: F32Input,
  teacherLogProbs: F32Input,
  rlAdvantage: number,
  opts?: { rlWeight?: number; opdWeight?: number },
): Float32Array {
  return native.rlOpdHybridAdvantage(
    toF32(studentLogProbs),
    toF32(teacherLogProbs),
    rlAdvantage,
    opts?.rlWeight ?? null,
    opts?.opdWeight ?? null,
  );
}

export function dmdScoreMatchingGrad(
  xFake: F32Input,
  realScorePred: F32Input,
  fakeScorePred: F32Input,
  opts?: { timestepWeight?: number; normalize?: boolean },
): ScalarGradResult {
  return native.rlDmdScoreMatchingGrad(
    toF32(xFake),
    toF32(realScorePred),
    toF32(fakeScorePred),
    opts?.timestepWeight ?? null,
    opts?.normalize ?? null,
  );
}

export function dmd2GanCriticLoss(realLogits: F32Input, fakeLogits: F32Input): number {
  return native.rlDmd2GanCriticLoss(toF32(realLogits), toF32(fakeLogits));
}

export function dmd2GanGeneratorLoss(fakeLogits: F32Input): number {
  return native.rlDmd2GanGeneratorLoss(toF32(fakeLogits));
}

export function dmdRegressionAnchorLoss(
  xFake: F32Input,
  xAnchor: F32Input,
  weight = 1.0,
): ScalarGradResult {
  return native.rlDmdRegressionAnchorLoss(toF32(xFake), toF32(xAnchor), weight);
}

export function fakeScoreDenoisingLoss(
  fakeScorePred: F32Input,
  target: F32Input,
  weight = 1.0,
): number {
  return native.rlFakeScoreDenoisingLoss(toF32(fakeScorePred), toF32(target), weight);
}

export function scmConsistencyLoss(
  predT: F32Input,
  targetTMinusDt: F32Input,
  opts?: { huberC?: number; weight?: number },
): ScalarGradResult {
  return native.rlScmConsistencyLoss(
    toF32(predT),
    toF32(targetTMinusDt),
    opts?.huberC ?? null,
    opts?.weight ?? null,
  );
}

export function ddpoFlowGrpoLoss(
  newStepLogProbs: F32Input,
  oldStepLogProbs: F32Input,
  advantage: number,
  opts?: {
    refStepLogProbs?: F32Input;
    stepWeights?: F32Input;
    clipLow?: number;
    clipHigh?: number;
    klBeta?: number;
    klKind?: "k1" | "k2" | "k3";
  },
): PolicyStepLossResult {
  return native.rlDdpoFlowGrpoLoss(
    toF32(newStepLogProbs),
    toF32(oldStepLogProbs),
    advantage,
    opts?.refStepLogProbs ? toF32(opts.refStepLogProbs) : null,
    opts?.stepWeights ? toF32(opts.stepWeights) : null,
    opts?.clipLow ?? null,
    opts?.clipHigh ?? null,
    opts?.klBeta ?? null,
    opts?.klKind ?? null,
  );
}

export function diffusionDpoLoss(
  modelPredW: F32Input,
  targetW: F32Input,
  refPredW: F32Input,
  modelPredL: F32Input,
  targetL: F32Input,
  refPredL: F32Input,
  beta = 1000.0,
): DiffusionDpoResult {
  return native.rlDiffusionDpoLoss(
    toF32(modelPredW),
    toF32(targetW),
    toF32(refPredW),
    toF32(modelPredL),
    toF32(targetL),
    toF32(refPredL),
    beta,
  );
}

export function reflDirectRewardLoss(
  rewardScore: number,
  rewardScale: number,
  modelPred: F32Input,
  opts?: { anchorPred?: F32Input; anchorWeight?: number },
): ScalarGradResult {
  return native.rlReflDirectRewardLoss(
    rewardScore,
    rewardScale,
    toF32(modelPred),
    opts?.anchorPred ? toF32(opts.anchorPred) : null,
    opts?.anchorWeight ?? null,
  );
}

export function videoTemporalConsistencyLoss(
  frameLatents: readonly F32Input[],
  opts?: { firstOrderWeight?: number; flickerWeight?: number },
): number {
  return native.rlVideoTemporalConsistencyLoss(
    frameLatents.map(toF32),
    opts?.firstOrderWeight ?? null,
    opts?.flickerWeight ?? null,
  );
}

export function rvqMultiCodebookGrpoLoss(
  newTextLp: F32Input,
  oldTextLp: F32Input,
  newCbLps: readonly F32Input[],
  oldCbLps: readonly F32Input[],
  textWeight: number,
  codebookWeights: readonly number[],
  advantage: number,
  opts?: {
    refTextLp?: F32Input;
    refCbLps?: readonly F32Input[];
    clipLow?: number;
    clipHigh?: number;
    klBeta?: number;
    klKind?: "k1" | "k2" | "k3";
  },
): PolicyStepLossResult {
  return native.rlRvqMultiCodebookGrpoLoss(
    toF32(newTextLp),
    toF32(oldTextLp),
    newCbLps.map(toF32),
    oldCbLps.map(toF32),
    textWeight,
    [...codebookWeights],
    advantage,
    opts?.refTextLp ? toF32(opts.refTextLp) : null,
    opts?.refCbLps ? opts.refCbLps.map(toF32) : null,
    opts?.clipLow ?? null,
    opts?.clipHigh ?? null,
    opts?.klBeta ?? null,
    opts?.klKind ?? null,
  );
}

export function audioTextAlignmentLoss(
  spans: readonly AlignmentSpanInput[],
  opts?: { minFramesPerTok?: number; maxFramesPerTok?: number },
): number {
  return native.rlAudioTextAlignmentLoss(
    [...spans],
    opts?.minFramesPerTok ?? null,
    opts?.maxFramesPerTok ?? null,
  );
}

export function sacCriticLoss(
  qPred: F32Input,
  qTarget: F32Input,
  isWeights?: F32Input,
): ScalarGradResult {
  return native.rlSacCriticLoss(toF32(qPred), toF32(qTarget), isWeights ? toF32(isWeights) : null);
}

export function sacActorLoss(logProbs: F32Input, minQValues: F32Input, alpha: number): number {
  return native.rlSacActorLoss(toF32(logProbs), toF32(minQValues), alpha);
}

export function sacAlphaLoss(
  logAlpha: number,
  logProbs: F32Input,
  targetEntropy: number,
): SacAlphaResult {
  return native.rlSacAlphaLoss(logAlpha, toF32(logProbs), targetEntropy);
}

export function td3ActorLoss(q1Values: F32Input): number {
  return native.rlTd3ActorLoss(toF32(q1Values));
}

export function doubleDqnHuberLoss(
  qTaken: F32Input,
  targets: F32Input,
  opts?: { delta?: number; isWeights?: F32Input },
): ScalarGradResult {
  return native.rlDoubleDqnHuberLoss(
    toF32(qTaken),
    toF32(targets),
    opts?.delta ?? null,
    opts?.isWeights ? toF32(opts.isWeights) : null,
  );
}

export function cqlConservativePenalty(
  qAllActions: readonly F32Input[],
  qDataset: F32Input,
  cqlAlpha = 1.0,
): number {
  return native.rlCqlConservativePenalty(qAllActions.map(toF32), toF32(qDataset), cqlAlpha);
}

export function iqlExpectileLoss(qValues: F32Input, vValues: F32Input, tau = 0.7): number {
  return native.rlIqlExpectileLoss(toF32(qValues), toF32(vValues), tau);
}

export function dreamerLambdaReturns(
  rewards: F32Input,
  values: F32Input,
  continues: F32Input,
  opts?: { gamma?: number; gaeLambda?: number },
): Float32Array {
  return native.rlDreamerLambdaReturns(
    toF32(rewards),
    toF32(values),
    toF32(continues),
    opts?.gamma ?? null,
    opts?.gaeLambda ?? null,
  );
}

export function worldDynamicsKlLoss(
  postLogProbs: F32Input,
  priorLogProbs: F32Input,
  freeBits = 1.0,
): number {
  return native.rlWorldDynamicsKlLoss(toF32(postLogProbs), toF32(priorLogProbs), freeBits);
}

export function symlog(x: number): number {
  return native.rlSymlog(x);
}

export function symexp(x: number): number {
  return native.rlSymexp(x);
}

// ============================================================================
// Calibrated Decision RL (RLCD) & Masked Surrogate Losses (PPO / CISPO / GSPO)
// ============================================================================

export function calibratedDecisionLoss(
  candidateLogits: readonly number[],
  targetClass: number,
  opts?: {
    rule?: ProperScoringRuleName;
    klCoef?: number;
    temperature?: number;
    refLogits?: readonly number[] | null;
  },
): CalibratedLossResult {
  return native.rlCalibratedDecisionLoss(
    [...candidateLogits],
    targetClass,
    opts?.rule ?? "brier",
    opts?.klCoef ?? 0.0,
    opts?.temperature ?? 1.0,
    opts?.refLogits ? [...opts.refLogits] : null,
  );
}

export function rlcdReward(
  probs: readonly number[],
  targetClass: number,
  rule: ProperScoringRuleName = "brier",
): number {
  return native.rlRlcdReward([...probs], targetClass, rule);
}

export function ppoClipLossMasked(
  newLogp: F32Input,
  oldLogp: F32Input,
  advantages: F32Input,
  mask: F32Input,
  clipEps = 0.2,
  opts?: {
    entropyCoef?: number;
    refLogp?: F32Input;
    klCoef?: number;
    klKind?: "k1" | "k2" | "k3";
  },
): MaskedPolicyLossResult {
  return native.rlPpoClipLossMasked(
    toF32(newLogp),
    toF32(oldLogp),
    toF32(advantages),
    toF32(mask),
    clipEps,
    opts?.entropyCoef ?? null,
    opts?.refLogp ? toF32(opts.refLogp) : null,
    opts?.klCoef ?? null,
    opts?.klKind ?? null,
  );
}

export function cispoLossMasked(
  newLogp: F32Input,
  oldLogp: F32Input,
  advantages: F32Input,
  mask: F32Input,
  clipEpsLow = 0.2,
  clipEpsHigh = 0.2,
  opts?: {
    refLogp?: F32Input;
    klCoef?: number;
    klKind?: "k1" | "k2" | "k3";
  },
): MaskedPolicyLossResult {
  return native.rlCispoLossMasked(
    toF32(newLogp),
    toF32(oldLogp),
    toF32(advantages),
    toF32(mask),
    clipEpsLow,
    clipEpsHigh,
    opts?.refLogp ? toF32(opts.refLogp) : null,
    opts?.klCoef ?? null,
    opts?.klKind ?? null,
  );
}

export function gspoLossMasked(
  newLogp: F32Input,
  oldLogp: F32Input,
  advantages: F32Input,
  mask: F32Input,
  seqLens: readonly number[],
  clipEps = 0.2,
  opts?: {
    refLogp?: F32Input;
    klCoef?: number;
    klKind?: "k1" | "k2" | "k3";
  },
): MaskedPolicyLossResult {
  return native.rlGspoLossMasked(
    toF32(newLogp),
    toF32(oldLogp),
    toF32(advantages),
    toF32(mask),
    [...seqLens],
    clipEps,
    opts?.refLogp ? toF32(opts.refLogp) : null,
    opts?.klCoef ?? null,
    opts?.klKind ?? null,
  );
}

// ============================================================================
// Multimodal & Physical AI RL: GRPO-Guard, -WER, ReinFlow, Flow Q-Learning
// ============================================================================

export function grpoGuardRegulatedRatio(
  groupLogRatios: readonly number[],
  opts?: GrpoGuardOptions,
): GrpoGuardRatioResult {
  return native.rlGrpoGuardRegulatedRatio(
    [...groupLogRatios],
    opts?.targetStd ?? null,
    opts?.varianceEps ?? null,
    opts?.epsLow ?? null,
    opts?.epsHigh ?? null,
    opts?.centerLogRatios ?? null,
    opts?.alwaysNormalize ?? null,
  );
}

export function negativeWerReward(
  referenceWords: readonly string[],
  hypothesisWords: readonly string[],
): number {
  return native.rlNegativeWerReward([...referenceWords], [...hypothesisWords]);
}

export function reinflowStepLoss(
  mu: readonly (readonly number[])[],
  logSigma: readonly (readonly number[])[],
  nextActions: readonly (readonly number[])[],
  oldLogProb: number,
  advantage: number,
  opts?: ReinFlowOptions,
): ReinFlowStepResult {
  return native.rlReinflowStepLoss(
    mu.map((row) => [...row]),
    logSigma.map((row) => [...row]),
    nextActions.map((row) => [...row]),
    oldLogProb,
    advantage,
    opts?.refLogProb ?? null,
    opts?.clipLow ?? null,
    opts?.clipHigh ?? null,
    opts?.entropyCoef ?? null,
    opts?.klBeta ?? null,
    opts?.klKind ?? null,
    opts?.minLogSigma ?? null,
    opts?.maxLogSigma ?? null,
  );
}

export function fqlStep(input: FqlStepInput, opts?: FqlOptions): FqlStepResult {
  return native.rlFqlStep(
    {
      vPred: [...input.vPred],
      a0Noise: [...input.a0Noise],
      a1Data: [...input.a1Data],
      qPred: input.qPred,
      reward: input.reward,
      done: input.done,
      nextTargetQ: input.nextTargetQ,
      a1Step: [...input.a1Step],
      aFlowSg: [...input.aFlowSg],
      q1Step: input.q1Step,
      dQDa: [...input.dQDa],
    },
    opts?.gamma ?? null,
    opts?.alphaDistill ?? null,
    opts?.bcWeight ?? null,
    opts?.criticWeight ?? null,
    opts?.actorWeight ?? null,
  );
}

export class UniformReplayBuffer {
  readonly #inner: NativeUniformReplayBufferHandle;
  constructor(capacity: number, seed: bigint | number = 42n) {
    this.#inner = new native.NativeUniformReplayBuffer(capacity, BigInt(seed));
  }
  get capacity(): number {
    return this.#inner.capacity;
  }
  get length(): number {
    return this.#inner.length;
  }
  push(
    obs: F32Input,
    action: F32Input,
    reward: number,
    nextObs: F32Input,
    opts?: { terminated?: boolean; truncated?: boolean; logProb?: number; value?: number },
  ): void {
    this.#inner.push(
      toF32(obs),
      toF32(action),
      reward,
      toF32(nextObs),
      opts?.terminated ?? null,
      opts?.truncated ?? null,
      opts?.logProb ?? null,
      opts?.value ?? null,
    );
  }
  sample(batchSize: number): ReplayBatchObj {
    return this.#inner.sample(batchSize);
  }
}

export class PrioritizedReplayBuffer {
  readonly #inner: NativePrioritizedReplayBufferHandle;
  constructor(
    capacity: number,
    opts?: { alpha?: number; beta?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativePrioritizedReplayBuffer(
      capacity,
      opts?.alpha ?? null,
      opts?.beta ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  get capacity(): number {
    return this.#inner.capacity;
  }
  get length(): number {
    return this.#inner.length;
  }
  setBeta(beta: number): void {
    this.#inner.setBeta(beta);
  }
  push(
    obs: F32Input,
    action: F32Input,
    reward: number,
    nextObs: F32Input,
    opts?: { terminated?: boolean; truncated?: boolean; logProb?: number; value?: number },
  ): void {
    this.#inner.push(
      toF32(obs),
      toF32(action),
      reward,
      toF32(nextObs),
      opts?.terminated ?? null,
      opts?.truncated ?? null,
      opts?.logProb ?? null,
      opts?.value ?? null,
    );
  }
  sample(batchSize: number): ReplayBatchObj {
    return this.#inner.sample(batchSize);
  }
  updatePriorities(indices: readonly number[], tdErrors: F32Input): void {
    this.#inner.updatePriorities([...indices], toF32(tdErrors));
  }
}

export * from "./rl_trainers.js";
