import type {
  ChannelEqualizationInfo,
  NativeActivationDistributionProbeHandle,
  NativeAdamWHandle,
  NativeCameraIntrinsicsHandle,
  NativeDrafterHandle,
  NativeDualTensorHandle,
  NativeGraphBatchHandle,
  NativeKvCacheHandle,
  NativeLinearTrainOutputHandle,
  NativeLlamaForCausalLmHandle,
  NativeQuantSensitivityForensicsHandle,
  NativeTapeHandle,
  NativeTensorHandle,
  NativeTrackedTensorHandle,
  NativeTwoInputStepHandle,
  NativeUnaryLayerHandle,
  QuantRecommendationInfo,
  StftResult,
} from "./native.js";

// ============================================================================
// Wave B DTOs — synop-autograd
// ============================================================================

export interface OptimizerStateTensorEntry {
  key: string;
  shape: number[];
  values: Float32Array;
}

export interface LbfgsEvalResult {
  loss: number;
  grad: number[];
}

export interface LbfgsStepResult {
  x: number[];
  loss: number;
  gradNorm: number;
}

export interface AutogradRuntimeCatalog {
  exportedSymbolCount: number;
  optimizerCount: number;
  schedulerCount: number;
  maxForwardDualNesting: number;
  forwardDualGuardBytes: number;
  diffLevelIdBytes: number;
  optimizers: string[];
  schedulers: string[];
}

// ============================================================================
// Wave B Handles — synop-autograd
// ============================================================================

export interface NativeLifStepResultHandle {
  spikes(): NativeTrackedTensorHandle;
  vNext(): NativeTrackedTensorHandle;
}

export interface NativeParamGroupHandle {
  readonly paramIndices: number[];
  readonly lr: number;
  readonly weightDecay: number;
}

export interface NativeOptimizerStateDictHandle {
  readonly optimizerType: string;
  readonly stepCount: number;
  tensorKeys(): string[];
  tensorEntries(): OptimizerStateTensorEntry[];
  insertTensor(key: string, shape: number[], values: Float32Array): void;
}

export interface NativeAdamWCtorExt {
  withParamGroups(
    params: NativeTensorHandle[],
    paramGroups: NativeParamGroupHandle[],
    lr?: number | null,
    beta1?: number | null,
    beta2?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
    amsgrad?: boolean | null,
  ): NativeAdamWHandle;
}

export interface NativeLbfgsHandle {
  reset(): void;
  stepClosure(x: number[], evalFn: (cur: number[]) => LbfgsEvalResult): LbfgsStepResult;
}

export interface NativeGradScalerStepResultHandle {
  readonly applied: boolean;
  params(): NativeTensorHandle[];
}

export interface NativeLrSchedulerHandle {
  lrAt(step: number): number;
}

export interface NativeForwardDualGuardHandle {
  readonly maxDepth: number;
}

export interface NativeForwardDualGuardCtor {
  new (): NativeForwardDualGuardHandle;
  maxNestingDepth(): number;
  currentLevel(): number | null;
  verifyNestedEnter(depth?: number | null): number;
}

export interface NativeJvpResultHandle {
  primal(): NativeTensorHandle;
  tangent(): NativeTensorHandle;
}

export interface NativePinnDerivativesHandle {
  u(): NativeTensorHandle;
  d1(): NativeTensorHandle;
  d2(): NativeTensorHandle;
}

export interface NativeFixedPointResultHandle {
  readonly iterations: number;
  readonly residual: number;
  zStar(): NativeTensorHandle;
}

export interface NativeImplicitVjpResultHandle {
  readonly gmresIters: number;
  readonly residual: number;
  gradTheta(): NativeTensorHandle;
}

export interface NativeImplicitIftSolverHandle {
  solveFixedPoint(
    z0: NativeTensorHandle,
    gFn: (z: NativeTensorHandle) => NativeTensorHandle,
  ): NativeFixedPointResultHandle;
  implicitVjpLinear(
    zStar: NativeTensorHandle,
    dlDz: NativeTensorHandle,
    jacobianZT: NativeTensorHandle,
    jacobianThetaT: NativeTensorHandle,
  ): NativeImplicitVjpResultHandle;
}

export interface NativeOdeAdjointResultHandle {
  z0Reconstructed(): NativeTensorHandle;
  gradZ0(): NativeTensorHandle;
  gradTheta(): NativeTensorHandle;
}

export interface NativeNeuralOdeAdjointHandle {
  readonly numSteps: number;
  integrateRk4(
    z0: NativeTensorHandle,
    t0: number,
    t1: number,
    fFn: (z: NativeTensorHandle, t: number) => NativeTensorHandle,
  ): NativeTensorHandle;
  backwardAdjoint(
    z1: NativeTensorHandle,
    dlDz1: NativeTensorHandle,
    thetaShape: number[],
    t0: number,
    t1: number,
    fFn: (z: NativeTensorHandle, t: number) => NativeTensorHandle,
    vjpZFn: (z: NativeTensorHandle, az: NativeTensorHandle, t: number) => NativeTensorHandle,
    vjpThetaFn: (z: NativeTensorHandle, az: NativeTensorHandle, t: number) => NativeTensorHandle,
  ): NativeOdeAdjointResultHandle;
}

// ============================================================================
// Wave B DTOs & Handles — synop-nn
// ============================================================================

export interface MaskedDiffusionElboResult {
  loss: number;
  maskedCount: number;
}

export interface MtpTrainingLossResult {
  totalLoss: number;
  depthLosses: Float32Array;
}

export interface IzhikevichInitState {
  v: Float32Array;
  u: Float32Array;
}

export interface DynamicChunkRouteResult {
  probs: Float32Array;
  boundaries: boolean[];
}

export interface MoeRoutingPlanInfo {
  numTokens: number;
  topK: number;
  packedSrcTokens: number[];
  packedWeights: Float32Array;
  groupEnds: number[];
  expertLoads: number[];
  loadCv: number;
  totalRoutedAssignments: number;
  droppedAssignments: number;
  totalBalanceLoss: number;
}

export interface DatasetSample {
  features: Float32Array;
  targets: Float32Array;
}

export interface DataLoaderBatchInfo {
  batchIdx: number;
  batchSize: number;
  features: Float32Array;
  targets: Float32Array;
}

export interface NnEnumCatalog {
  exportedSymbolCount: number;
  execModes: string[];
  drafterKinds: string[];
  sparseAttentionVariants: string[];
  tokenDropPolicies: string[];
  ports: string[];
}

export interface NativeRmsNormHandle extends NativeUnaryLayerHandle {
  readonly eps: number;
  weight(): NativeTensorHandle;
  forwardTrain(tape: NativeTapeHandle, x: NativeTrackedTensorHandle): NativeLinearTrainOutputHandle;
}

export interface NativeLlamaForCausalLmCtorExt {
  fromConfig(cfg: NativeLlamaConfigHandle, seed?: bigint | null): NativeLlamaForCausalLmHandle;
}

export interface NativeMtpModuleChainHandle extends NativeDrafterHandle {
  computeMtpTrainingLoss(hSeq: NativeTensorHandle, tokenIds: number[][]): MtpTrainingLossResult;
}

export interface NativePlifSequenceResultHandle {
  spikes(): NativeTensorHandle[];
  finalV(): NativeTensorHandle;
}

export interface NativePlifNeuronHandle extends NativeTwoInputStepHandle {
  effectiveBetas(): Float32Array;
  forwardSequence(inputs: NativeTensorHandle[]): NativePlifSequenceResultHandle;
}

export interface NativeBitPackedEventsResultHandle {
  readonly activeEvents: number;
  readonly density: number;
  output(): NativeTensorHandle;
}

export interface NativeBitPackedSpikeLinearHandle extends NativeUnaryLayerHandle {
  forwardEvents(spikes: NativeTensorHandle): NativeBitPackedEventsResultHandle;
}

export interface NativeRunningNormStatsHandle {
  runningMean(): NativeTensorHandle;
  runningVar(): NativeTensorHandle;
}

export interface NativeLlamaConfigHandle {
  readonly vocabSize: number;
  readonly dModel: number;
  readonly nLayers: number;
  readonly nHeads: number;
  readonly nKvHeads: number;
  readonly dFf: number;
  readonly ropeTheta: number;
  readonly rmsEps: number;
}

export interface NativeLlamaBlockHandle {
  forward(x: NativeTensorHandle): NativeTensorHandle;
  numParams(): number;
}

export interface NativeQuantizedLinearQ40Ctor {
  fromF32Weights(
    weights: Float32Array,
    outFeatures: number,
    inFeatures: number,
  ): NativeUnaryLayerHandle;
}

export interface NativeQuantizedLlamaForCausalLmHandle {
  forward(tokens: NativeTensorHandle): NativeTensorHandle;
  prefill(prompt: NativeTensorHandle, cache: NativeKvCacheHandle): NativeTensorHandle;
  decodeStep(nextTokenIds: NativeTensorHandle, cache: NativeKvCacheHandle): NativeTensorHandle;
}

export interface NativeQuantizedLlamaForCausalLmCtor {
  loadGgufMmap(path: string): NativeQuantizedLlamaForCausalLmHandle;
}

export interface NativeHNetForwardResultHandle {
  readonly boundaryProbs: Float32Array;
  output(): NativeTensorHandle;
}

export interface NativeHNetBlockHandle {
  forward(hidden: NativeTensorHandle): NativeHNetForwardResultHandle;
}

export interface NativeHNetRaggedBackboneHandle {
  forwardRagged(packed: NativeTensorHandle, cuSeqlens: number[]): NativeTensorHandle;
}

export interface NativeDynamicChunkRouterHandle {
  route(h: NativeTensorHandle): DynamicChunkRouteResult;
}

export interface NativeTttLinearBlockHandle {
  forward(x: NativeTensorHandle): NativeTensorHandle[];
}

export interface NativeEquivariantTpLayerHandle {
  forward(x: NativeTensorHandle, coords: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeVoxelRulebookHandle {
  readonly nActive: number;
  readonly totalRules: number;
}

export interface NativeVoxelRulebookCtor {
  build(coords: number[][], kernelSize: number[]): NativeVoxelRulebookHandle;
}

export interface NativeSubmanifoldSparseConv3DHandle {
  forward(feats: NativeTensorHandle, rulebook: NativeVoxelRulebookHandle): NativeTensorHandle;
}

export interface NativeGruCellHandle {
  readonly hiddenSize: number;
  unrollTrain(
    tape: NativeTapeHandle,
    xs: NativeTrackedTensorHandle[],
    h0: NativeTrackedTensorHandle,
  ): NativeLinearTrainOutputHandle;
}

export interface NativeLstmTrainOutputHandle {
  hn(): NativeTrackedTensorHandle;
  cn(): NativeTrackedTensorHandle;
  leaves(): NativeTrackedTensorHandle[];
}

export interface NativeLstmCellHandle {
  readonly hiddenSize: number;
  unrollTrain(
    tape: NativeTapeHandle,
    xs: NativeTrackedTensorHandle[],
    h0: NativeTrackedTensorHandle,
    c0: NativeTrackedTensorHandle,
  ): NativeLstmTrainOutputHandle;
}

export interface NativeStandardResidualHandle {
  readonly connectionName: string;
  applyStep(x: NativeTensorHandle, sublayerOut: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeHyperConnectionHandle {
  readonly connectionName: string;
  readonly numBranches: number;
  applyStep(x: NativeTensorHandle, sublayerOut: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeGatedResidualConnectionHandle {
  readonly connectionName: string;
  readonly numBranches: number;
  applyStep(x: NativeTensorHandle, sublayerOut: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeAttentionResidualResultHandle {
  readonly weights: Float32Array;
  output(): NativeTensorHandle;
}

export interface NativeAttentionResidualConnectionHandle {
  readonly connectionName: string;
  attendOverDepth(candidates: NativeTensorHandle[]): NativeAttentionResidualResultHandle;
}

export interface NativeAttentionResidualConnectionCtor {
  fullAttnRes(dModel: number, seed?: bigint | null): NativeAttentionResidualConnectionHandle;
  blockAttnRes(dModel: number, seed?: bigint | null): NativeAttentionResidualConnectionHandle;
}

export interface NativePortCrossFusionBlockHandle {
  forward(hidden: NativeTensorHandle, cond: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeLutTokenCanonicalizerHandle {
  readonly uniqueCanonicalCount: number;
  canonicalizeIds(rawIds: number[]): number[];
}

export interface NativeLutTokenCanonicalizerCtor {
  fromVocabSurfaces(surfaces: string[]): NativeLutTokenCanonicalizerHandle;
  identity(vocabSize: number): NativeLutTokenCanonicalizerHandle;
}

export interface NativeMultiHeadNgramHasherHandle {
  readonly numTotalHeads: number;
  readonly totalEntries: number;
  hashSequence(canonicalIds: number[]): number[];
}

export interface NativeMoeLayerTrainOutputHandle {
  output(): NativeTrackedTensorHandle;
  probs(): NativeTrackedTensorHandle;
  leaves(): NativeTrackedTensorHandle[];
}

export interface NativeMoeLayerHandle {
  forwardTrain(tape: NativeTapeHandle, x: NativeTrackedTensorHandle): NativeMoeLayerTrainOutputHandle;
}

export interface NativeLatentBottleneckProjectorHandle {
  readonly compressionRatio: number;
  compress(x: NativeTensorHandle): NativeTensorHandle;
  expand(z: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeAuxLossFreeBiasStateHandle {
  readonly biases: Float32Array;
  updateFromLoads(expertLoads: number[]): void;
}

export interface NativeUniversalMoeRouterHandle {
  route(x: NativeTensorHandle, batchSize?: number | null): MoeRoutingPlanInfo;
}

export interface NativeKeyCompressorHandle {
  readonly compressionRatio: number;
  compressKeys(keys: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeLoopedForwardResultHandle {
  readonly loopsExecuted: number;
  output(): NativeTensorHandle;
}

export interface NativeLoopedTransformerBlockHandle {
  forward(x: NativeTensorHandle, overrideMaxLoops?: number | null): NativeLoopedForwardResultHandle;
}

export interface NativeHybridSequenceBlockHandle {
  readonly mixerKind: string;
  forward(x: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeMtpDepthHeadHandle {
  step(hPrev: NativeTensorHandle, tokEmb: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeHardwareAwareConfidenceSchedulerHandle {
  shouldStopDrafting(stepConfidences: Float32Array): boolean;
  chooseVerifyLength(stepConfidences: Float32Array): number;
}

export interface NativeNoiseInjectionConfigHandle {
  readonly noiseOffset: number;
  readonly inputPerturbation: number;
}

export interface NativeFlowChurnConfigHandle {
  readonly sChurn: number;
  readonly sTmin: number;
  readonly sTmax: number;
  readonly sNoise: number;
}

export interface NativeDiffusionStepOptionsHandle {
  readonly predictionType: string;
  readonly varianceType: string;
  readonly numInferenceSteps: number;
}

export interface NativeTensorDatasetHandle {
  readonly len: number;
  readonly isEmpty: boolean;
  get(index: number): DatasetSample;
}

export interface NativeDataLoaderHandle {
  collectEpoch(epoch?: number | null, startBatchIdx?: number | null): DataLoaderBatchInfo[];
}

// ============================================================================
// Wave B DTOs & Handles — synop-vision
// ============================================================================

export interface VisionLayerCatalog {
  exportedSymbolCount: number;
  blocks: string[];
  reexportedNnLayers: string[];
  padModes: string[];
  gridPaddingModes: string[];
}

export interface NativeMixupCutmixResultHandle {
  readonly lam: number;
  images(): NativeTensorHandle;
  labels(): NativeTensorHandle;
}

export interface NativeVisionTransformsCtor {
  horizontalFlipNchw(x: NativeTensorHandle): NativeTensorHandle;
  verticalFlipNchw(x: NativeTensorHandle): NativeTensorHandle;
  randomHorizontalFlipNchw(
    x: NativeTensorHandle,
    p?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  randomHorizontalFlip(
    x: NativeTensorHandle,
    p?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  randomVerticalFlipNchw(
    x: NativeTensorHandle,
    p?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  randomVerticalFlip(
    x: NativeTensorHandle,
    p?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  padNchw(
    x: NativeTensorHandle,
    padTop: number,
    padBottom: number,
    padLeft: number,
    padRight: number,
    mode?: string | null,
    fill?: number | null,
  ): NativeTensorHandle;
  centerCropNchw(x: NativeTensorHandle, outH: number, outW: number): NativeTensorHandle;
  randomCropNchw(
    x: NativeTensorHandle,
    outH: number,
    outW: number,
    seed?: bigint | null,
  ): NativeTensorHandle;
  randomResizedCropNchw(
    x: NativeTensorHandle,
    outH: number,
    outW: number,
    scaleMin?: number | null,
    scaleMax?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  colorJitterNchw(
    x: NativeTensorHandle,
    brightness?: number | null,
    contrast?: number | null,
    saturation?: number | null,
    hue?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  randomErasingNchw(
    x: NativeTensorHandle,
    p?: number | null,
    scaleMin?: number | null,
    scaleMax?: number | null,
    value?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  normalizeImageNchw(
    x: NativeTensorHandle,
    mean: Float32Array,
    std: Float32Array,
  ): NativeTensorHandle;
  mixupCutmixBatch(
    images: NativeTensorHandle,
    labels: number[],
    numClasses: number,
    useCutmix?: boolean | null,
    seed?: bigint | null,
  ): NativeMixupCutmixResultHandle;
  mixupNchw(
    images: NativeTensorHandle,
    labels: number[],
    numClasses: number,
    seed?: bigint | null,
  ): NativeMixupCutmixResultHandle;
  cutmixNchw(
    images: NativeTensorHandle,
    labels: number[],
    numClasses: number,
    seed?: bigint | null,
  ): NativeMixupCutmixResultHandle;
}

export interface NativeLayerScale2DHandle {
  forwardNchw(x: NativeTensorHandle): NativeTensorHandle;
  forwardLastDim(x: NativeTensorHandle): NativeTensorHandle;
}

// ============================================================================
// Wave B DTOs & Handles — synop-audio
// ============================================================================

export interface TimeStretchResult {
  numFrames: number;
  real: Float64Array;
  imag: Float64Array;
}

export interface AudioRuntimeCatalog {
  exportedSymbolCount: number;
  frontends: string[];
  models: string[];
  windowKinds: string[];
  melScales: string[];
  dbScales: string[];
  stftPadModes: string[];
}

export interface NativeRnntLossResultHandle {
  readonly loss: number;
  grad(): NativeTensorHandle;
}

export interface NativeLogMelFrontendHandle {
  extract(pcm: Float32Array): NativeTensorHandle;
}

export interface NativeLogMelFrontendCtor {
  new (
    sampleRate?: number | null,
    nFft?: number | null,
    hopLength?: number | null,
    nMels?: number | null,
    eps?: number | null,
  ): NativeLogMelFrontendHandle;
  whisperDefault(): NativeLogMelFrontendHandle;
}

export interface NativeMfccFrontendHandle {
  readonly outDim: number;
  extract(waveform: Float32Array): NativeTensorHandle;
}

export interface NativeMfccFrontendCtor {
  speech16K(): NativeMfccFrontendHandle;
}

export interface NativeSpecAugmentTransformHandle {
  apply(spec: NativeTensorHandle, seed?: bigint | null): NativeTensorHandle;
}

export interface NativeGriffinLimVocoderHandle {
  synthesize(magnitude: Float32Array, nFrames: number, seed?: bigint | null): Float32Array;
}

export interface NativeSincResamplerHandle {
  resample(signal: Float32Array): Float32Array;
}

export interface NativeMuLawCodecHandle {
  encode(signal: Float32Array): number[];
  decode(codes: number[]): Float32Array;
}

export interface NativeCmvnTransformHandle {
  apply(feats: NativeTensorHandle): NativeTensorHandle;
}

export interface NativePitchShiftTransformHandle {
  shift(waveform: Float32Array, nSteps: number): Float32Array;
}

export interface NativeTimeStretchTransformHandle {
  stretch(
    real: Float64Array,
    imag: Float64Array,
    nFrames: number,
    nBins: number,
    rate: number,
  ): TimeStretchResult;
}

// ============================================================================
// Wave B DTOs & Handles — synop-3d
// ============================================================================

export interface GaussianSplatBwdFlatResult {
  dMeans2D: Float32Array;
  dConics: Float32Array;
  dColors: Float32Array;
  dOpacities: Float32Array;
}

export interface NerfVolumeRenderFwdFlatResult {
  rgb: Float32Array;
  depth: Float32Array;
  acc: Float32Array;
  weights: Float32Array;
}

export interface NerfVolumeRenderBwdResult {
  dSigmas: Float32Array;
  dRgbs: Float32Array;
}

export interface NerfQueryPointsResult {
  sigmas: Float32Array;
  rgbs: Float32Array;
}

export interface NativeProjectedSplatSetHandle {
  readonly count: number;
  readonly indices: number[];
  readonly means2D: Float32Array;
  readonly conics: Float32Array;
  readonly colors: Float32Array;
  readonly opacities: Float32Array;
  readonly depths: Float32Array;
}

// ============================================================================
// Wave B DTOs & Handles — synop-inspect
// ============================================================================

export interface LayerQuantMetricsInfo {
  pathId: number;
  sqnrDb: number;
  maxAbsErr: number;
  signalEnergy: number;
  noiseEnergy: number;
  sampleCount: bigint;
}

export interface HwTelemetrySampleInfo {
  timestampNs: bigint;
  allocatedBytes: bigint;
  peakBytes: bigint;
  kernelLaunches: bigint;
  elapsedUs: bigint;
}

export interface ProbeStreamRecordInfo {
  seq: bigint;
  stepIndex: bigint;
  pathId: number;
  sinkTag: bigint;
  pointKind: string;
  mean: number;
  std: number;
  l2Norm: number;
  minVal: number;
  maxVal: number;
  nonFiniteCount: bigint;
  payloadBytes: number;
}

export interface PluginSummaryInfo {
  name: string;
  description: string;
}

export interface InspectRuntimeCatalog {
  exportedSymbolCount: number;
  gradTapBytes: number;
  probeWeaveDirectiveBytes: number;
  stepBoundaryMarkerBytes: number;
  hwTelemetrySampleBytes: number;
  paramGeometryConfigBytes: number;
  pointKinds: string[];
  severityLevels: string[];
  gradSyncStages: string[];
}

export interface NativeProbeWeaveDirectiveHandle {
  readonly targetPathId: number;
  readonly fieldMask: bigint;
  readonly sinkTag: bigint;
  readonly sampleEveryN: number;
  readonly directiveId: number;
  readonly flags: number;
  readonly pointKind: string;
}

export interface NativePluginRegistryHandle {
  summaries(): PluginSummaryInfo[];
}

export interface NativeGradTapHandle {
  readonly gradPathId: number;
  readonly fieldMask: bigint;
  readonly sinkTag: bigint;
  readonly irAnchorNode: number;
  readonly directiveId: number;
  readonly captureTier: number;
  readonly stage: string;
}

// ============================================================================
// NativeWaveBAddon — ONLY newly added Layer 3 exports
// ============================================================================

export interface NativeWaveBAddon {
  // synop-autograd
  NativeParamGroup: new (
    paramIndices: number[],
    lr: number,
    weightDecay?: number | null,
  ) => NativeParamGroupHandle;
  NativeOptimizerStateDict: new (
    optimizerType: string,
    stepCount?: number | null,
  ) => NativeOptimizerStateDictHandle;
  NativeLbfgs: new (
    lr?: number | null,
    historySize?: number | null,
    maxLineSearch?: number | null,
    c1Armijo?: number | null,
    tolGrad?: number | null,
  ) => NativeLbfgsHandle;
  NativeCosineWarmupScheduler: new (
    baseLr: number,
    minLr: number,
    warmupSteps: number,
    totalSteps: number,
  ) => NativeLrSchedulerHandle;
  NativeStepLr: new (
    baseLr: number,
    stepSize: number,
    gamma: number,
  ) => NativeLrSchedulerHandle;
  NativeMultiStepLr: new (
    baseLr: number,
    milestones: number[],
    gamma: number,
  ) => NativeLrSchedulerHandle;
  NativeExponentialLr: new (baseLr: number, gamma: number) => NativeLrSchedulerHandle;
  NativeLinearLr: new (
    baseLr: number,
    startFactor?: number | null,
    endFactor?: number | null,
    totalIters?: number | null,
  ) => NativeLrSchedulerHandle;
  NativePolynomialLr: new (
    baseLr: number,
    endLr?: number | null,
    totalIters?: number | null,
    power?: number | null,
  ) => NativeLrSchedulerHandle;
  NativeOneCycleLr: new (
    maxLr: number,
    totalSteps: number,
    pctStart?: number | null,
    divFactor?: number | null,
    finalDivFactor?: number | null,
  ) => NativeLrSchedulerHandle;
  NativeCosineAnnealingWarmRestarts: new (
    baseLr: number,
    t0: number,
    tMult?: number | null,
    etaMin?: number | null,
  ) => NativeLrSchedulerHandle;
  NativeForwardDualGuard: NativeForwardDualGuardCtor;
  NativeImplicitIftSolver: new (
    maxFwdIters?: number | null,
    fwdTol?: number | null,
  ) => NativeImplicitIftSolverHandle;
  NativeNeuralOdeAdjoint: new (numSteps?: number | null) => NativeNeuralOdeAdjointHandle;
  autogradJvp(
    func: (d: NativeDualTensorHandle) => NativeDualTensorHandle,
    primal: NativeTensorHandle,
    tangent: NativeTensorHandle,
  ): NativeJvpResultHandle;
  autogradKthDirectionalDerivative(
    func: (d: NativeDualTensorHandle) => NativeDualTensorHandle,
    primal: NativeTensorHandle,
    direction: NativeTensorHandle,
    order?: number | null,
  ): NativeTensorHandle;
  autogradPinnPdeDerivatives(
    func: (d: NativeDualTensorHandle) => NativeDualTensorHandle,
    coords: NativeTensorHandle,
    direction: NativeTensorHandle,
  ): NativePinnDerivativesHandle;
  autogradHvp(
    gradFn: (d: NativeDualTensorHandle) => NativeDualTensorHandle,
    point: NativeTensorHandle,
    vector: NativeTensorHandle,
  ): NativeTensorHandle;
  autogradHvpQuadratic(
    hessianMatrix: NativeTensorHandle,
    point: NativeTensorHandle,
    vector: NativeTensorHandle,
  ): NativeTensorHandle;
  autogradRuntimeCatalog(): AutogradRuntimeCatalog;
  autogradClipAndVerifyGrads(grads: NativeTensorHandle[], maxNorm: number): number;

  // synop-nn
  nnJoinParamPath(prefix: string, name: string): string;
  nnEnumCatalog(): NnEnumCatalog;
  NativeBatchNorm1D: new (
    numFeatures: number,
    momentum?: number | null,
    eps?: number | null,
  ) => NativeUnaryLayerHandle;
  NativeBatchNorm2D: new (
    numFeatures: number,
    momentum?: number | null,
    eps?: number | null,
  ) => NativeUnaryLayerHandle;
  NativeInstanceNorm2D: new (
    numFeatures: number,
    eps?: number | null,
  ) => NativeUnaryLayerHandle;
  NativeRunningNormStats: new (numFeatures: number) => NativeRunningNormStatsHandle;
  NativeConv3D: new (
    inChannels: number,
    outChannels: number,
    kernelSize: number[],
    stride?: number[] | null,
    padding?: number[] | null,
    bias?: boolean | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeConvTranspose2D: new (
    inChannels: number,
    outChannels: number,
    kernelSize: number[],
    stride?: number[] | null,
    padding?: number[] | null,
    bias?: boolean | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeMaxPool2D: new (
    kernel: number[],
    stride?: number[] | null,
    padding?: number[] | null,
  ) => NativeUnaryLayerHandle;
  NativeAvgPool2D: new (
    kernel: number[],
    stride?: number[] | null,
    padding?: number[] | null,
  ) => NativeUnaryLayerHandle;
  NativeAdaptiveAvgPool2D: new (outHw: number[]) => NativeUnaryLayerHandle;
  NativeUpsample2D: new (
    outHw: number[],
    mode?: string | null,
    alignCorners?: boolean | null,
  ) => NativeUnaryLayerHandle;
  NativePixelShuffle: new (upscaleFactor: number) => NativeUnaryLayerHandle;
  NativePixelUnshuffle: new (downscaleFactor: number) => NativeUnaryLayerHandle;
  NativePad2D: new (pad: number[], mode?: string | null) => NativeUnaryLayerHandle;
  NativeDropout: new (p?: number | null) => NativeUnaryLayerHandle;
  NativeDropout2D: new (p?: number | null) => NativeUnaryLayerHandle;
  NativeDropPath: new (dropProb?: number | null) => NativeUnaryLayerHandle;
  NativePReLu: new (
    numParameters?: number | null,
    init?: number | null,
  ) => NativeUnaryLayerHandle;
  NativeFlatten: new (startDim?: number | null) => NativeUnaryLayerHandle;
  NativeLlamaConfig: new (
    vocabSize: number,
    dModel: number,
    nLayers: number,
    nHeads: number,
    nKvHeads?: number | null,
    dFf?: number | null,
    ropeTheta?: number | null,
    rmsEps?: number | null,
  ) => NativeLlamaConfigHandle;
  NativeLlamaBlock: new (
    cfg: NativeLlamaConfigHandle,
    seed?: bigint | null,
  ) => NativeLlamaBlockHandle;
  NativeQuantizedLinearQ40: NativeQuantizedLinearQ40Ctor;
  NativeQuantizedLlamaForCausalLm: NativeQuantizedLlamaForCausalLmCtor;
  NativeHNetBlock: new (
    dByte: number,
    dMain: number,
    nMainHeads: number,
    nMainKvHeads?: number | null,
    dFfByte?: number | null,
    dFfMain?: number | null,
    boundaryThreshold?: number | null,
    seed?: bigint | null,
  ) => NativeHNetBlockHandle;
  NativeHNetRaggedBackbone: new (
    dMain: number,
    nHeads?: number | null,
    nKvHeads?: number | null,
    dFf?: number | null,
    normEps?: number | null,
    seed?: bigint | null,
  ) => NativeHNetRaggedBackboneHandle;
  NativeDynamicChunkRouter: new (
    dByte: number,
    threshold?: number | null,
    seed?: bigint | null,
  ) => NativeDynamicChunkRouterHandle;
  NativeFno2DBlock: new (
    channels: number,
    gridH: number,
    gridW: number,
    modesH: number,
    modesW: number,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeTttLinearBlock: new (
    hiddenSize: number,
    miniBatchSize?: number | null,
    baseLr?: number | null,
    seed?: bigint | null,
  ) => NativeTttLinearBlockHandle;
  NativeDeformConv2D: new (
    inChannels: number,
    outChannels: number,
    kernelSize?: number[] | null,
    stride?: number[] | null,
    padding?: number[] | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeSpectralConv1D: new (
    inChannels: number,
    outChannels: number,
    modes: number,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeSpectralConv2D: new (
    cIn: number,
    cOut: number,
    modesH: number,
    modesW: number,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeEquivariantTpLayer: new (
    inChannels: number,
    outChannels: number,
    seed?: bigint | null,
  ) => NativeEquivariantTpLayerHandle;
  NativeVoxelRulebook: NativeVoxelRulebookCtor;
  NativeSubmanifoldSparseConv3D: new (
    inChannels: number,
    outChannels: number,
    kernelSize?: number[] | null,
    withBias?: boolean | null,
    seed?: bigint | null,
  ) => NativeSubmanifoldSparseConv3DHandle;
  NativeGruCell: new (
    inputSize: number,
    hiddenSize: number,
    seed?: bigint | null,
  ) => NativeGruCellHandle;
  NativeLstmCell: new (
    inputSize: number,
    hiddenSize: number,
    seed?: bigint | null,
  ) => NativeLstmCellHandle;
  NativeStandardResidual: new () => NativeStandardResidualHandle;
  NativeHyperConnection: new (
    numBranches?: number | null,
    seed?: bigint | null,
  ) => NativeHyperConnectionHandle;
  NativeGatedResidualConnection: new (
    dModel: number,
    numBranches?: number | null,
    seed?: bigint | null,
  ) => NativeGatedResidualConnectionHandle;
  NativeAttentionResidualConnection: NativeAttentionResidualConnectionCtor;
  NativeResidualBlock: new (dim: number, seed?: bigint | null) => NativeUnaryLayerHandle;
  NativeUnaryPortAdapter: new (
    inFeatures: number,
    outFeatures: number,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativePortCrossFusionBlock: new (
    dHidden: number,
    dCond: number,
    dOut: number,
    seed?: bigint | null,
  ) => NativePortCrossFusionBlockHandle;
  NativeLutTokenCanonicalizer: NativeLutTokenCanonicalizerCtor;
  NativeMultiHeadNgramHasher: new (
    ngramOrders?: number[] | null,
    headsPerOrder?: number | null,
    baseBuckets?: number | null,
  ) => NativeMultiHeadNgramHasherHandle;
  NativeAelifSpikingBlock: new (
    hiddenDim: number,
    timeSteps?: number | null,
    preset?: string | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeMpnnEdgeConv: new (
    nodeDim: number,
    edgeDim: number,
    outDim: number,
    seed?: bigint | null,
  ) => { forward(x: NativeTensorHandle, graph: NativeGraphBatchHandle): NativeTensorHandle };
  NativeRGcnConv: new (
    inDim: number,
    outDim: number,
    numRelations: number,
    numBases?: number | null,
    seed?: bigint | null,
  ) => { forward(x: NativeTensorHandle, graph: NativeGraphBatchHandle): NativeTensorHandle };
  NativeGlobalGraphPool: new (op?: string | null) => {
    forward(nodeFeatures: NativeTensorHandle, graph: NativeGraphBatchHandle): NativeTensorHandle;
  };
  NativeMoeLayer: new (
    dModel: number,
    dFf: number,
    numExperts: number,
    seed?: bigint | null,
  ) => NativeMoeLayerHandle;
  NativeSwiGluExpert: new (
    dIo: number,
    dFfn: number,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeSharedExpertBranch: new (
    numShared: number,
    dModel: number,
    dFfnShared: number,
    withSigmoidGate?: boolean | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeLatentBottleneckProjector: new (
    dModel: number,
    dLatent: number,
    useLatentNorm?: boolean | null,
    seed?: bigint | null,
  ) => NativeLatentBottleneckProjectorHandle;
  NativeAuxLossFreeBiasState: new (
    numExperts: number,
    updateRateGamma?: number | null,
    biasClamp?: number | null,
  ) => NativeAuxLossFreeBiasStateHandle;
  NativeUniversalMoeRouter: new (
    dModel: number,
    numExperts: number,
    topK?: number | null,
    affinity?: string | null,
    normTopkProb?: boolean | null,
    routedScalingFactor?: number | null,
    biasGamma?: number | null,
    seed?: bigint | null,
  ) => NativeUniversalMoeRouterHandle;
  NativeAvgPoolCompressor: new (window: number) => NativeKeyCompressorHandle;
  NativeSoftmaxPoolCompressor: new (
    window: number,
    dIdx: number,
    seed?: bigint | null,
  ) => NativeKeyCompressorHandle;
  NativeFpsL2KMeansCompressor: new (
    blockTokens: number,
    centroidsPerBlock: number,
    iters?: number | null,
  ) => NativeKeyCompressorHandle;
  NativeHeavyKvCompressor: new (
    window: number,
    residualBlend?: number | null,
  ) => NativeKeyCompressorHandle;
  NativeLoopedTransformerBlock: new (
    dModel: number,
    dFf: number,
    numHeads?: number | null,
    maxLoops?: number | null,
    minLoops?: number | null,
    haltingThreshold?: number | null,
    injectionMode?: string | null,
    seed?: bigint | null,
  ) => NativeLoopedTransformerBlockHandle;
  NativeHybridSequenceBlock: new (
    dModel: number,
    nHeads?: number | null,
    dFf?: number | null,
    variant?: string | null,
    normEps?: number | null,
    seed?: bigint | null,
  ) => NativeHybridSequenceBlockHandle;
  NativeMtpDepthHead: new (dModel: number, seed?: bigint | null) => NativeMtpDepthHeadHandle;
  NativeHardwareAwareConfidenceScheduler: new (
    minLen?: number | null,
    maxLen?: number | null,
    survivalStopThreshold?: number | null,
  ) => NativeHardwareAwareConfidenceSchedulerHandle;
  NativeNoiseInjectionConfig: new (
    noiseOffset?: number | null,
    inputPerturbation?: number | null,
  ) => NativeNoiseInjectionConfigHandle;
  NativeFlowChurnConfig: new (
    sChurn?: number | null,
    sTmin?: number | null,
    sTmax?: number | null,
    sNoise?: number | null,
  ) => NativeFlowChurnConfigHandle;
  NativeDiffusionStepOptions: new (
    predictionType?: string | null,
    varianceType?: string | null,
    clipSample?: number | null,
    dynamicThresholdingRatio?: number | null,
    numInferenceSteps?: number | null,
  ) => NativeDiffusionStepOptionsHandle;
  NativeTensorDataset: new (
    features: Float32Array,
    targets: Float32Array,
    featDim: number,
    tgtDim: number,
  ) => NativeTensorDatasetHandle;
  NativeDataLoader: new (
    dataset: NativeTensorDatasetHandle,
    batchSize: number,
    sampler?: string | null,
    seed?: bigint | null,
    weights?: number[] | null,
    numSamples?: number | null,
    dropLast?: boolean | null,
    prefetchFactor?: number | null,
  ) => NativeDataLoaderHandle;

  // synop-vision
  visionBoxIouMatrixTensor(
    boxes1: NativeTensorHandle,
    boxes2: NativeTensorHandle,
  ): NativeTensorHandle;
  visionCyclicShift2DTensor(
    x: NativeTensorHandle,
    shiftH: number,
    shiftW: number,
  ): NativeTensorHandle;
  visionCyclicShift2DFlat(
    x: Float32Array,
    batch: number,
    height: number,
    width: number,
    channels: number,
    shiftH: number,
    shiftW: number,
  ): Float32Array;
  visionWindowPartition2DTensor(x: NativeTensorHandle, windowSize: number): NativeTensorHandle;
  visionWindowPartition2DFlat(
    x: Float32Array,
    batch: number,
    height: number,
    width: number,
    channels: number,
    windowSize: number,
  ): Float32Array;
  visionWindowReverse2DTensor(
    windows: NativeTensorHandle,
    batch: number,
    height: number,
    width: number,
    channels: number,
    windowSize: number,
  ): NativeTensorHandle;
  visionWindowReverse2DFlat(
    windows: Float32Array,
    batch: number,
    height: number,
    width: number,
    channels: number,
    windowSize: number,
  ): Float32Array;
  visionFlipNchwTensor(x: NativeTensorHandle, vertical?: boolean | null): NativeTensorHandle;
  visionNormalizeNchwTensor(
    x: NativeTensorHandle,
    mean: Float32Array,
    std: Float32Array,
  ): NativeTensorHandle;
  visionLayerCatalog(): VisionLayerCatalog;
  NativeVisionTransforms: NativeVisionTransformsCtor;
  NativeLayerScale2D: new (
    channels: number,
    initValue?: number | null,
  ) => NativeLayerScale2DHandle;
  NativeSqueezeExcite2D: new (
    channels: number,
    rdRatio?: number | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeMbConvBlock: new (
    inChannels: number,
    outChannels: number,
    expandRatio?: number | null,
    kernelSize?: number | null,
    stride?: number | null,
    seRatio?: number | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;

  // synop-audio
  audioStftEx(
    signal: Float32Array,
    nFft: number,
    hopLength: number,
    window?: string | null,
    center?: boolean | null,
    padMode?: string | null,
    normalized?: boolean | null,
  ): StftResult;
  audioIstftEx(
    real: Float64Array,
    imag: Float64Array,
    numFrames: number,
    nFft: number,
    hopLength: number,
    window?: string | null,
    center?: boolean | null,
    padMode?: string | null,
    normalized?: boolean | null,
    origLen?: number | null,
  ): Float32Array;
  audioStftBatch(
    signals: Float32Array,
    batch: number,
    sigLen: number,
    nFft: number,
    hopLength: number,
    window?: string | null,
    center?: boolean | null,
    padMode?: string | null,
    normalized?: boolean | null,
  ): StftResult;
  audioIstftBatch(
    real: Float64Array,
    imag: Float64Array,
    batch: number,
    nFrames: number,
    nFft: number,
    hopLength: number,
    window?: string | null,
    center?: boolean | null,
    padMode?: string | null,
    normalized?: boolean | null,
    origLen?: number | null,
  ): Float32Array;
  audioMelFilterbankMatrix(
    sampleRate: number,
    nFft: number,
    nMels: number,
    fMin?: number | null,
    fMax?: number | null,
  ): Float32Array;
  audioDctIiMatrix(nMfcc: number, nMels: number): Float32Array;
  audioPreemphasis(signal: Float32Array, coeff?: number | null): Float32Array;
  audioSpecAugment(
    spec: Float32Array,
    nFrames: number,
    nBins: number,
    freqMaskParam: number,
    numFreqMasks: number,
    timeMaskParam: number,
    numTimeMasks: number,
    maskValue?: number | null,
    seed?: bigint | null,
  ): Float32Array;
  audioSpecAugmentBatch(
    specs: Float32Array,
    batch: number,
    nFrames: number,
    nBins: number,
    freqMaskParam: number,
    numFreqMasks: number,
    timeMaskParam: number,
    numTimeMasks: number,
    maskValue?: number | null,
    seed?: bigint | null,
    timeWarpW?: number | null,
  ): Float32Array;
  audioCmvnNormalize(
    feats: Float32Array,
    batch: number,
    nFrames: number,
    featDim: number,
    normVar?: boolean | null,
    eps?: number | null,
  ): Float32Array;
  audioPitchShiftWaveform(
    signal: Float32Array,
    sampleRate: number,
    nSteps: number,
    nFft?: number | null,
    hopLength?: number | null,
  ): Float32Array;
  audioTimeStretchComplex(
    real: Float64Array,
    imag: Float64Array,
    nFrames: number,
    nBins: number,
    hopLength: number,
    rate: number,
  ): TimeStretchResult;
  audioRnntLossFwdBwd(
    logits: NativeTensorHandle,
    targets: number[],
    logitLens: number[],
    targetLens: number[],
    blankId?: number | null,
  ): NativeRnntLossResultHandle;
  audioRuntimeCatalog(): AudioRuntimeCatalog;
  NativeLogMelFrontend: NativeLogMelFrontendCtor;
  NativeMfccFrontend: NativeMfccFrontendCtor;
  NativeSpecAugmentTransform: new (
    freqMaskParam?: number | null,
    numFreqMasks?: number | null,
    timeMaskParam?: number | null,
    numTimeMasks?: number | null,
    maskValue?: number | null,
  ) => NativeSpecAugmentTransformHandle;
  NativeGriffinLimVocoder: new (
    nFft?: number | null,
    hopLength?: number | null,
    nIter?: number | null,
    momentum?: number | null,
  ) => NativeGriffinLimVocoderHandle;
  NativeSincResampler: new (origFreq: number, newFreq: number) => NativeSincResamplerHandle;
  NativeMuLawCodec: new (quantizationChannels?: number | null) => NativeMuLawCodecHandle;
  NativeCmvnTransform: new (
    normVar?: boolean | null,
    eps?: number | null,
  ) => NativeCmvnTransformHandle;
  NativePitchShiftTransform: new (
    sampleRate?: number | null,
    nFft?: number | null,
    hopLength?: number | null,
  ) => NativePitchShiftTransformHandle;
  NativeTimeStretchTransform: new (hopLength?: number | null) => NativeTimeStretchTransformHandle;

  // synop-3d
  threeDGaussian3DProjectSplats(
    means3d: Float32Array,
    logScales: Float32Array,
    quatsWxyz: Float32Array,
    shDc: Float32Array,
    opacityLogits: Float32Array,
    cam: NativeCameraIntrinsicsHandle,
  ): NativeProjectedSplatSetHandle;
  threeDGaussianSplatRasterizeBwdFlat(
    dImg: Float32Array,
    means2d: Float32Array,
    conics: Float32Array,
    colors: Float32Array,
    opacities: Float32Array,
    height: number,
    width: number,
    bgRgb?: number[] | null,
  ): GaussianSplatBwdFlatResult;
  threeDNerfVolumeRenderFwdFlat(
    sigmas: Float32Array,
    rgbs: Float32Array,
    deltas: Float32Array,
    zVals: Float32Array,
    nRays: number,
    nSamples: number,
    bgRgb?: number[] | null,
  ): NerfVolumeRenderFwdFlatResult;
  threeDNerfVolumeRenderBwd(
    dRgb: Float32Array,
    sigmas: Float32Array,
    rgbs: Float32Array,
    deltas: Float32Array,
    nRays: number,
    nSamples: number,
    bgRgb?: number[] | null,
  ): NerfVolumeRenderBwdResult;
  threeDNerfVolumeRenderBwdTensor(
    dRgb: NativeTensorHandle,
    sigmas: NativeTensorHandle,
    rgbs: NativeTensorHandle,
    deltas: NativeTensorHandle,
    nRays: number,
    nSamples: number,
    bgRgb?: number[] | null,
  ): NativeTensorHandle[];

  // synop-inspect
  inspectComputeChannelEqualization(
    probe: NativeActivationDistributionProbeHandle,
    pathId: number,
    weightTensor: NativeTensorHandle,
  ): ChannelEqualizationInfo;
  inspectRecommendPrecisionMap(
    forensics: NativeQuantSensitivityForensicsHandle,
    minSafeSqnrDb?: number | null,
    reportEpoch?: bigint | null,
  ): QuantRecommendationInfo;
  inspectRuntimeCatalog(): InspectRuntimeCatalog;
  NativeProbeWeaveDirective: new (
    targetPathId: number,
    pointKind?: string | null,
    fieldMask?: bigint | null,
    sinkTag?: bigint | null,
    sampleEveryN?: number | null,
    directiveId?: number | null,
    flags?: number | null,
  ) => NativeProbeWeaveDirectiveHandle;
  NativePluginRegistry: new () => NativePluginRegistryHandle;
  NativeGradTap: new (
    gradPathId: number,
    stage?: string | null,
    fieldMask?: bigint | null,
    sinkTag?: bigint | null,
    irAnchorNode?: number | null,
    directiveId?: number | null,
    captureTier?: number | null,
  ) => NativeGradTapHandle;
}

// ============================================================================
// Module Augmentations on Existing Layer 3 Handle Interfaces in ./native.js
// ============================================================================

declare module "./native.js" {
  interface SynopNativeAddon extends NativeWaveBAddon {}

  interface NativeTapeHandle {
    groupnorm(
      x: NativeTrackedTensorHandle,
      gamma: NativeTrackedTensorHandle,
      beta: NativeTrackedTensorHandle,
      numGroups: number,
      eps?: number | null,
    ): NativeTrackedTensorHandle;
    conv1D(
      x: NativeTrackedTensorHandle,
      w: NativeTrackedTensorHandle,
      bias?: NativeTrackedTensorHandle | null,
      stride?: number | null,
      padding?: number | null,
      dilation?: number | null,
      groups?: number | null,
    ): NativeTrackedTensorHandle;
    conv2D(
      x: NativeTrackedTensorHandle,
      w: NativeTrackedTensorHandle,
      bias?: NativeTrackedTensorHandle | null,
      stride?: number[] | null,
      padding?: number[] | null,
      dilation?: number[] | null,
      groups?: number | null,
    ): NativeTrackedTensorHandle;
    maxPool2D(
      x: NativeTrackedTensorHandle,
      kernel: number[],
      stride?: number[] | null,
      padding?: number[] | null,
    ): NativeTrackedTensorHandle;
    avgPool2D(
      x: NativeTrackedTensorHandle,
      kernel: number[],
      stride?: number[] | null,
      padding?: number[] | null,
    ): NativeTrackedTensorHandle;
    adaptiveAvgPool2D(x: NativeTrackedTensorHandle, outHw: number[]): NativeTrackedTensorHandle;
    lifStep(
      x: NativeTrackedTensorHandle,
      vPrev: NativeTrackedTensorHandle,
      beta?: number | null,
      threshold?: number | null,
      surrogateAlpha?: number | null,
    ): NativeLifStepResultHandle;
    ssmScan(
      x: NativeTrackedTensorHandle,
      a: NativeTrackedTensorHandle,
      bIn: NativeTrackedTensorHandle,
      cOut: NativeTrackedTensorHandle,
    ): NativeTrackedTensorHandle;
    abs(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
    neg(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
    sin(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
    cos(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
    powScalar(x: NativeTrackedTensorHandle, p: number): NativeTrackedTensorHandle;
    clamp(x: NativeTrackedTensorHandle, lo: number, hi: number): NativeTrackedTensorHandle;
    crossEntropyLoss(logits: NativeTrackedTensorHandle, targets: NativeTensorHandle): TapeLossNode;
    nllLoss(
      logProbs: NativeTrackedTensorHandle,
      targets: NativeTensorHandle,
      ignoreIndex?: number | null,
      reduction?: string | null,
    ): TapeLossNode;
  }

  interface NativeStepOptimizerHandle {
    readonly lr: number;
    setLr(lr: number): void;
    stateDict(): NativeOptimizerStateDictHandle;
    loadStateDict(state: NativeOptimizerStateDictHandle): void;
  }

  interface NativeAdamWHandle {
    setGroupLr(groupIdx: number, lr: number): void;
  }

  interface NativeGradScalerHandle {
    stepAdamw(
      opt: NativeAdamWHandle,
      params: NativeTensorHandle[],
      grads: NativeTensorHandle[],
    ): NativeGradScalerStepResultHandle;
  }

  interface NativeDualTensorHandle {
    sub(rhs: NativeDualTensorHandle): NativeDualTensorHandle;
    div(rhs: NativeDualTensorHandle): NativeDualTensorHandle;
    matmul(rhs: NativeDualTensorHandle): NativeDualTensorHandle;
    scale(s: number): NativeDualTensorHandle;
    addScalar(c: number): NativeDualTensorHandle;
    recip(): NativeDualTensorHandle;
    log(): NativeDualTensorHandle;
    sqrt(): NativeDualTensorHandle;
    tanh(): NativeDualTensorHandle;
    sigmoid(): NativeDualTensorHandle;
    silu(): NativeDualTensorHandle;
    gelu(): NativeDualTensorHandle;
    relu(): NativeDualTensorHandle;
    softmaxLast(): NativeDualTensorHandle;
    sumAxis(dim: number, keepdim?: boolean | null): NativeDualTensorHandle;
    reshape(dims: number[]): NativeDualTensorHandle;
    transpose(dim0: number, dim1: number): NativeDualTensorHandle;
    sumAll(): NativeDualTensorHandle;
  }

  interface NativeRaonHelmertRadialProjectorHandle {
    readonly eta: number;
  }

  interface NativeSinkhornKnoppProjectorHandle {
    readonly methodName: string;
    readonly numBranches: number;
    readonly paramLen: number;
  }

  interface NativeUniversalAttentionCtor {
    bidirectional(
      dModel: number,
      nHeads: number,
      qkNorm?: boolean | null,
      seed?: bigint | null,
    ): NativeUnaryLayerHandle;
  }

  interface NativeNoiseFlowSchedulerHandle {
    sampleLogitNormalTimesteps(
      batch: number,
      mean?: number | null,
      std?: number | null,
      seed?: bigint | null,
      stepIdx?: bigint | null,
    ): Float32Array;
    sinusoidalTimestepEmbedding(
      timesteps: Float32Array,
      dim: number,
      maxPeriod?: number | null,
    ): NativeTensorHandle;
  }

  interface NativeDiscreteDiffusionSchedulerHandle {
    computeMaskedDiffusionElboLoss(
      logits: NativeTensorHandle,
      cleanIds: number[][],
      maskFlags: boolean[][],
      t: number,
    ): MaskedDiffusionElboResult;
  }

  interface NativeGraphBatchHandle {
    setEdgeAttr(edgeAttr: NativeTensorHandle): void;
    setEdgeType(edgeType: number[]): void;
  }

  interface NativeIzhikevichNeuronHandle {
    initState(n: number): IzhikevichInitState;
  }

  interface NativeVisionPipelineHandle {
    addRandomHorizontalFlip(p?: number | null): void;
    addRandomVerticalFlip(p?: number | null): void;
    addRandomCrop(outH: number, outW: number): void;
    addRandomResizedCrop(
      outH: number,
      outW: number,
      scaleMin?: number | null,
      scaleMax?: number | null,
    ): void;
    addColorJitter(
      brightness?: number | null,
      contrast?: number | null,
      saturation?: number | null,
      hue?: number | null,
    ): void;
    addRandomErasing(
      p?: number | null,
      scaleMin?: number | null,
      scaleMax?: number | null,
      value?: number | null,
    ): void;
  }

  interface NativeGaussianSplatRenderResultHandle {
    projectedSplats(): NativeProjectedSplatSetHandle;
  }

  interface NativeHashGridConfigHandle {
    readonly numLevels: number;
    readonly tableSize: number;
    readonly featDim: number;
  }

  interface NativeInstantNgpNerfModelHandle {
    queryPoints(coords: NativeTensorHandle): NerfQueryPointsResult;
  }

  interface NativeQuantSensitivityForensicsHandle {
    metricsFor(pathId: number, scheme: string): LayerQuantMetricsInfo | null;
  }

  interface NativeTelemetryCollectorHandle {
    snapshot(): HwTelemetrySampleInfo[];
  }

  interface NativeProbeSessionStreamHandle {
    readonly isClosed: boolean;
    readonly activeSignatureBits: bigint;
    readonly droppedCount: bigint;
    publishRecord(
      stepIndex: bigint,
      pathId: number,
      mean?: number | null,
      std?: number | null,
      l2Norm?: number | null,
      minVal?: number | null,
      maxVal?: number | null,
      nonFiniteCount?: bigint | null,
      pointKind?: string | null,
      sinkTag?: bigint | null,
      payloadBytes?: number | null,
    ): boolean;
    drainRecords(): ProbeStreamRecordInfo[];
  }

  interface NativeProbeSessionHandle {
    readonly sessionId: bigint;
    readonly activeSignatureBits: bigint;
  }

  interface NativeActiveSessionRegistryHandle {
    attachGlobalWithDirectives(
      signatureBits: bigint | null | undefined,
      directives: NativeProbeWeaveDirectiveHandle[],
      maxRecords?: number | null,
      maxBytes?: number | null,
    ): NativeProbeSessionHandle;
    pushStepBoundary(
      stepIndex: bigint,
      microBatchIdx?: bigint | null,
      epoch?: bigint | null,
      flags?: bigint | null,
    ): void;
    latestStepIndex(): bigint;
  }
}
