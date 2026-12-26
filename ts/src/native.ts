import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { NativeWaveAAddon } from "./native_wave_a.js";
import type { NativeWaveBAddon } from "./native_wave_b.js";
import type { NativeWaveCAddon } from "./native_wave_c.js";
import type { NativeRlTrainersAddon } from "./native_rl_trainers.js";

export interface GrpoLossResult {
  totalLoss: number;
  policyLoss: number;
  klLoss: number;
  clipFraction: number;
  approxKl: number;
}

export interface DTypeInfo {
  canonicalName: string;
  category: string;
  bitWidth: number;
  byteSize: number;
  isFloating: boolean;
  isInteger: boolean;
  isComplex: boolean;
  isSigned: boolean;
  isFp8: boolean;
}

export interface FloatSpecInfo {
  name: string;
  expBits: number;
  mantissaBits: number;
  bias: number;
  totalBits: number;
  isSubByte: boolean;
  hasInf: boolean;
  hasNan: boolean;
  supportsSubnormal: boolean;
  isSigned: boolean;
  minExponent: number;
  maxExponent: number;
}

export interface QuantBlockSpecInfo {
  scheme: string;
  blockElements: number;
  dataBlockBytes: number;
  alignmentBytes: number;
  scaleGranularity: string;
  scaleStorage: string;
}

export interface QuantizedBlockResult {
  data: Buffer;
  scales: Float32Array;
}

export interface QuantSliceVerdict {
  kind: string;
  startBlock: number;
  numBlocks: number;
  dataByteOffset: number;
  elemTrimLeft: number;
  elemTrimRight: number;
}

export interface BitPackedResult {
  words: bigint[];
  activeCount: number;
}

export interface Nvfp4TwoLevelScales {
  globalScale: number;
  blockScaleBits: number;
}

export interface NativePhiloxRngHandle {
  nextU32(): number;
  nextUniformF32(count: number): Float32Array;
  nextNormalF32(count: number): Float32Array;
}

export interface RngDomainMap {
  weightInit: bigint;
  dropout: bigint;
  diffusionInit: bigint;
  diffusionStep: bigint;
  diffusionTimestep: bigint;
  dlmCorrupt: bigint;
  dlmSample: bigint;
  dlmRemask: bigint;
  tokenSample: bigint;
  specVerify: bigint;
  dataShuffle: bigint;
  sketchLinalg: bigint;
  telemetry: bigint;
}

export interface OpDescriptorInfo {
  opcode: number;
  name: string;
  qualifiedName: string;
  namespace: string;
  domain: string;
  arityIn: number;
  arityOut: number;
  flags: bigint;
  adjointPolicy: string;
  args: string[];
  returns: string[];
  doc: string;
}

export interface OpNumericPolicyInfo {
  inputPromoteRule: string;
  coordAndAuxGuard: string;
  lowPrecAllowMask: bigint;
  fp32CoordOperandMask: number;
  fwdAccumDtype: string;
  bwdAccumDtype: string;
  minReduceDtype: string;
}

export interface InferredTensorMeta {
  dims: number[];
  format: string;
}

export interface CompileContextCheck {
  stance: string;
  execMode: string;
  sdpaPref: string;
  denormalMode: string;
  allowsRecompile: boolean;
  isLazy: boolean;
}

export interface GpuArchProfileInfo {
  family: string;
  smArch: number;
  preferredFa: string;
  maxSmemPerSmBytes: number;
  tmemBytesPerSm: number;
  supportsBf16: boolean;
  supportsCpAsync: boolean;
  supportsTma: boolean;
  supportsCtaClusters: boolean;
  supportsWgmma: boolean;
  supportsTcgen05Tmem: boolean;
  supportsSm120BlockScaledMma: boolean;
  supportsFp8Tensorcore: boolean;
  supportsNvfp4Hw: boolean;
  supportsMxfpHw: boolean;
  requiresArchASuffix: boolean;
}

export interface NvrtcTargetInfo {
  requestedSm: number;
  resolvedSm: number;
  archFlag: string;
  clampedByToolkit: boolean;
  effectiveFa: string;
}

export interface CpuIsaInfo {
  detectedIsa: string;
  activeIsa: string;
  vectorWidthBytes: number;
  forcedByEnv: boolean;
  hasFma: boolean;
  hasF16c: boolean;
}

export interface ForkEpochInfo {
  pid: number;
  generation: bigint;
  isValidInCurrentProcess: boolean;
}

export interface LaunchGridInfo {
  grid: number[];
  block: number[];
  sharedMemBytes: number;
  hasCluster: boolean;
  totalThreads: bigint | null;
}

export interface DeviceInfo {
  name: string;
  kind: string;
  deviceId: number;
  computeMajor: number;
  computeMinor: number;
  warpSize: number;
  computeUnitCount: number;
  sharedMemPerBlockBytes: number;
  totalMemoryBytes: bigint;
  cacheLineBytes: number;
  vmmGranularityBytes: bigint;
  archProfile: GpuArchProfileInfo;
}

export interface NativeWorkStealingDequeHandle {
  pushLocal(item: bigint): void;
  popLocal(): bigint | null;
  steal(): bigint | null;
  readonly length: number;
  readonly isEmpty: boolean;
}

export interface SlabProbeInfo {
  byteLen: number;
  backing: string;
  cacheHits: number;
  osMmaps: number;
}

export interface NativeNumaSlabAllocatorHandle {
  readonly numaNode: number;
  probeAllocate(bytes: number, hugePolicy?: string | null, zeroInit?: boolean | null): SlabProbeInfo;
}

export interface WxCodeBufferInfo {
  codeLen: number;
  mappedLen: number;
  isSealedExec: boolean;
}

export interface HalAbiCatalog {
  pjrtBufferTypeF32: number;
  pjrtBufferTypeF16: number;
  pjrtBufferTypeBf16: number;
  pjrtBufferTypeU8: number;
  cudaVtableBytes: number;
  cublasltVtableBytes: number;
  cufftVtableBytes: number;
  hipVtableBytes: number;
  metalVtableBytes: number;
  vulkanVtableBytes: number;
  pjrtVtableBytes: number;
  simdVtableBytes: number;
}

// ============================================================================
// Layer 1: synop-compute / synop-dist / synop-graph Interfaces
// ============================================================================

export interface NativeGeneratorHandle {
  manualSeed(seed: bigint): void;
  rand(shape: number[]): NativeTensorHandle;
  randn(shape: number[]): NativeTensorHandle;
  bernoulli(probs: NativeTensorHandle): NativeTensorHandle;
}

export interface ComputeDispatchInfo {
  mode: string;
  route: string;
}

export interface NativeFlashAttnDispatchResultHandle {
  output(): NativeTensorHandle;
  lse(): NativeTensorHandle;
  readonly selectedVersion: string;
  readonly providerName: string;
}

export interface NativeLossGradResultHandle {
  readonly loss: number;
  grad(): NativeTensorHandle;
}

export interface ComputeKernelCatalog {
  flashAttnTiledCudaSrcBytes: number;
  audioVision3DCudaSrcBytes: number;
}

export interface NativeDeviceMeshHandle {
  readonly meshShape: number[];
  readonly dimNames: string[];
  readonly ndim: number;
  readonly worldSize: number;
  dimSize(dimName: string): number;
  coordOf(globalRank: number): number[];
  globalRankAt(coords: number[]): number;
  axisGroupRanks(dimName: string): number[][];
  flatten(dimNames: string[], mergedName: string): NativeDeviceMeshHandle;
}

export interface NativeDeviceMeshCtor {
  inProcess(meshShape: number[], dimNames: string[]): NativeDeviceMeshHandle;
}

export interface PipelineActionItem {
  kind: string;
  microbatch: number;
}

export interface StageScheduleResult {
  actions: PipelineActionItem[];
  peakInFlight: number;
}

export interface KvClipStatsInfo {
  fullKvTokensPairSum: number;
  clippedKvTokensPairSum: number;
  savedRatio: number;
}

export interface HierarchicalExchangeInfo {
  flatInterNodeTokens: number;
  actualInterNodeTokens: number;
  peakNicTokens: number;
  interNodeReductionFactor: number;
}

export interface NativeMagiSparsePlanHandle {
  readonly cpSize: number;
  readonly totalTokens: number;
  readonly rankTokens: number[];
  flopImbalanceRatio(): number;
  analyzeKvClip(): KvClipStatsInfo;
  analyzeHierarchicalKvExchange(
    mode?: string | null,
    ranksPerNode?: number | null,
  ): HierarchicalExchangeInfo;
}

export interface NativeMagiSparsePlanCtor {
  plan(
    docLengths: number[],
    chunkSize: number,
    cpSize: number,
    policy?: string | null,
    ranksPerNode?: number | null,
  ): NativeMagiSparsePlanHandle;
}

export interface NcclAbiInfo {
  available: boolean;
  splitNocolor: number;
  uniqueIdBytes: number;
}

export interface GraphNodeInfo {
  id: number;
  op: string;
  outputs: number[];
  alive: boolean;
}

export interface GraphValueInfo {
  valueId: number;
  dims: number[];
  dtype: string;
  numel: number;
}

export interface MemoryPlanInfo {
  slotCount: number;
  naiveIntermediateBytes: number;
  plannedIntermediateBytes: number;
  valueLocations: string[];
}

export interface PassReportInfo {
  origLiveOps: number;
  dceRemoved: number;
  cseDeduped: number;
  fusedAddRmsnorm: number;
  fusedBiasAct: number;
  optLiveOps: number;
}

export interface NativeIrGraphHandle {
  readonly numNodes: number;
  readonly numValues: number;
  readonly liveComputeOps: number;
  inspectNodes(): GraphNodeInfo[];
  inspectValues(): GraphValueInfo[];
  planMemory(): MemoryPlanInfo;
  verifyAliasHazardFree(): boolean;
  optimize(): PassReportInfo;
  saveAotBytes(): Buffer;
}

export interface NativeIrGraphCtor {
  loadAotBytes(raw: Buffer): NativeIrGraphHandle;
}

export interface NativeGraphBuilderHandle {
  input(shape: number[], dtype?: string | null): number;
  param(name: string, tensor: NativeTensorHandle): number;
  add(a: number, b: number): number;
  sub(a: number, b: number): number;
  mul(a: number, b: number): number;
  scale(x: number, factor: number): number;
  matmul(a: number, b: number, transposeB?: boolean | null): number;
  activation(x: number, kind?: string | null): number;
  rmsnorm(x: number, weight: number, eps?: number | null): number;
  swiglu(gate: number, up: number): number;
  setOutputs(outputs: number[]): void;
  build(): NativeIrGraphHandle;
}

export interface NativeGraphExecutorHandle {
  readonly liveKernelCount: number;
  readonly jitKernelCount: number;
  setInputF32(slot: number, data: Float32Array): void;
  execute(): void;
  readOutputF32(outIdx: number): Float32Array;
  outputTensor(outIdx: number): NativeTensorHandle;
}

export interface NativeGraphExecutorCtor {
  compile(
    graph: NativeIrGraphHandle,
    optimize?: boolean | null,
    jit?: boolean | null,
  ): NativeGraphExecutorHandle;
}

export interface LoopExecutionInfo {
  stepsExecuted: number;
  converged: boolean;
  finalMaxDelta: number;
  finalState: Float32Array;
}

// ============================================================================
// Layer 2: synop-tensor / synop-io Interfaces
// ============================================================================

export interface NativeLuResultHandle {
  readonly p: number[];
  l(): NativeTensorHandle;
  u(): NativeTensorHandle;
  readonly sign: number;
}

export interface NativeQrResultHandle {
  q(): NativeTensorHandle;
  r(): NativeTensorHandle;
}

export interface NativeEighResultHandle {
  eigenvalues(): NativeTensorHandle;
  eigenvectors(): NativeTensorHandle;
}

export interface NativeSvdResultHandle {
  u(): NativeTensorHandle;
  s(): NativeTensorHandle;
  vt(): NativeTensorHandle;
}

export interface NativeMatrixSqrtResultHandle {
  sqrt(): NativeTensorHandle;
  invSqrt(): NativeTensorHandle;
}

export interface NativeKrylovResultHandle {
  solution(): NativeTensorHandle;
  readonly iterations: number;
  readonly relResidual: number;
}

export interface SlogdetResult {
  sign: number;
  logabsdet: number;
}

export interface EinsumSpecInfo {
  inputs: string[];
  output: string;
}

export interface ShapeStridesInfo {
  dims: number[];
  strides: number[];
}

export interface TensorMetaInfo {
  rank: number;
  numel: number;
  byteLen: number;
  isContiguous: boolean;
  dims: number[];
  strides: number[];
  storageFormat: string;
}

export interface LinalgTelemetryInfo {
  cusolverHandleCreates: bigint;
  cusolverSvdCalls: bigint;
  gpuKrylovKernelLaunches: bigint;
}

export interface KnnSearchResult {
  indices: number[][];
  distsSq: number[][];
}

export interface RadiusNeighbor {
  queryIdx: number;
  pointIdx: number;
  distSq: number;
}

export interface NativeCsrMatrixHandle {
  readonly rows: number;
  readonly cols: number;
  readonly shape: number[];
  readonly nnz: number;
  readonly crowIndices: number[];
  readonly colIndices: number[];
  readonly values: number[];
  transpose(): NativeCsrMatrixHandle;
  toCsc(): NativeCscMatrixHandle;
  spmm(rhs: NativeTensorHandle): NativeTensorHandle;
  spmv(x: NativeTensorHandle): NativeTensorHandle;
  sddmm(lhs: NativeTensorHandle, rhs: NativeTensorHandle): NativeCsrMatrixHandle;
}

export interface NativeCsrMatrixCtor {
  fromDense(dense: NativeTensorHandle, eps?: number | null): NativeCsrMatrixHandle;
}

export interface NativeCooMatrixHandle {
  readonly shape: number[];
  readonly nnz: number;
  toCsr(): NativeCsrMatrixHandle;
}

export interface NativeCscMatrixHandle {
  readonly shape: number[];
  readonly nnz: number;
  spmm(x: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeCscMatrixCtor {
  fromCsr(csr: NativeCsrMatrixHandle): NativeCscMatrixHandle;
}

export interface NativeBsrMatrixHandle {
  readonly shape: number[];
  spmm(x: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeSafetensorsBundleHandle {
  keys(): string[];
  readonly length: number;
  get(name: string): NativeTensorHandle | null;
}

export interface GgmlConstants {
  f32: number;
  f16: number;
  bf16: number;
  q40: number;
  q80: number;
  q4K: number;
  q5K: number;
  q6K: number;
  iq2Xxs: number;
}

export interface GgufTensorInfoObj {
  name: string;
  dims: number[];
  ggmlType: number;
  storageFormat?: string | null;
  offset: number;
  byteLen: number;
}

export interface GgufMetaEntry {
  key: string;
  kind: string;
  value: string;
}

export interface NativeGgufWriterHandle {
  addMetaStr(key: string, val: string): void;
  addMetaU32(key: string, val: number): void;
  addMetaF32(key: string, val: number): void;
  addMetaBool(key: string, val: boolean): void;
  addTensor(name: string, dims: number[], ggmlType: number, data: Buffer): void;
  addDenseTensor(name: string, tensor: NativeTensorHandle): void;
  finishBytes(): Buffer;
  save(path: string): void;
}

export interface NativeGgufFileHandle {
  readonly version: number;
  readonly dataSectionOffset: number;
  tensorNames(): string[];
  tensors(): GgufTensorInfoObj[];
  tensorInfo(name: string): GgufTensorInfoObj | null;
  tensorBytes(name: string): Buffer | null;
  metadataEntries(): GgufMetaEntry[];
}

export interface NativeGgufFileCtor {
  parse(raw: Buffer): NativeGgufFileHandle;
  load(path: string): NativeGgufFileHandle;
}

export interface NativeMmapFileHandle {
  readonly length: number;
  readonly isEmpty: boolean;
  readBytes(offset?: number | null, length?: number | null): Buffer;
}

export interface NativeMmapFileCtor {
  open(path: string): NativeMmapFileHandle;
}

// ============================================================================
// Layer 3: synop-autograd / synop-nn / synop-vision / synop-audio / synop-3d / synop-inspect
// ============================================================================

export interface NativeTrackedTensorHandle {
  readonly id: number;
  readonly requiresGrad: boolean;
  readonly shape: number[];
  tensor(): NativeTensorHandle;
}

export interface NativeGradStoreHandle {
  get(tracked: NativeTrackedTensorHandle): NativeTensorHandle | null;
  getById(nodeId: number): NativeTensorHandle | null;
}

export interface TapeLossNode {
  loss: number;
  nodeId: number;
}

export interface NativeTapeHandle {
  leaf(tensor: NativeTensorHandle, requiresGrad?: boolean | null): NativeTrackedTensorHandle;
  add(a: NativeTrackedTensorHandle, b: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  sub(a: NativeTrackedTensorHandle, b: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  mul(a: NativeTrackedTensorHandle, b: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  div(a: NativeTrackedTensorHandle, b: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  scale(x: NativeTrackedTensorHandle, factor: number): NativeTrackedTensorHandle;
  matmul(
    a: NativeTrackedTensorHandle,
    b: NativeTrackedTensorHandle,
    transposeB?: boolean | null,
  ): NativeTrackedTensorHandle;
  addBias(
    x: NativeTrackedTensorHandle,
    bias: NativeTrackedTensorHandle,
    axis: number,
  ): NativeTrackedTensorHandle;
  reshape(x: NativeTrackedTensorHandle, newDims: number[]): NativeTrackedTensorHandle;
  permute(x: NativeTrackedTensorHandle, perm: number[]): NativeTrackedTensorHandle;
  cat(tensors: NativeTrackedTensorHandle[], dim: number): NativeTrackedTensorHandle;
  stack(tensors: NativeTrackedTensorHandle[], dim: number): NativeTrackedTensorHandle;
  sumDim(
    x: NativeTrackedTensorHandle,
    dim: number,
    keepdim?: boolean | null,
  ): NativeTrackedTensorHandle;
  meanDim(
    x: NativeTrackedTensorHandle,
    dim: number,
    keepdim?: boolean | null,
  ): NativeTrackedTensorHandle;
  rmsnorm(
    x: NativeTrackedTensorHandle,
    w: NativeTrackedTensorHandle,
    eps?: number | null,
  ): NativeTrackedTensorHandle;
  layernorm(
    x: NativeTrackedTensorHandle,
    gamma: NativeTrackedTensorHandle,
    beta: NativeTrackedTensorHandle,
    eps?: number | null,
  ): NativeTrackedTensorHandle;
  softmax(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  logSoftmax(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  swiglu(gate: NativeTrackedTensorHandle, up: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  sdpa(
    q: NativeTrackedTensorHandle,
    k: NativeTrackedTensorHandle,
    v: NativeTrackedTensorHandle,
    isCausal?: boolean | null,
  ): NativeTrackedTensorHandle;
  dropout(
    x: NativeTrackedTensorHandle,
    p?: number | null,
    seed?: bigint | null,
  ): NativeTrackedTensorHandle;
  relu(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  gelu(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  silu(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  sigmoid(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  tanh(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  exp(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  log(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  sqrt(x: NativeTrackedTensorHandle): NativeTrackedTensorHandle;
  mseLoss(pred: NativeTrackedTensorHandle, target: NativeTensorHandle): TapeLossNode;
  l1Loss(pred: NativeTrackedTensorHandle, target: NativeTensorHandle): TapeLossNode;
  huberLoss(
    pred: NativeTrackedTensorHandle,
    target: NativeTensorHandle,
    delta?: number | null,
  ): TapeLossNode;
  smoothL1Loss(
    pred: NativeTrackedTensorHandle,
    target: NativeTensorHandle,
    beta?: number | null,
    reduction?: string | null,
  ): TapeLossNode;
  bceWithLogitsLoss(logits: NativeTrackedTensorHandle, targets: NativeTensorHandle): TapeLossNode;
  klDivLoss(logProbs: NativeTrackedTensorHandle, targetProbs: NativeTensorHandle): TapeLossNode;
  backward(
    root: NativeTrackedTensorHandle,
    gradOut?: NativeTensorHandle | null,
  ): NativeGradStoreHandle;
  backwardFromLoss(lossId: number): NativeGradStoreHandle;
}

export interface NativeStepOptimizerHandle {
  step(params: NativeTensorHandle[], grads: NativeTensorHandle[]): NativeTensorHandle[];
}

export interface NativeLrOptimizerHandle extends NativeStepOptimizerHandle {
  readonly lr: number;
  setLr(lr: number): void;
}

export interface NativeAdamWHandle extends NativeLrOptimizerHandle {
  readonly stepCount: number;
}

export interface NativeAdafactorHandle extends NativeStepOptimizerHandle {
  readonly stateNumel: number;
}

export interface NativeMuonHandle extends NativeStepOptimizerHandle {
  readonly stepCount: bigint;
}

export interface NativeClipGradNormResultHandle {
  readonly totalNorm: number;
  grads(): NativeTensorHandle[];
}

export interface NativeGradScalerHandle {
  readonly scale: number;
  readonly skippedSteps: number;
  scaleGrads(grads: NativeTensorHandle[]): NativeTensorHandle[];
}

export interface NativeGradAccumulatorHandle {
  readonly microSteps: number;
  addMicroGrads(grads: NativeTensorHandle[]): void;
  finishMean(): NativeTensorHandle[];
}

export interface NativeReduceLrOnPlateauHandle {
  readonly lr: number;
  stepMetric(metric: number): number;
}

export interface NativeDualTensorHandle {
  readonly nestingOrder: number;
  primal(): NativeTensorHandle;
  tangent(level?: number | null): NativeTensorHandle | null;
  add(rhs: NativeDualTensorHandle): NativeDualTensorHandle;
  mul(rhs: NativeDualTensorHandle): NativeDualTensorHandle;
  sin(): NativeDualTensorHandle;
  cos(): NativeDualTensorHandle;
  exp(): NativeDualTensorHandle;
  powU32(exp: number): NativeDualTensorHandle;
}

export interface NativeDualTensorCtor {
  constant(primal: NativeTensorHandle): NativeDualTensorHandle;
  newDual(
    primal: NativeTensorHandle,
    tangent: NativeTensorHandle,
    level?: number | null,
  ): NativeDualTensorHandle;
}

export interface NativeLinearTrainOutputHandle {
  output(): NativeTrackedTensorHandle;
  leaves(): NativeTrackedTensorHandle[];
}

export interface NativeLinearHandle {
  readonly inFeatures: number;
  readonly outFeatures: number;
  weight(): NativeTensorHandle;
  bias(): NativeTensorHandle | null;
  setWeight(weight: NativeTensorHandle): void;
  setBias(bias?: NativeTensorHandle | null): void;
  forward(x: NativeTensorHandle): NativeTensorHandle;
  forwardTrain(tape: NativeTapeHandle, x: NativeTrackedTensorHandle): NativeLinearTrainOutputHandle;
  quantizeBlock(scheme: string): NativeLinearHandle;
}

export interface NativeEmbeddingHandle {
  weight(): NativeTensorHandle;
  forward(ids: number[]): NativeTensorHandle;
}

export interface NativeUnaryLayerHandle {
  forward(x: NativeTensorHandle): NativeTensorHandle;
}

export interface RaonDetailedProjection {
  h: Float32Array;
  phi: Float32Array;
  e: Float32Array;
  rho: number;
  gamma: number;
}

export interface NativeRaonHelmertRadialProjectorHandle {
  readonly methodName: string;
  readonly numBranches: number;
  readonly paramLen: number;
  helmertQ(): Float32Array;
  project(zParams: Float32Array): Float32Array;
  projectDetailed(zParams: Float32Array, etaOverride?: number | null): RaonDetailedProjection;
}

export interface NativeSinkhornKnoppProjectorHandle {
  project(params: Float32Array): Float32Array;
}

export interface NativeManifoldHyperConnectionHandle {
  mixingMatrix(): Float32Array;
}

export interface NativeManifoldHyperConnectionCtor {
  raonHelmert(
    numBranches: number,
    eta?: number | null,
    seed?: bigint | null,
  ): NativeManifoldHyperConnectionHandle;
  sinkhorn(
    numBranches: number,
    iters?: number | null,
    seed?: bigint | null,
  ): NativeManifoldHyperConnectionHandle;
}

export interface NativeMultiHeadAttentionHandle {
  forward(
    qIn: NativeTensorHandle,
    kvIn: NativeTensorHandle,
    isCausal?: boolean | null,
  ): NativeTensorHandle;
}

export interface NativeUniversalAttentionCtor {
  causalGqa(
    dModel: number,
    nHeads: number,
    nKvHeads?: number | null,
    ropeTheta?: number | null,
    seed?: bigint | null,
  ): NativeUnaryLayerHandle;
  causalMla(
    dModel: number,
    nHeads: number,
    qLoraRank: number,
    kvLoraRank: number,
    qkHeadDim: number,
    vHeadDim: number,
    seed?: bigint | null,
  ): NativeUnaryLayerHandle;
}

export interface NativeSparseAttentionBlockCtor {
  gatedMla(
    dModel: number,
    numQHeads: number,
    headDim: number,
    rotaryDim: number,
    blockTokens?: number | null,
    topKBlocks?: number | null,
    seed?: bigint | null,
  ): NativeUnaryLayerHandle;
}

export interface NativeLinearAttentionHandle {
  forward(
    hidden: NativeTensorHandle,
    initState?: NativeTensorHandle | null,
  ): NativeTensorHandle[];
}

export interface NativeMoeForwardResultHandle {
  output(): NativeTensorHandle;
  readonly totalBalanceLoss: number;
  readonly loadCv: number;
  readonly droppedAssignments: number;
  readonly expertLoads: number[];
}

export interface NativeUniversalMoeBlockHandle {
  forward(x: NativeTensorHandle): NativeMoeForwardResultHandle;
}

export interface NativeKvCacheHandle {
  // opaque native KV cache handle
  readonly _brand?: "KvCache";
}

export interface NativeLlamaForCausalLmHandle {
  forward(tokenIds: number[], batch: number, seqLen: number): NativeTensorHandle;
  decodeStep(
    nextTokenIds: number[],
    batch: number,
    cache: NativeKvCacheHandle,
  ): NativeTensorHandle;
  forwardBackwardLoss(
    tokenIds: number[],
    targets: number[],
    batch: number,
    seqLen: number,
  ): number;
}

export interface NativeEngramMemoryBlockHandle {
  forward(hidden: NativeTensorHandle, tokenIds: number[]): NativeTensorHandle;
}

export interface NativeNoiseFlowSchedulerHandle {
  timesteps(numInferenceSteps: number): Float32Array;
  addNoise(
    cleanX0: NativeTensorHandle,
    noise: NativeTensorHandle,
    tNorm: number,
  ): NativeTensorHandle;
  step(
    modelOutput: NativeTensorHandle,
    tCurr: number,
    tNext: number,
    xT: NativeTensorHandle,
  ): NativeTensorHandle;
}

export interface NativeNoiseFlowSchedulerCtor {
  rectifiedFlow(shift?: number | null): NativeNoiseFlowSchedulerHandle;
  ddimDefault(numTrainSteps?: number | null, eta?: number | null): NativeNoiseFlowSchedulerHandle;
}

export interface NativeConditionedDiTBlockHandle {
  forward(hidden: NativeTensorHandle, cond: NativeTensorHandle): NativeTensorHandle;
}

export interface CorruptTokensResult {
  corruptedIds: number[];
  maskFlags: boolean[];
}

export interface NativeDiscreteDiffusionSchedulerHandle {
  forwardCorruptTokens(
    cleanIds: number[],
    promptLen: number,
    t: number,
    seed?: bigint | null,
  ): CorruptTokensResult;
}

export interface NativeDiscreteDiffusionSchedulerCtor {
  lladaDefault(vocabSize: number, maskTokenId: number): NativeDiscreteDiffusionSchedulerHandle;
  diffusionGemmaDefault(
    vocabSize: number,
    maskTokenId: number,
    blockSize: number,
  ): NativeDiscreteDiffusionSchedulerHandle;
  tidarDefault(vocabSize: number, maskTokenId: number): NativeDiscreteDiffusionSchedulerHandle;
}

export interface DraftProposalInfo {
  draftTokens: number[][];
  stepConfidences: number[][];
  drafterForwardPasses: number;
}

export interface NativeDrafterHandle {
  proposeDraft(
    lastHidden: NativeTensorHandle,
    anchorTokens: number[],
    draftLen?: number | null,
  ): DraftProposalInfo;
}

export interface NativeGraphBatchHandle {
  readonly numNodes: number;
  readonly numEdges: number;
}

export interface NativeGcnConvHandle {
  forward(
    x: NativeTensorHandle,
    edgeSrc: NativeTensorHandle,
    edgeDst: NativeTensorHandle,
    edgeWeight: NativeTensorHandle,
  ): NativeTensorHandle;
}

export interface NativeGraphLayerHandle {
  forward(x: NativeTensorHandle, graph: NativeGraphBatchHandle): NativeTensorHandle;
}

export interface NativeTwoInputStepHandle {
  step(a: NativeTensorHandle, b: NativeTensorHandle): NativeTensorHandle[];
}

export interface NativeThreeInputStepHandle {
  step(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    c: NativeTensorHandle,
  ): NativeTensorHandle[];
}

export interface IzhikevichStepResult {
  spikes: Float32Array;
  v: Float32Array;
  u: Float32Array;
}

export interface NativeIzhikevichNeuronHandle {
  step(iExt: Float32Array, v: Float32Array, u: Float32Array): IzhikevichStepResult;
}

export interface NativeIzhikevichNeuronCtor {
  regularSpiking(): NativeIzhikevichNeuronHandle;
  fastSpiking(): NativeIzhikevichNeuronHandle;
  chattering(): NativeIzhikevichNeuronHandle;
}

export interface NativeEpropLinearHandle {
  stepAndAccumulate(
    xPre: Float32Array,
    learningSignal?: Float32Array | null,
  ): Float32Array;
}

export interface NativeStdpSynapseHandle {
  update(sPre: Float32Array, sPost: Float32Array): void;
  weight(): Float32Array;
}

export interface NativeActionConditionedDynamicsHandle {
  stepDynamics(latent: NativeTensorHandle, action: NativeTensorHandle): NativeTensorHandle[];
}

export interface NativeVisionPipelineHandle {
  addHorizontalFlip(): void;
  addVerticalFlip(): void;
  addCenterCrop(outH: number, outW: number): void;
  addPad(
    padTop: number,
    padBottom: number,
    padLeft: number,
    padRight: number,
    mode?: string | null,
    fill?: number | null,
  ): void;
  addNormalize(mean: Float32Array, std: Float32Array): void;
  readonly numOps: number;
  apply(x: NativeTensorHandle, seed?: bigint | null): NativeTensorHandle;
}

export interface NativeSwinTransformerBlockHandle {
  forwardNhwc(x: NativeTensorHandle, b: number, h: number, w: number): NativeTensorHandle;
}

export interface NativeFeaturePyramidNetworkHandle {
  forwardPyramid(features: NativeTensorHandle[]): NativeTensorHandle[];
}

export interface StftResult {
  numFrames: number;
  numBins: number;
  real: Float64Array;
  imag: Float64Array;
}

export interface MfccResult {
  data: Float32Array;
  numFrames: number;
}

export interface NativeSpectrogramControllerHandle {
  spectrogramBatch(waveforms: Float32Array, batch: number, sigLen: number): NativeTensorHandle;
}

export interface NativeRnntTransducerModelHandle {
  forwardJoint(
    encFrames: NativeTensorHandle,
    predTokens: number[],
    batch: number,
    uLen: number,
  ): NativeTensorHandle;
  greedyDecode(encFrames: NativeTensorHandle, maxSymbolsPerStep?: number | null): number[];
}

export interface NativeRvqResultHandle {
  quantized(): NativeTensorHandle;
  readonly codes: number[][];
  readonly commitmentLoss: number;
}

export interface NativeResidualVectorQuantizerHandle {
  quantize(x: NativeTensorHandle, updateEma?: boolean | null): NativeRvqResultHandle;
  decodeCodes(codes: number[][]): NativeTensorHandle;
}

export interface NativeFsqResultHandle {
  quantized(): NativeTensorHandle;
  readonly codes: number[];
}

export interface NativeFsqQuantizerHandle {
  quantize(z: NativeTensorHandle): NativeFsqResultHandle;
  decodeCodes(codes: number[]): NativeTensorHandle;
}

export interface NativeCameraIntrinsicsHandle {
  readonly width: number;
  readonly height: number;
  readonly fx: number;
  readonly fy: number;
}

export interface NativeCameraIntrinsicsCtor {
  identity(width: number, height: number, focal: number): NativeCameraIntrinsicsHandle;
}

export interface NativeGaussianSplatRenderResultHandle {
  image(): NativeTensorHandle;
  transmittance(): NativeTensorHandle;
  readonly projectedCount: number;
}

export interface NativeGaussianSplat3DSceneHandle {
  readonly numGaussians: number;
  renderCamera(
    cam: NativeCameraIntrinsicsHandle,
    bgRgb?: number[] | null,
  ): NativeGaussianSplatRenderResultHandle;
  densifyAndPrune(
    gradNorms: Float32Array,
    gradThreshold?: number | null,
    minOpacity?: number | null,
  ): number[];
}

export interface NativeHashGridConfigHandle {
  readonly outDim: number;
  levelResolutions(): number[];
}

export interface NativeInstantNgpNerfModelHandle {
  renderRays(
    coords: NativeTensorHandle,
    deltas: Float32Array,
    zVals: Float32Array,
    nRays: number,
    nSamples: number,
    bgRgb?: number[] | null,
  ): NativeTensorHandle[];
}

export interface NativePointNet2ResultHandle {
  centroidCoords(): NativeTensorHandle;
  pooledFeatures(): NativeTensorHandle;
  readonly centroidIndices: number[];
}

export interface NativePointNet2SetAbstractionHandle {
  forward(
    coords: NativeTensorHandle,
    features?: NativeTensorHandle | null,
  ): NativePointNet2ResultHandle;
}

export interface NonFiniteCounts {
  nanCount: bigint;
  infCount: bigint;
}

export interface ParamSpectralInfo {
  pathId: number;
  rows: number;
  cols: number;
  sigmaMax: number;
  sigmaMin: number;
  conditionNumber: number;
  frobeniusNorm: number;
  stableRank: number;
  effectiveRank: number;
  orthogonalityError: number;
  heavyTailAlpha: number;
  mpLambdaPlus: number;
  mpOutlierCount: number;
}

export interface ParamDistributionInfo {
  pathId: number;
  numel: bigint;
  mean: number;
  std: number;
  skewness: number;
  excessKurtosis: number;
  l1Norm: number;
  l2Norm: number;
  linfNorm: number;
  nearZeroRatio: number;
  deadChannels: number;
  nonFiniteCount: bigint;
}

export interface ParamDeltaInfo {
  pathId: number;
  stepA: bigint;
  stepB: bigint;
  deltaFroNorm: number;
  relativeUpdateRatio: number;
  cosineSimilarity: number;
  principalAnglesRad: number[];
}

export interface HessianSpectrumInfo {
  topEigenvalues: number[];
  sharpnessLambdaMax: number;
  hutchinsonTrace: number;
  negativeCurvatureCount: number;
}

export interface ActivationStatsInfo {
  pathId: number;
  count: bigint;
  mean: number;
  std: number;
  minVal: number;
  maxVal: number;
  outlierRatio: number;
  nonFiniteCount: bigint;
}

export interface ChannelEqualizationInfo {
  pathId: number;
  migrationAlpha: number;
  epsGuard: number;
  channelScalesF32: Float32Array;
  guardedZeroChannels: number;
}

export interface NativeActivationDistributionProbeHandle {
  observeActivation(pathId: number, activation: NativeTensorHandle): void;
  finalizePath(pathId: number): ActivationStatsInfo;
  computeChannelEqualization(pathId: number, weight: NativeTensorHandle): ChannelEqualizationInfo;
}

export interface GradConflictInfo {
  lhsPathId: number;
  rhsPathId: number;
  cosineSimilarity: number;
  isConflicting: boolean;
}

export interface NativeGradConflictAnalyzerHandle {
  submitGrad(
    taskId: bigint,
    pathId: number,
    grad: NativeTensorHandle,
    stage?: string | null,
  ): void;
  finalizeTask(taskId: bigint): GradConflictInfo[];
}

export interface GradSnrInfo {
  pathId: number;
  sampleCount: number;
  meanGradL2: number;
  noiseStdL2: number;
  snr: number;
  updateToWeightRatio: number;
}

export interface NativeGradScaleAndSnrAnalyzerHandle {
  observeMicrobatchGrad(pathId: number, grad: NativeTensorHandle): void;
  finalizePath(pathId: number, paramL2Norm: number, lrHint: number): GradSnrInfo;
}

export interface QuantPathRecInfo {
  pathId: number;
  recommendedFormat: string;
  measuredSqnrDb: number;
}

export interface QuantRecommendationInfo {
  reportEpoch: bigint;
  minSafeSqnrDb: number;
  fingerprint: bigint;
  recommendations: QuantPathRecInfo[];
}

export interface NativeQuantSensitivityForensicsHandle {
  observe(pathId: number, cleanTensor: NativeTensorHandle): void;
  recommendPrecisionMap(
    minSafeSqnrDb?: number | null,
    reportEpoch?: bigint | null,
  ): QuantRecommendationInfo;
}

export interface AttentionForensicsInfo {
  meanEntropyNats: number;
  sinkTokenMassPos0: number;
  collapsedHeadCount: number;
}

export interface MoeRoutingForensicsInfo {
  numExperts: number;
  loadCv: number;
  giniCoefficient: number;
  deadExpertCount: number;
}

export interface SpikeForensicsInfo {
  meanFiringRate: number;
  silentNeuronRatio: number;
  saturatedNeuronRatio: number;
}

export interface LogitEntropyForensicsInfo {
  meanEntropyNats: number;
  minEntropyNats: number;
  maxEntropyNats: number;
  normalizedEntropy: number;
  perplexity: number;
  meanTop1Prob: number;
  meanTop1Top2Margin: number;
  maxAbsLogit: number;
  zLossMean: number;
  nonFiniteCount: bigint;
  overflowRiskPositions: bigint;
  lowEntropyPositions: bigint;
  highEntropyPositions: bigint;
  numPositions: bigint;
  vocabSize: bigint;
  hasAlerts: boolean;
}

export interface NativeOnlineWelfordStateHandle {
  update(values: Float32Array): void;
  readonly count: bigint;
  readonly mean: number;
  variance(): number;
  std(): number;
  l2Norm(): number;
  skewness(): number;
  excessKurtosis(): number;
}

export interface NativeTelemetryCollectorHandle {
  record(
    allocatedBytes: bigint,
    peakBytes: bigint,
    kernelLaunches: bigint,
    elapsedUs: bigint,
  ): void;
  maxPeakBytes(): bigint;
}

export interface NativeInspectReportHandle {
  pushFinding(severity: string, pathId: number, message: string): void;
  hasCritical(): boolean;
  countBySeverity(severity: string): number;
  formatWarnings(minSeverity?: string | null): string;
  warningMessages(minSeverity?: string | null): string[];
  emitWarningsStderr(minSeverity?: string | null): number;
}

export interface NativeProbeSessionStreamHandle {
  readonly sessionId: bigint;
  readonly publishedCount: bigint;
  drainCount(): number;
}

export interface NativeProbeSessionHandle {
  stream(): NativeProbeSessionStreamHandle;
  detach(): bigint;
}

export interface NativeActiveSessionRegistryHandle {
  readonly isDetached: boolean;
  readonly activeSessionCount: number;
  attachGlobal(
    signatureBits?: bigint | null,
    maxRecords?: number | null,
    maxBytes?: number | null,
  ): NativeProbeSessionHandle;
  emitTap(
    requiredSigBits: bigint,
    stepIndex: bigint,
    pathId: number,
    mean?: number | null,
    std?: number | null,
    l2Norm?: number | null,
    pointKind?: string | null,
  ): number;
}

// ============================================================================
// Layer 4–6: synop-model / synop-serve / synop-framework / synop::rl
// ============================================================================

export interface NativeHfConfigHandle {
  readonly modelType: string;
  readonly architectures: string[];
  readonly vocabSize: number;
  readonly hiddenSize: number;
  readonly intermediateSize: number;
  readonly numHiddenLayers: number;
  readonly numAttentionHeads: number;
  readonly numKeyValueHeads: number;
  readonly ropeTheta: number;
  readonly rmsNormEps: number;
}

export interface NativeHfConfigCtor {
  fromJsonStr(json: string): NativeHfConfigHandle;
}

export interface ModelCardInfo {
  modelId: string;
  archFamily: string;
  parameterCountTotal: bigint;
  parameterCountTiedUnique: bigint;
  vocabSize: number;
  maxContextLen: number;
  topologyFingerprint: bigint;
  runtimeSlotCount: number;
  capabilitiesBits: bigint;
}

export interface NativeWeightBankHandle {
  readonly epoch: bigint;
  readonly totalPhysicalBytes: bigint;
}

export interface NativeAdapterBankHandle {
  readonly adapterCount: number;
}

export interface NativeBoundModelRuntimeHandle {
  readonly modelId: string;
}

export interface PrecisionPathInfo {
  weightFormat: string;
  forwardDtype: string;
  accumDtype: string;
  fp32CoordPinned: boolean;
}

export interface NativePrecisionMapManagerHandle {
  readonly guardEpoch: bigint;
  resolvePath(pathIndex: number, role?: string | null): PrecisionPathInfo;
}

export interface NativeModelStateContainerHandle {
  readonly slotCount: number;
  readonly epoch: bigint;
  readonly generation: bigint;
  advanceEpoch(expectedEpoch: bigint): bigint;
  insertSpiking(role: string, slotId: number, membranePotential: NativeTensorHandle): void;
  insertWorldLatent(
    role: string,
    slotId: number,
    latentZ: NativeTensorHandle,
    worldStep?: bigint | null,
  ): void;
  insertControlWindow(
    role: string,
    slotId: number,
    obsWindow: NativeTensorHandle,
    actionChunk: NativeTensorHandle,
    controlHz?: number | null,
    tick?: bigint | null,
  ): void;
  insertDenoisingTrajectory(
    role: string,
    slotId: number,
    noisyLatent: NativeTensorHandle,
    totalSteps?: number | null,
  ): void;
  insertDiscreteDiffusion(
    role: string,
    slotId: number,
    promptTokens: number[],
    genLen?: number | null,
    maskTokenId?: number | null,
    totalSteps?: number | null,
  ): number;
  insertCalibrationStats(role: string, slotId: number, amaxTensor: NativeTensorHandle): void;
  forkBranch(deep?: boolean | null): NativeModelStateContainerHandle;
}

export interface NativeBuiltArchitectureHandle {
  readonly familyName: string;
  readonly modelType: string;
  readonly paramCount: number;
  readonly subnetCount: number;
  mapHfKey(hfKey: string): string | null;
  paramPaths(): string[];
  forward(x: NativeTensorHandle, entryRole?: string | null): NativeTensorHandle;
  precisionManager(preset?: string | null): NativePrecisionMapManagerHandle;
  card(): ModelCardInfo;
  createWeightBank(): NativeWeightBankHandle;
  createAdapterBank(
    weightBank: NativeWeightBankHandle,
    maxResident?: number | null,
  ): NativeAdapterBankHandle;
  createBoundRuntime(adapterBank: NativeAdapterBankHandle): NativeBoundModelRuntimeHandle;
  stateContainer(): NativeModelStateContainerHandle;
}

export interface NativeArchitectureRegistryHandle {
  readonly recipeCount: number;
  supportsModelType(modelType: string): boolean;
  buildFromJson(configJson: string, seed?: bigint | null): NativeBuiltArchitectureHandle;
  buildFromConfig(cfg: NativeHfConfigHandle, seed?: bigint | null): NativeBuiltArchitectureHandle;
}

export interface NativeArchitectureRegistryCtor {
  withBuiltins(): NativeArchitectureRegistryHandle;
}

export interface NativeTokenizerHandle {
  readonly algorithmName: string;
  readonly vocabSize: number;
  tokenToId(token: string): number | null;
  idToToken(id: number): string | null;
  isSpecialToken(id: number): boolean;
  encode(text: string, addSpecialTokens?: boolean | null): number[];
  decode(ids: number[], skipSpecialTokens?: boolean | null): string;
}

export interface NativeTokenizerCtor {
  fromHfTokenizerJson(jsonStr: string): NativeTokenizerHandle;
}

export interface PrecisionScopeInfo {
  forwardDtype: string;
  backwardDtype: string;
  accumDtype: string;
  normAccumDtype: string;
  softmaxAccumDtype: string;
  residualDtype: string;
  allowTf32: boolean;
  allowFp8Gemm: boolean;
}

export interface NativeActionSafetyBoundsHandle {
  clampActionChunk(
    chunk: NativeTensorHandle,
    prevAction?: Float32Array | null,
  ): NativeTensorHandle;
}

export interface NativeAdapterLayerWeightsHandle {
  apply(baseWeight: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeAdapterLayerWeightsCtor {
  lora(
    pathIndex: number,
    loraA: NativeTensorHandle,
    loraB: NativeTensorHandle,
    rank: number,
    alpha?: number | null,
  ): NativeAdapterLayerWeightsHandle;
  steering(
    pathIndex: number,
    vector: NativeTensorHandle,
    alpha?: number | null,
  ): NativeAdapterLayerWeightsHandle;
}

export interface NativePathGlobMatcherHandle {
  readonly pattern: string;
  matches(path: string): boolean;
}

export interface NativeParamTransformHandle {
  apply(weight: NativeTensorHandle): NativeTensorHandle;
}

export interface NativeParamTransformCtor {
  weightNorm(
    magnitudeG: NativeTensorHandle,
    dim?: number | null,
    eps?: number | null,
  ): NativeParamTransformHandle;
  scaleShift(
    scale: NativeTensorHandle,
    shift?: NativeTensorHandle | null,
    axis?: number | null,
  ): NativeParamTransformHandle;
}

export interface NativeSamplingParamsHandle {
  readonly seed: bigint;
  readonly temperature: number;
  readonly maxNewTokens: number;
  readonly isGreedy: boolean;
}

export interface NativeSamplingParamsCtor {
  greedy(maxNewTokens: number): NativeSamplingParamsHandle;
  stochastic(
    seed?: bigint | null,
    temperature?: number | null,
    topK?: number | null,
    topP?: number | null,
    maxNewTokens?: number | null,
    minP?: number | null,
    repetitionPenalty?: number | null,
  ): NativeSamplingParamsHandle;
}

export interface NativeStopCriteriaEvaluatorHandle {
  evaluate(
    prevGenerated: number[],
    newToken: number,
    newGeneratedLen: number,
    grammarAccept?: boolean | null,
  ): string;
}

export interface SampledTokenInfo {
  tokenId: number;
  logprob: number;
  cumulativeLogprob: number;
  generatedLen: number;
  stopReason: string;
}

export interface NativeStatelessTokenSamplerHandle {
  sampleStep(
    logits: Float32Array,
    params: NativeSamplingParamsHandle,
    seqId?: bigint | null,
    stepIndex?: bigint | null,
    generatedLen?: number | null,
    prevCumLogprob?: number | null,
    historyTokens?: number[] | null,
    eosTokenIds?: number[] | null,
  ): SampledTokenInfo;
}

export interface GrammarMaskResult {
  logits: Float32Array;
  allowedCount: number;
}

export interface NativeGrammarBitmaskFsmHandle {
  applyMask(
    logits: Float32Array,
    stateId?: number | null,
    seqId?: bigint | null,
  ): GrammarMaskResult;
}

export interface NativeGrammarBitmaskFsmCtor {
  fromAllowedTokens(vocabSize: number, allowedTokens: number[]): NativeGrammarBitmaskFsmHandle;
}

export interface NativeKvBlockQuantDescHandle {
  readonly blockBytes: bigint;
  readonly pageSizeTokens: number;
  readonly quantFingerprint: number;
}

export interface NativeKvBlockQuantDescCtor {
  denseF32(
    pageSizeTokens: number,
    numKvHeads: number,
    headDim: number,
    numLayers: number,
  ): NativeKvBlockQuantDescHandle;
}

export interface NativePagedKvPoolHandle {
  readonly totalBlocks: number;
  readonly freeBlocks: number;
  readonly pinnedBlocks: number;
}

export interface PrefixMatchInfo {
  matchedPages: number;
  matchedTokens: number;
  remainingTokenOffset: number;
  recomputeSavedTokens: bigint;
}

export interface PrefixCacheMetricsInfo {
  lookupTotal: bigint;
  hitTokensTotal: bigint;
  missTokensTotal: bigint;
  tokenHitRatio: number;
  cachedPagesCurrent: bigint;
  evictedPagesTotal: bigint;
}

export interface NativePrefixRadixCacheHandle {
  insertPromptPages(
    promptTokens: number[],
    adapterSlotId?: bigint | null,
    mmHash?: Buffer | null,
  ): bigint;
  matchPrefix(
    promptTokens: number[],
    adapterSlotId?: bigint | null,
    mmHash?: Buffer | null,
  ): PrefixMatchInfo;
  metrics(): PrefixCacheMetricsInfo;
}

export interface KvRewindInfo {
  previousTokenLen: number;
  committedTokenLen: number;
  reclaimedImmediatelyPages: number;
  deferredPinnedPages: number;
  reclaimedBytes: bigint;
}

export interface NativeKvCacheManagerHandle {
  readonly freePages: number;
  readonly usedPages: number;
  allocateSequence(reqId: bigint, seqId: bigint, initialPages: number): void;
  setSequenceTokenLen(seqId: bigint, tokenLen: number): void;
  rewindSequencePages(seqId: bigint, newTokenLen: number): KvRewindInfo;
  freeSequence(seqId: bigint): number;
}

export interface SubmittedIds {
  reqId: bigint;
  seqId: bigint;
}

export interface StepPlanInfo {
  isEmpty: boolean;
  activeSeqCount: number;
  prefillChunks: number;
  decodeSeqs: number;
}

export interface NativeContinuousBatchSchedulerHandle {
  submitRequest(
    promptTokens: number[],
    maxNewTokens?: number | null,
    tenantId?: number | null,
    priority?: number | null,
  ): SubmittedIds;
  planNextStep(
    availableKvPages?: number | null,
    availableHostSwapPages?: number | null,
    availableStateSlots?: number | null,
  ): StepPlanInfo;
  readonly activeSequenceCount: number;
}

export interface NativeDecodeGraphBucketRunnerHandle {
  selectBucket(actualBatch: number): number | null;
  markCaptured(bucket: number): void;
}

export interface NativeByteVocabDetokenizerHandle {
  pushToken(tokenId: number): string;
  flush(): string;
}

export interface NativeAdmissionGovernanceControllerHandle {
  checkAndReserve(
    tenantId: bigint,
    estKvPages: number,
    curKvUtil: number,
    curQueued: number,
  ): number;
  release(tenantId: bigint, relKvPages: number, genTokens: bigint): void;
}

export interface NativeOffloadedSparseKvPrefetcherHandle {
  offloadBlock(layerIdx: number, blockId: number, values: Float32Array): number;
  scheduleLookaheadPrefetch(targetLayer: number, blockIds: number[]): number;
}

export interface NativeStateSlotHandleHandle {
  readonly slotIndex: number;
  readonly generation: number;
}

export interface NativePagedStatePoolHandle {
  readonly availableSlots: number;
  allocateSsmSlot(
    seqId: bigint,
    state: NativeTensorHandle,
    seqPos: bigint,
  ): NativeStateSlotHandleHandle;
  createCowSnapshot(handle: NativeStateSlotHandleHandle, reasonFlags?: number | null): bigint;
  freeSlot(handle: NativeStateSlotHandleHandle): void;
}

export interface PreemptionCandidateInput {
  seqId: bigint;
  priority: number;
  arrivalNs: bigint;
  computedTokens: number;
  kvPages: number;
  isDmaPinned: boolean;
}

export interface PreemptionPlanResult {
  victimSeqIds: bigint[];
  policies: string[];
  reclaimedPages: number;
}

export interface NativePreemptionCoordinatorHandle {
  planPreemptions(
    candidates: PreemptionCandidateInput[],
    deficitPages: number,
    hostSwapPagesAvail: number,
  ): PreemptionPlanResult;
}

export interface NativeLockFreeHdrHistogramHandle {
  recordUs(latencyUs: bigint): void;
  readonly count: bigint;
  readonly meanUs: number;
  percentileUs(quantile: number): bigint;
}

export interface ServingSloSnapshotInfo {
  capturedAtNs: bigint;
  ttftP50Us: bigint;
  ttftP99Us: bigint;
  tpotP50Us: bigint;
  tpotP99Us: bigint;
  kvUsedPages: number;
  kvTotalPages: number;
  kvUtilizationRatio: number;
  prefixHitRate: number;
  specAcceptedTokens: bigint;
}

export interface NativeLiveTelemetrySidecarHandle {
  recordTtftUs(us: bigint): void;
  recordTpotUs(us: bigint): void;
  recordKvPages(used: number, total: number): void;
  recordPrefixLookup(hit: bigint, total: bigint): void;
  recordSpecVerify(acc: bigint, prop: bigint): void;
  snapshot(): ServingSloSnapshotInfo;
}

export interface NativeTrainConfigHandle {
  readonly maxSteps: number;
  readonly gradAccumSteps: number;
  readonly learningRate: number;
  readonly maxGradNorm: number | null;
  readonly seed: bigint;
  validate(): void;
}

export interface NativeGradAccumControllerHandle {
  recordMicroStep(): boolean;
  readonly optimizerStep: number;
  readonly accumScale: number;
}

export interface ClipL2Result {
  norm: number;
  grads: Float32Array;
}

export interface CheckpointParamEntry {
  name: string;
  values: Float32Array;
}

export interface CheckpointMetricEntry {
  key: string;
  value: number;
}

export interface CheckpointSnapshotObj {
  tag: string;
  step: number;
  weightGeneration: bigint;
  params: CheckpointParamEntry[];
  metrics: CheckpointMetricEntry[];
}

export interface NativeInMemoryCheckpointStoreHandle {
  save(
    tag: string,
    step: number,
    weightGeneration: bigint,
    paramNames: string[],
    paramValues: Float32Array[],
    metricKeys?: string[] | null,
    metricVals?: number[] | null,
  ): string;
  load(tag: string): CheckpointSnapshotObj;
  listTags(): string[];
}

export interface StepHistoryItem {
  step: number;
  metrics: CheckpointMetricEntry[];
}

export interface NativeHistoryCallbackHandle {
  recordStep(
    step: number,
    loss: number,
    metricKeys?: string[] | null,
    metricVals?: number[] | null,
  ): void;
  stepHistory(): StepHistoryItem[];
}

export interface NativeCallbackChainHandle {
  pushHistory(hist: NativeHistoryCallbackHandle): void;
  readonly isEmpty: boolean;
  emitStepEnd(step: number, loss: number): string;
}

export interface GaeResult {
  advantages: Float32Array;
  returns: Float32Array;
}

export interface PpoClipLossResult {
  totalLoss: number;
  policyLoss: number;
  klLoss: number;
  entropyBonus: number;
  clipFraction: number;
  approxKl: number;
  logProbGrads: Float32Array;
}

export interface DpoLossResult {
  loss: number;
  chosenRewardMean: number;
  rejectedRewardMean: number;
  marginMean: number;
  accuracy: number;
  chosenGrads: Float32Array;
  rejectedGrads: Float32Array;
}

export interface ScalarGradResult {
  loss: number;
  grads: Float32Array;
}

export interface PreferenceMarginResult {
  loss: number;
  marginMean: number;
  accuracy: number;
  chosenGrads: Float32Array;
  rejectedGrads: Float32Array;
}

export interface OpdDivergenceResult {
  loss: number;
  meanLogRatio: number;
  studentLogProbGrads: Float32Array;
}

export interface PolicyStepLossResult {
  totalLoss: number;
  policyLoss: number;
  klLoss: number;
  clipFraction: number;
  logProbGrads: Float32Array;
}

export interface DiffusionDpoResult {
  loss: number;
  implicitMargin: number;
  winnerGrads: Float32Array;
  loserGrads: Float32Array;
}

export interface AlignmentSpanInput {
  textStart: number;
  textEnd: number;
  audioFrameStart: number;
  audioFrameEnd: number;
}

export interface SacAlphaResult {
  loss: number;
  gradLogAlpha: number;
}

export interface ReplayBatchObj {
  indices: number[];
  weights: Float32Array;
  obs: Float32Array[];
  actions: Float32Array[];
  rewards: Float32Array;
  nextObs: Float32Array[];
  dones: boolean[];
}

export interface NativeUniformReplayBufferHandle {
  readonly capacity: number;
  readonly length: number;
  push(
    obs: Float32Array,
    action: Float32Array,
    reward: number,
    nextObs: Float32Array,
    terminated?: boolean | null,
    truncated?: boolean | null,
    logProb?: number | null,
    value?: number | null,
  ): void;
  sample(batchSize: number): ReplayBatchObj;
}

export interface NativePrioritizedReplayBufferHandle extends NativeUniformReplayBufferHandle {
  setBeta(beta: number): void;
  updatePriorities(indices: number[], tdErrors: Float32Array): void;
}

// ============================================================================
// Layer 3b: synop-inspect Deep Diagnostics Suite Interfaces
// ============================================================================

export type FiniteDiffMethodName = "forward1st" | "central2nd" | "richardson4th";

export interface JacobianLensConfigInput {
  powerIters?: number | undefined;
  topK?: number | undefined;
  hutchinsonProbes?: number | undefined;
  seed?: bigint | number | undefined;
  vanishingThreshold?: number | undefined;
  explodingThreshold?: number | undefined;
  illConditionedThreshold?: number | undefined;
  rankCollapseRatio?: number | undefined;
}

export interface JacobianSpectrumInfo {
  inDim: number;
  outDim: number;
  singularValues: number[];
  sigmaMax: number;
  sigmaMin: number;
  conditionNumber: number;
  frobeniusNormSq: number;
  frobeniusNorm: number;
  meanSquaredGainChi1: number;
  stableRank: number;
  effectiveRank: number;
  isExact: boolean;
}

export interface NativeDynamicalIsometryLayerSpec {
  layerName: string;
  inDim: number;
  outDim: number;
  jvpFn: (v: number[]) => readonly number[] | Float64Array | Float32Array;
  vjpFn: (u: number[]) => readonly number[] | Float64Array | Float32Array;
}

export interface LayerIsometryRecordInfo {
  layerIndex: number;
  layerName: string;
  inDim: number;
  outDim: number;
  sigmaMax: number;
  sigmaMin: number;
  conditionNumber: number;
  meanSquaredGainChi1: number;
  stableRank: number;
  logSigmaMax: number;
  cumulativeLogGain: number;
}

export interface DynamicalIsometryProfileInfo {
  layers: LayerIsometryRecordInfo[];
  totalLogGain: number;
  worstVanishingLayer?: number | null;
  worstExplodingLayer?: number | null;
  worstRankCollapseLayer?: number | null;
}

export interface TopInfluentialInputInfo {
  inputIndex: number;
  l2Sensitivity: number;
}

export interface SensitivityMapInfo {
  inDim: number;
  outDim: number;
  inputL2Sensitivities: number[];
  outputL2Sensitivities: number[];
  topInfluentialInputs: TopInfluentialInputInfo[];
}

export interface GradCheckConfigInput {
  method?: FiniteDiffMethodName | string | undefined;
  eps?: number | undefined;
  rtol?: number | undefined;
  atol?: number | undefined;
  adjointProbes?: number | undefined;
  determinismTrials?: number | undefined;
  seed?: bigint | number | undefined;
}

export interface GradCheckReportInfo {
  method: string;
  numElements: number;
  passed: boolean;
  maxAbsErr: number;
  maxRelErr: number;
  meanAbsErr: number;
  worstIndex: number;
  analyticAtWorst: number;
  numericAtWorst: number;
  nonFiniteCount: number;
  numericGrad: number[];
}

export interface AdjointCheckReportInfo {
  numProbes: number;
  passed: boolean;
  maxAbsErr: number;
  maxRelErr: number;
  worstProbe: number;
  jvpDotAtWorst: number;
  vjpDotAtWorst: number;
  nonFiniteCount: number;
}

export interface HessianSymmetryReportInfo {
  numProbes: number;
  passed: boolean;
  maxAbsErr: number;
  maxRelErr: number;
  worstProbe: number;
  uHvAtWorst: number;
  vHuAtWorst: number;
}

export interface DeterminismCheckReportInfo {
  trials: number;
  bitwiseDeterministic: boolean;
  maxDrift: number;
  nonFiniteCount: number;
  subnormalCount: number;
}

export interface NormCheckerConfigInput {
  updateWeightRatioMin?: number | undefined;
  updateWeightRatioMax?: number | undefined;
  updateWeightRatioCritical?: number | undefined;
  gradWeightRatioWarn?: number | undefined;
  gradWeightRatioCritical?: number | undefined;
  crestFactorWarn?: number | undefined;
  crestFactorCritical?: number | undefined;
  layerFlowRatioMin?: number | undefined;
  layerFlowRatioMax?: number | undefined;
  deadFractionWarn?: number | undefined;
  zScoreSpikeThreshold?: number | undefined;
  spectralPowerIters?: number | undefined;
  eps?: number | undefined;
}

export interface TensorNormMetricsInfo {
  numel: number;
  l1Norm: number;
  l2Norm: number;
  linfNorm: number;
  rmsNorm: number;
  crestFactor: number;
  zeroFraction: number;
  subnormalFraction: number;
  nanCount: number;
  posInfCount: number;
  negInfCount: number;
  fp8E4m3HeadroomDb: number;
  bf16MinNormalMargin: number;
  spectralNorm?: number | null;
  stableRank?: number | null;
  hasNonFinite: boolean;
}

export interface DiagnosticFindingInfo {
  severity: "INFO" | "WARN" | "CRITICAL" | string;
  category: string;
  pathId: number;
  message: string;
}

export interface LayerNormHealthInfo {
  pathId: number;
  layerName: string;
  weightNorms: TensorNormMetricsInfo;
  gradNorms?: TensorNormMetricsInfo | null;
  activationNorms?: TensorNormMetricsInfo | null;
  updateNorms?: TensorNormMetricsInfo | null;
  updateToWeightRatio?: number | null;
  gradToWeightRatio?: number | null;
  gradNormZScore?: number | null;
  clipSaturated: boolean;
}

export interface LayerFlowRatioInfo {
  fromLayer: string;
  toLayer: string;
  gradNormRatio: number;
}

export interface NormCheckReportInfo {
  step: number;
  layers: LayerNormHealthInfo[];
  flowRatios: LayerFlowRatioInfo[];
  globalParamL2: number;
  globalGradL2: number;
  clipSaturationRate: number;
  findings: DiagnosticFindingInfo[];
  hasCritical: boolean;
}

export interface NativeLayerNormInputObj {
  layerName: string;
  pathId?: number | undefined;
  weights: Float32Array | Float64Array | readonly number[];
  rows?: number | undefined;
  cols?: number | undefined;
  grads?: Float32Array | Float64Array | readonly number[] | null | undefined;
  activations?: Float32Array | Float64Array | readonly number[] | null | undefined;
  updates?: Float32Array | Float64Array | readonly number[] | null | undefined;
}

export interface NativeNormCheckerHandle {
  readonly isDisposed: boolean;
  computeTensorNorms(
    data: Float32Array | Float64Array | readonly number[],
    rows?: number | null,
    cols?: number | null,
  ): TensorNormMetricsInfo;
  observeStep(
    step: number,
    layers: readonly NativeLayerNormInputObj[],
    gradClipThreshold?: number | null,
  ): NormCheckReportInfo;
  globalClipSaturationRate(): number;
  reset(): void;
  dispose(): void;
}

export interface NativeDiagnosticsSuiteHandle {
  readonly modelName: string;
  readonly isDisposed: boolean;
  setStep(step: number): void;
  setGradClipThreshold(threshold?: number | null): void;
  observeLayer(
    layerName: string,
    weights: Float32Array | Float64Array | readonly number[],
    pathId?: number | null,
    rows?: number | null,
    cols?: number | null,
    grads?: Float32Array | Float64Array | readonly number[] | null,
    activations?: Float32Array | Float64Array | readonly number[] | null,
    updates?: Float32Array | Float64Array | readonly number[] | null,
  ): void;
  recordJacobian(layerName: string, spectrum: JacobianSpectrumInfo, pathId?: number | null): void;
  recordIsometryProfile(profile: DynamicalIsometryProfileInfo, startPathId?: number | null): void;
  recordGradCheck(name: string, report: GradCheckReportInfo, pathId?: number | null): void;
  recordAdjointCheck(name: string, report: AdjointCheckReportInfo, pathId?: number | null): void;
  flushStep(nextStep?: number | null): void;
  toJson(): string;
  toMarkdown(): string;
  toHtml(): string;
  hasCritical(): boolean;
  dispose(): void;
}

export interface NativeTensorHandle {
  readonly isDisposed: boolean;
  readonly shape: number[];
  readonly rank: number;
  readonly numel: number;
  readonly dtype: string;
  dispose(): void;
  toFloat32Array(): Float32Array;
  add(other: NativeTensorHandle): NativeTensorHandle;
  sub(other: NativeTensorHandle): NativeTensorHandle;
  mul(other: NativeTensorHandle): NativeTensorHandle;
  matmul(other: NativeTensorHandle, transposeB?: boolean | null): NativeTensorHandle;
  softmax(): NativeTensorHandle;
}

export interface NativeTensorCtor {
  fromFloat32Array(data: Float32Array, shape: number[]): NativeTensorHandle;
  zeros(shape: number[]): NativeTensorHandle;
  ones(shape: number[]): NativeTensorHandle;
}

export interface NativeFp8QuantizedWeightResult {
  wFp8: NativeTensorHandle;
  scale: NativeTensorHandle;
}

export interface NativeFusedResidualRmsnormResult {
  residual: NativeTensorHandle;
  normed: NativeTensorHandle;
}

export interface NativeGroupInt4PackResult {
  qweight: NativeTensorHandle;
  scales: NativeTensorHandle;
  qzeros: NativeTensorHandle | null;
}

export interface NativeGatedDeltaProductOutput {
  out: NativeTensorHandle;
  state: NativeTensorHandle;
}

export interface NativeSparseAttnOutput {
  out: NativeTensorHandle;
  activeDensity: number;
}

export interface TdtGreedyDecodeResult {
  tokens: number[];
  frameTimestamps: number[];
  framesSkipped: number;
}

export interface NativeFastDctActionEncodeOutput {
  tokens: NativeTensorHandle;
  coeffs: NativeTensorHandle;
}

export interface SubCubicPlanInfo {
  m: number;
  n: number;
  k: number;
  recursion: string;
  theoreticalFlopRatio: number;
  subGemmCount: number;
  k1Count: number;
  k4Count: number;
  mainloopSchedule: string;
  precision: string;
  preservesBf16Output: boolean;
  enablePermutation: boolean;
}

export interface MeanFlowStepResult {
  r: number;
  t: number;
  intervalSpan: number;
  uTarget: number[];
  adaptiveWeight: number;
  mseLoss: number;
  loss: number;
  effectivePotentialLoss: number;
  oneStepNfeResidual: number;
  dUPred: number[];
}

export interface NativeShortcutScfmStepResult {
  t: number;
  stepSizeD: number;
  sTarget: number[];
  scLoss: number;
  fmLoss: number;
  cumulativeLoss: number;
  totalLoss: number;
  dS2d: number[];
  dSBase?: number[] | null;
}

export interface GrpoGuardRatioResult {
  rawMean: number;
  rawStd: number;
  normalizationScale: number;
  normalizedLogRatios: number[];
  unclippedRatios: number[];
  regulatedRatios: number[];
  clipFraction: number;
}

export interface ReinFlowStepResult {
  totalLogProb: number;
  perStepLogProbs: number[];
  importanceRatio: number;
  clipped: boolean;
  policyLoss: number;
  entropy: number;
  klLoss: number;
  approxKl: number;
  totalLoss: number;
  dMu: number[][];
  dLogSigma: number[][];
}

export interface FqlStepInputObj {
  vPred: number[];
  a0Noise: number[];
  a1Data: number[];
  qPred: number;
  reward: number;
  done: boolean;
  nextTargetQ: number;
  a1Step: number[];
  aFlowSg: number[];
  q1Step: number;
  dQDa: number[];
}

export interface FqlStepResult {
  bcLoss: number;
  tdTarget: number;
  tdError: number;
  criticLoss: number;
  distillMse: number;
  actorLoss: number;
  totalLoss: number;
  dVPred: number[];
  dQPred: number;
  dA1Step: number[];
}

export interface DepthDistillationStepResult {
  studentDepth: number;
  teacherDepth: number;
  klLoss: number;
  ceLoss: number;
  anchorKlLoss: number;
  totalLoss: number;
  teacherStudentTop1Match: boolean;
  selfSpecAcceptProb: number;
  dStudentLogits: number[];
}

export interface DecisionScoreInfo {
  bestIndex: number;
  probabilities: number[];
  confidence: number;
  margin: number;
  entropy: number;
  normalizedEntropy: number;
  expectedScore?: number | null;
}

export interface CalibrationMetricsInfo {
  sampleCount: number;
  accuracy: number;
  meanConfidence: number;
  ece: number;
  mce: number;
  brierScore: number;
  nll: number;
}

export interface EscalationGateResult {
  fastAccepted: boolean;
  reasons: string[];
  confidence: number;
  margin: number;
  normalizedEntropy: number;
}

export interface CalibratedLossResult {
  totalLoss: number;
  scoringLoss: number;
  nll: number;
  brier: number;
  spherical: number;
  marginLoss: number;
  klAnchor: number;
  confidence: number;
  predictedClass: number;
  isCorrect: boolean;
  probs: number[];
  dLogits: number[];
}

export interface MaskedPolicyLossResult {
  totalLoss: number;
  policyLoss: number;
  klLoss: number;
  entropyBonus: number;
  clipFraction: number;
  approxKl: number;
  logProbGrads: Float32Array;
  activeTokens: number;
}

export interface SynopNativeAddon
  extends NativeWaveAAddon,
    NativeWaveBAddon,
    NativeWaveCAddon,
    NativeRlTrainersAddon {
  version(): string;
  abiVersion(): number;
  coreOpCount(): number;
  targetBackends(): string[];
  NativeTensor: NativeTensorCtor;
  rlGrpoLoss(
    policyLogprobs: Float32Array,
    oldLogprobs: Float32Array,
    advantages: Float32Array,
    refLogprobs?: Float32Array | null,
    clipLow?: number | null,
    clipHigh?: number | null,
    klBeta?: number | null,
  ): GrpoLossResult;
  rlOpdDivergenceLoss(studentLogProbs: Float32Array, teacherLogProbs: Float32Array): number;

  // Foundation #1: synop-dtype
  dtypeAllNames(): string[];
  dtypeInfo(name: string): DTypeInfo;
  dtypeClassifyCast(src: string, dst: string): string;
  dtypeFloatSpecInfo(preset: string): FloatSpecInfo;
  dtypeSoftfloatRoundtripF32(
    preset: string,
    values: Float32Array,
    rounding?: string | null,
  ): Float32Array;
  dtypeAllQuantSchemes(): string[];
  dtypeQuantBlockSpec(scheme: string): QuantBlockSpecInfo;
  dtypeQuantizeBlockF32(scheme: string, values: Float32Array): QuantizedBlockResult;
  dtypeDequantizeBlockF32(
    scheme: string,
    data: Buffer,
    scales: Float32Array,
    numel: number,
  ): Float32Array;
  dtypeQuantizedDotF32(
    scheme: string,
    data: Buffer,
    scales: Float32Array,
    rhs: Float32Array,
  ): number;
  dtypeValidateQuantSlice(
    scheme: string,
    innerOffset: number,
    innerLen: number,
    allowLazyDequant?: boolean | null,
  ): QuantSliceVerdict;
  dtypePackBitpacked1(values: Float32Array, threshold?: number | null): BitPackedResult;
  dtypeUnpackBitpacked1(words: bigint[], numBits: number): Float32Array;
  dtypeIterActiveBits(word: bigint): number[];
  dtypeSurrogateGrad(
    kind: string,
    x: number,
    alpha?: number | null,
    threshold?: number | null,
  ): number;
  dtypeComputeFp8Scale(amax: number, targetDtype: string, marginExp2?: number | null): number;
  dtypeComputeNvfp4TwoLevelScales(tensorAmax: number, blockAmax: number): Nvfp4TwoLevelScales;
  dtypeReduceAmaxHistory(
    history: Float32Array,
    algo?: string | null,
    emaDecay?: number | null,
  ): number;
  dtypeCastDenseBytes(src: Buffer, srcDtype: string, dstDtype: string): Buffer;
  dtypeEncodeFp4E2M1X2(src: Float32Array): Buffer;
  dtypeDecodeFp4E2M1X2(src: Buffer): Float32Array;
  dtypePhilox4X32Block(seed: bigint, domain: bigint, blockIdx: bigint): number[];
  NativePhiloxRng: new (seed: bigint, domain: bigint) => NativePhiloxRngHandle;
  dtypeRngDomains(): RngDomainMap;

  // Foundation #2: synop-opschema
  opschemaTotalDefinedCoreOps(): number;
  opschemaListOps(): OpDescriptorInfo[];
  opschemaGetOp(opcode: number): OpDescriptorInfo;
  opschemaGetOpByName(name: string): OpDescriptorInfo;
  opschemaGetNumericPolicy(opcode: number): OpNumericPolicyInfo;
  opschemaInferCoreOpMeta(
    opcode: number,
    inputShapes: number[][],
    inputDtypes: string[],
  ): InferredTensorMeta[];
  opschemaCheckCompileContext(
    stance?: string | null,
    execMode?: string | null,
    sdpaPref?: string | null,
    flushDenormals?: boolean | null,
    frameCount?: number | null,
    accumCount?: number | null,
  ): CompileContextCheck;

  // Layer 0: synop-hal
  halGpuProfileFromSm(major: number, minor: number): GpuArchProfileInfo;
  halGpuProfileCpuDefault(): GpuArchProfileInfo;
  halGpuProfileSupportsFa(major: number, minor: number, version: string): boolean;
  halResolveNvrtcTarget(smArch: number, nvrtcMajor: number, nvrtcMinor: number): NvrtcTargetInfo;
  halProbeCpuIsa(): CpuIsaInfo;
  halThpThresholdBytes(): number;
  halOsPageSize(): number;
  halCsprngU64(): bigint;
  halCsprngBytes(length: number): Buffer;
  halJoinConfinedPath(baseDir: string, archiveEntry: string): string;
  halForkEpochStamp(): ForkEpochInfo;
  halValidateLaunchGrid(
    grid: number[],
    block: number[],
    sharedMemBytes?: number | null,
    cluster?: number[] | null,
  ): LaunchGridInfo;
  halCpuDeviceInfo(ordinal?: number | null): DeviceInfo;
  halCpuSupportsNativeDtype(dtypeName: string): boolean;
  halEnumerateDevices(): DeviceInfo[];
  halRegistryDeviceCount(): number;
  halBlisGemmF32(
    m: number,
    n: number,
    k: number,
    a: Float32Array,
    b: Float32Array,
    alpha?: number | null,
    beta?: number | null,
    c?: Float32Array | null,
  ): Float32Array;
  halVerifyDenormalGuard(flushToZero: boolean): string;
  NativeWorkStealingDeque: new (capacity?: number | null) => NativeWorkStealingDequeHandle;
  NativeNumaSlabAllocator: new (numaNode?: number | null) => NativeNumaSlabAllocatorHandle;
  halProbeWxCodeBuffer(machineCode: Buffer): WxCodeBufferInfo;
  halAbiCatalog(): HalAbiCatalog;

  // Layer 1: synop-compute
  NativeGenerator: new (seed?: bigint | null, domain?: bigint | null) => NativeGeneratorHandle;
  computePromoteDtypes(a: string, b: string): string;
  computeResolveFlashAttnVersion(major: number, minor: number): string;
  computeResolveDispatch(): ComputeDispatchInfo;
  computeAdd(a: NativeTensorHandle, b: NativeTensorHandle): NativeTensorHandle;
  computeSub(a: NativeTensorHandle, b: NativeTensorHandle): NativeTensorHandle;
  computeMul(a: NativeTensorHandle, b: NativeTensorHandle): NativeTensorHandle;
  computeMatmul(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    transposeB?: boolean | null,
  ): NativeTensorHandle;
  computeSoftmax(x: NativeTensorHandle): NativeTensorHandle;
  computeLogSoftmax(x: NativeTensorHandle): NativeTensorHandle;
  computeRmsnorm(
    x: NativeTensorHandle,
    weight: NativeTensorHandle,
    eps?: number | null,
  ): NativeTensorHandle;
  computeLayernorm(
    x: NativeTensorHandle,
    weight: NativeTensorHandle,
    bias: NativeTensorHandle,
    eps?: number | null,
  ): NativeTensorHandle;
  computeGroupnorm(
    x: NativeTensorHandle,
    weight: NativeTensorHandle,
    bias: NativeTensorHandle,
    numGroups: number,
    eps?: number | null,
  ): NativeTensorHandle;
  computeSwiglu(gate: NativeTensorHandle, up: NativeTensorHandle): NativeTensorHandle;
  computeGeglu(gate: NativeTensorHandle, up: NativeTensorHandle): NativeTensorHandle;
  computeActivation(x: NativeTensorHandle, kind: string, alpha?: number | null): NativeTensorHandle;
  computeUnaryMath(
    x: NativeTensorHandle,
    op: string,
    p1?: number | null,
    p2?: number | null,
  ): NativeTensorHandle;
  computeSumDim(x: NativeTensorHandle, dim: number, keepdim?: boolean | null): NativeTensorHandle;
  computeMeanDim(x: NativeTensorHandle, dim: number, keepdim?: boolean | null): NativeTensorHandle;
  computeVarDim(
    x: NativeTensorHandle,
    dim: number,
    unbiased?: boolean | null,
    keepdim?: boolean | null,
  ): NativeTensorHandle;
  computeArgmaxDim(x: NativeTensorHandle, dim: number): NativeTensorHandle;
  computeCatDim(tensors: NativeTensorHandle[], dim: number): NativeTensorHandle;
  computeStackDim(tensors: NativeTensorHandle[], dim: number): NativeTensorHandle;
  computeSliceDim(
    x: NativeTensorHandle,
    dim: number,
    start: number,
    end: number,
  ): NativeTensorHandle;
  computePermuteNd(x: NativeTensorHandle, order: number[]): NativeTensorHandle;
  computeCumsumDim(x: NativeTensorHandle, dim: number, reverse?: boolean | null): NativeTensorHandle;
  computeLogsumexpDim(
    x: NativeTensorHandle,
    dim: number,
    keepdim?: boolean | null,
  ): NativeTensorHandle;
  computeWhereSelect(
    cond: NativeTensorHandle,
    a: NativeTensorHandle,
    b: NativeTensorHandle,
  ): NativeTensorHandle;
  computeMaskedFill(
    x: NativeTensorHandle,
    mask: NativeTensorHandle,
    fillVal: number,
  ): NativeTensorHandle;
  computeTrilTriu(
    x: NativeTensorHandle,
    diagonal?: number | null,
    upper?: boolean | null,
  ): NativeTensorHandle;
  computeTopkDim(
    x: NativeTensorHandle,
    k: number,
    dim: number,
    largest?: boolean | null,
  ): NativeTensorHandle[];
  computeSdpa(
    q: NativeTensorHandle,
    k: NativeTensorHandle,
    v: NativeTensorHandle,
    isCausal?: boolean | null,
  ): NativeTensorHandle[];
  computeFlashAttnDispatch(
    q: NativeTensorHandle,
    k: NativeTensorHandle,
    v: NativeTensorHandle,
    scale: number,
    isCausal?: boolean | null,
    slidingWindow?: number | null,
    logitSoftcap?: number | null,
  ): NativeFlashAttnDispatchResultHandle;
  computeRope(
    x: NativeTensorHandle,
    posOffset?: number | null,
    theta?: number | null,
  ): NativeTensorHandle;
  computeConv1D(
    x: NativeTensorHandle,
    w: NativeTensorHandle,
    bias?: NativeTensorHandle | null,
    stride?: number | null,
    padding?: number | null,
    dilation?: number | null,
    groups?: number | null,
  ): NativeTensorHandle;
  computeConv2D(
    x: NativeTensorHandle,
    w: NativeTensorHandle,
    bias?: NativeTensorHandle | null,
    stride?: number[] | null,
    padding?: number[] | null,
    dilation?: number[] | null,
    groups?: number | null,
  ): NativeTensorHandle;
  computeMaxPool2D(
    x: NativeTensorHandle,
    kernel: number[],
    stride?: number[] | null,
    padding?: number[] | null,
  ): NativeTensorHandle[];
  computeAvgPool2D(
    x: NativeTensorHandle,
    kernel: number[],
    stride?: number[] | null,
    padding?: number[] | null,
  ): NativeTensorHandle;
  computeAdaptiveAvgPool2D(x: NativeTensorHandle, outH: number, outW: number): NativeTensorHandle;
  computeSsmScan(
    x: NativeTensorHandle,
    a: NativeTensorHandle,
    bIn: NativeTensorHandle,
    cOut: NativeTensorHandle,
  ): NativeTensorHandle[];
  computeParallelAssociativeScan(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
  ): NativeTensorHandle;
  computeLifStepEx(
    x: NativeTensorHandle,
    vPrev: NativeTensorHandle,
    betaPerNeuron: Float32Array,
    thresholdPerNeuron: Float32Array,
    resetMode?: string | null,
  ): NativeTensorHandle[];
  computeAelifStep(
    current: NativeTensorHandle,
    vPrev: NativeTensorHandle,
    wPrev: NativeTensorHandle,
    preset?: string | null,
  ): NativeTensorHandle[];
  computeQuantizedLinearQ40(
    x: NativeTensorHandle,
    weightF32: Float32Array,
    outFeatures: number,
    inFeatures: number,
  ): NativeTensorHandle;
  computeQuantizeFp8E4m3(
    w: NativeTensorHandle,
    perChannel?: boolean | null,
  ): NativeFp8QuantizedWeightResult;
  computeQuantizeFp8E5m2(
    w: NativeTensorHandle,
    perChannel?: boolean | null,
  ): NativeFp8QuantizedWeightResult;
  computeFp8ScaledLinear(
    x: NativeTensorHandle,
    wFp8: NativeTensorHandle,
    wScale: NativeTensorHandle,
    isE5m2?: boolean | null,
    bias?: NativeTensorHandle | null,
  ): NativeTensorHandle;
  computeFusedResidualRmsnorm(
    residual: NativeTensorHandle,
    delta: NativeTensorHandle,
    weight: NativeTensorHandle,
    eps?: number | null,
  ): NativeFusedResidualRmsnormResult;
  computeFusedSiluMul(gate: NativeTensorHandle, up: NativeTensorHandle): NativeTensorHandle;
  computeGgufPackQ40(w: NativeTensorHandle): NativeTensorHandle;
  computeGgufPackQ80(w: NativeTensorHandle): NativeTensorHandle;
  computeGgufPackQ4K(w: NativeTensorHandle): NativeTensorHandle;
  computeGgufPackQ6K(w: NativeTensorHandle): NativeTensorHandle;
  computeGgufLinear(
    x: NativeTensorHandle,
    rawBlocks: NativeTensorHandle,
    outFeatures: number,
    inFeatures: number,
    scheme: string,
    bias?: NativeTensorHandle | null,
  ): NativeTensorHandle;
  computeGroupInt4Pack(
    w: NativeTensorHandle,
    groupSize: number,
    symmetric?: boolean | null,
  ): NativeGroupInt4PackResult;
  computeGroupInt4Linear(
    x: NativeTensorHandle,
    qweight: NativeTensorHandle,
    scales: NativeTensorHandle,
    groupSize: number,
    qzeros?: NativeTensorHandle | null,
    bias?: NativeTensorHandle | null,
  ): NativeTensorHandle;
  computeGatedDeltaProductRecurrence(
    q: NativeTensorHandle,
    k: NativeTensorHandle,
    v: NativeTensorHandle,
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    aLog: NativeTensorHandle,
    dtBias: NativeTensorHandle,
    state: NativeTensorHandle,
    allowNegEigval?: boolean | null,
  ): NativeGatedDeltaProductOutput;
  computeAdalnRmsnorm(
    x: NativeTensorHandle,
    weight: NativeTensorHandle,
    scale: NativeTensorHandle,
    shift: NativeTensorHandle,
    eps?: number | null,
  ): NativeTensorHandle;
  computeAdaptiveDeltaStateUpdate(
    state: NativeTensorHandle,
    proposal: NativeTensorHandle,
    gateLogits: NativeTensorHandle,
    baseAlphaRaw: NativeTensorHandle,
  ): NativeTensorHandle;
  computeRadialSpatiotemporalAttn(
    q: NativeTensorHandle,
    k: NativeTensorHandle,
    v: NativeTensorHandle,
    frames: number,
    spatialTokens: number,
    baseBandWidth: number,
    causalTemporal?: boolean | null,
  ): NativeSparseAttnOutput;
  computeSvg2SemanticBlockSparseAttn(
    q: NativeTensorHandle,
    k: NativeTensorHandle,
    v: NativeTensorHandle,
    numClusters: number,
    topKClusters: number,
    kmeansIters?: number | null,
    causal?: boolean | null,
  ): NativeSparseAttnOutput;
  computeSageSmoothQuantAttn(
    q: NativeTensorHandle,
    k: NativeTensorHandle,
    v: NativeTensorHandle,
    blockSize?: number | null,
    causal?: boolean | null,
  ): NativeTensorHandle;
  computeTdtTransducerForwardLoss(
    tokenLogits: NativeTensorHandle,
    durationLogits: NativeTensorHandle,
    targets: number[][],
    inputLengths: number[],
    durations: number[],
    blankId?: number | null,
  ): number;
  computeTdtGreedyDecode(
    tokenLogits: NativeTensorHandle,
    durationLogits: NativeTensorHandle,
    durations: number[],
    blankId?: number | null,
    maxSymbolsPerStep?: number | null,
  ): TdtGreedyDecodeResult;
  computeFastDctActionEncode(
    actions: NativeTensorHandle,
    scale?: number | null,
  ): NativeFastDctActionEncodeOutput;
  computeFastDctActionDecode(
    tokens: NativeTensorHandle,
    scale?: number | null,
  ): NativeTensorHandle;
  computeCuteSwizzleOffset(
    bBits: number,
    mBase: number,
    sShift: number,
    offset: number,
  ): number;
  computeEvtMatmul(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    transposeB?: boolean | null,
    bias?: NativeTensorHandle | null,
    residual?: NativeTensorHandle | null,
    alpha?: number | null,
    beta?: number | null,
    activation?: string | null,
    roundBf16?: boolean | null,
  ): NativeTensorHandle;
  computeSubcubicSelectPlan(
    m: number,
    n: number,
    k: number,
    recursion?: string | null,
    precision?: string | null,
    enablePermutation?: boolean | null,
    cubicCutoffMinDim?: number | null,
    sw2MinDim?: number | null,
    seed?: bigint | null,
    cudaSmMajor?: number | null,
    cudaSmMinor?: number | null,
  ): SubCubicPlanInfo;
  computeSubcubicMatmul(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    recursion?: string | null,
    precision?: string | null,
    enablePermutation?: boolean | null,
    cubicCutoffMinDim?: number | null,
    sw2MinDim?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  computeSubcubicMatmulSwigluFused(
    x: NativeTensorHandle,
    wUp: NativeTensorHandle,
    wGate: NativeTensorHandle,
    recursion?: string | null,
    precision?: string | null,
    enablePermutation?: boolean | null,
    cubicCutoffMinDim?: number | null,
    sw2MinDim?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  computeCrossEntropyFwdBwd(
    logits: NativeTensorHandle,
    targets: number[],
  ): NativeLossGradResultHandle;
  computeMseLossFwdBwd(
    pred: NativeTensorHandle,
    target: NativeTensorHandle,
  ): NativeLossGradResultHandle;
  computeHuberLossFwdBwd(
    pred: NativeTensorHandle,
    target: NativeTensorHandle,
    delta?: number | null,
  ): NativeLossGradResultHandle;
  computeKlDivFwdBwd(
    logProbs: NativeTensorHandle,
    targetProbs: NativeTensorHandle,
  ): NativeLossGradResultHandle;
  computeActivationBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    kind: string,
    alpha?: number | null,
  ): NativeTensorHandle;
  computeSoftmaxBwd(dy: NativeTensorHandle, y: NativeTensorHandle): NativeTensorHandle;
  computeRmsnormBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    w: NativeTensorHandle,
    rstd: NativeTensorHandle,
  ): NativeTensorHandle[];
  computeSwigluBwd(
    dy: NativeTensorHandle,
    gate: NativeTensorHandle,
    up: NativeTensorHandle,
  ): NativeTensorHandle[];
  computeAdamwStep(
    param: NativeTensorHandle,
    grad: NativeTensorHandle,
    m: NativeTensorHandle,
    v: NativeTensorHandle,
    lr: number,
    beta1?: number | null,
    beta2?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
    step?: number | null,
  ): void;
  computeSgdFusedStep(
    param: NativeTensorHandle,
    grad: NativeTensorHandle,
    velocity: NativeTensorHandle,
    lr: number,
    momentum?: number | null,
    dampening?: number | null,
    weightDecay?: number | null,
    nesterov?: boolean | null,
    step?: number | null,
  ): void;
  computeLionFusedStep(
    param: NativeTensorHandle,
    grad: NativeTensorHandle,
    m: NativeTensorHandle,
    lr: number,
    beta1?: number | null,
    beta2?: number | null,
    weightDecay?: number | null,
  ): void;
  computeRandRademacher(shape: number[], seed?: bigint | null): NativeTensorHandle;
  computeParallelSumSquares(values: Float32Array, minChunk?: number | null): number;
  computeKernelCatalog(): ComputeKernelCatalog;

  // Layer 1.5: synop-dist
  NativeDeviceMesh: NativeDeviceMeshCtor;
  distPipeline1F1BSchedule(
    numStages: number,
    numMicrobatches: number,
    stageIdx: number,
  ): StageScheduleResult;
  NativeMagiSparsePlan: NativeMagiSparsePlanCtor;
  distDistributeTensor(
    mesh: NativeDeviceMeshHandle,
    globalTensor: NativeTensorHandle,
    placements: string[],
  ): NativeTensorHandle[];
  distDdpSyncGradients(perRankGrads: NativeTensorHandle[]): NativeTensorHandle[];
  distFsdpShardAllGather(
    worldSize: number,
    fullDims: number[],
    initData: Float32Array,
  ): NativeTensorHandle[];
  distNcclInfo(): NcclAbiInfo;

  // Layer 1/2: synop-graph
  NativeIrGraph: NativeIrGraphCtor;
  NativeGraphBuilder: new () => NativeGraphBuilderHandle;
  NativeGraphExecutor: NativeGraphExecutorCtor;
  graphRunLoop(
    graph: NativeIrGraphHandle,
    initialState: Float32Array,
    maxSteps: number,
    convergenceTol?: number | null,
  ): LoopExecutionInfo;
  graphBuildMseBackward(
    graph: NativeIrGraphHandle,
    predVal: number,
    targetVal: number,
    enableCheckpointing?: boolean | null,
  ): NativeIrGraphHandle;
  graphEmitX8664Avx2AddKernel(totalElems?: number | null): Buffer;
  graphSymBoundsDemo(name: string, minVal: number, maxVal: number, divisor: number): number[];
  graphListCodegenTargets(): string[];
  graphListAttentionMaskPredicates(): string[];

  // Layer 2: synop-tensor
  tensorEinsum(equation: string, operands: NativeTensorHandle[]): NativeTensorHandle;
  tensorParseEinsumSpec(equation: string, operandRanks: number[]): EinsumSpecInfo;
  tensorContiguousShapeStrides(shape: number[]): ShapeStridesInfo;
  tensorMeta(x: NativeTensorHandle): TensorMetaInfo;
  tensorLinalgTelemetryCounters(): LinalgTelemetryInfo;
  tensorCholesky(a: NativeTensorHandle, upper?: boolean | null): NativeTensorHandle;
  tensorLu(a: NativeTensorHandle): NativeLuResultHandle;
  tensorQr(a: NativeTensorHandle, fullMatrices?: boolean | null): NativeQrResultHandle;
  tensorEigh(a: NativeTensorHandle): NativeEighResultHandle;
  tensorSvd(a: NativeTensorHandle, fullMatrices?: boolean | null): NativeSvdResultHandle;
  tensorSolve(a: NativeTensorHandle, b: NativeTensorHandle): NativeTensorHandle;
  tensorTriangularSolve(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    upper?: boolean | null,
    unitDiagonal?: boolean | null,
  ): NativeTensorHandle;
  tensorInv(a: NativeTensorHandle): NativeTensorHandle;
  tensorPinv(a: NativeTensorHandle, rcond?: number | null): NativeTensorHandle;
  tensorDet(a: NativeTensorHandle): number;
  tensorSlogdet(a: NativeTensorHandle): SlogdetResult;
  tensorMatrixNorm(a: NativeTensorHandle, ord?: number | null): number;
  tensorNuclearNorm(a: NativeTensorHandle): number;
  tensorCond(a: NativeTensorHandle): number;
  tensorMatrixExp(a: NativeTensorHandle): NativeTensorHandle;
  tensorMatrixSqrtSpd(a: NativeTensorHandle, eps?: number | null): NativeMatrixSqrtResultHandle;
  tensorNewtonSchulzOrthogonalize(
    g: NativeTensorHandle,
    steps?: number | null,
    eps?: number | null,
  ): NativeTensorHandle;
  tensorSolveCg(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    maxIters?: number | null,
    rtol?: number | null,
    atol?: number | null,
  ): NativeKrylovResultHandle;
  tensorSolveGmres(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    restartM?: number | null,
    maxIters?: number | null,
    rtol?: number | null,
  ): NativeKrylovResultHandle;
  tensorRandomizedSvd(
    a: NativeTensorHandle,
    targetRank: number,
    oversampling?: number | null,
    powerIterations?: number | null,
    seed?: bigint | null,
  ): NativeSvdResultHandle;
  tensorHutchinsonTrace(
    a: NativeTensorHandle,
    numSamples?: number | null,
    seed?: bigint | null,
  ): number;
  tensorScaledMm(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    scaleA?: number | null,
    scaleB?: number | null,
    outDtype?: string | null,
  ): NativeTensorHandle;
  tensorGroupedMm(
    xPacked: NativeTensorHandle,
    expertWeights: NativeTensorHandle[],
    groupEnds: number[],
    transposeW?: boolean | null,
  ): NativeTensorHandle;
  NativeCsrMatrix: NativeCsrMatrixCtor;
  NativeCooMatrix: new (
    rows: number,
    cols: number,
    rowIndices: number[],
    colIndices: number[],
    values: number[],
  ) => NativeCooMatrixHandle;
  NativeCscMatrix: NativeCscMatrixCtor;
  NativeBsrMatrix: new (
    blockRows: number,
    blockCols: number,
    blockR: number,
    blockC: number,
    rowPtr: number[],
    colIdx: number[],
    blocks: number[],
  ) => NativeBsrMatrixHandle;
  tensorKnnSearch(
    points: NativeTensorHandle,
    queries: NativeTensorHandle,
    k: number,
  ): KnnSearchResult;
  tensorRadiusSearch(
    points: NativeTensorHandle,
    queries: NativeTensorHandle,
    radius: number,
  ): RadiusNeighbor[];
  tensorBallQuery(
    points: NativeTensorHandle,
    queries: NativeTensorHandle,
    radius: number,
    maxSamples: number,
  ): number[][];
  tensorFarthestPointSampling(
    points: NativeTensorHandle,
    numSamples: number,
    startIdx?: number | null,
  ): number[];
  tensorScatterReduce(
    src: NativeTensorHandle,
    dstIndices: number[],
    numDst: number,
    reduce?: string | null,
  ): NativeTensorHandle;
  tensorScatterSoftmax(
    edgeLogits: NativeTensorHandle,
    dstIndices: number[],
    numDst: number,
  ): NativeTensorHandle;

  // Layer 2: synop-io
  ioSerializeSafetensors(
    names: string[],
    tensors: NativeTensorHandle[],
    metaKeys?: string[] | null,
    metaVals?: string[] | null,
  ): Buffer;
  ioDeserializeSafetensors(data: Buffer): NativeSafetensorsBundleHandle;
  ioSaveSafetensors(
    path: string,
    names: string[],
    tensors: NativeTensorHandle[],
    metaKeys?: string[] | null,
    metaVals?: string[] | null,
  ): void;
  ioLoadSafetensors(path: string): NativeSafetensorsBundleHandle;
  ioGgmlConstants(): GgmlConstants;
  ioGgmlTypeToStorageFormat(ggmlType: number): string | null;
  ioGgmlTensorByteLen(ggmlType: number, numel: bigint): number | null;
  NativeGgufWriter: new () => NativeGgufWriterHandle;
  NativeGgufFile: NativeGgufFileCtor;
  NativeMmapFile: NativeMmapFileCtor;
  ioBuildSampleIndices(
    datasetLen: number,
    sampler?: string | null,
    seed?: bigint | null,
    epoch?: bigint | null,
    worldSize?: number | null,
    rank?: number | null,
    shuffle?: boolean | null,
    dropLast?: boolean | null,
  ): number[];
  ioParallelBatchIndices(
    datasetLen: number,
    batchSize?: number | null,
    numWorkers?: number | null,
    dropLast?: boolean | null,
    sampler?: string | null,
    seed?: bigint | null,
    epoch?: bigint | null,
  ): number[][];
  ioMapParallelBatches(
    values: number[],
    scale?: number | null,
    offset?: number | null,
    batchSize?: number | null,
    numWorkers?: number | null,
  ): number[][];

  // Layer 3a: synop-autograd
  NativeTape: new () => NativeTapeHandle;
  NativeAdamW: new (
    params: NativeTensorHandle[],
    lr?: number | null,
    beta1?: number | null,
    beta2?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
    amsgrad?: boolean | null,
  ) => NativeAdamWHandle;
  NativeAdam: new (
    params: NativeTensorHandle[],
    lr?: number | null,
    beta1?: number | null,
    beta2?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
    amsgrad?: boolean | null,
  ) => NativeLrOptimizerHandle;
  NativeSgd: new (
    params: NativeTensorHandle[],
    lr?: number | null,
    momentum?: number | null,
    weightDecay?: number | null,
    nesterov?: boolean | null,
  ) => NativeLrOptimizerHandle;
  NativeRmsprop: new (
    params: NativeTensorHandle[],
    lr?: number | null,
    alpha?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
    momentum?: number | null,
    centered?: boolean | null,
  ) => NativeStepOptimizerHandle;
  NativeAdagrad: new (
    params: NativeTensorHandle[],
    lr?: number | null,
    lrDecay?: number | null,
    weightDecay?: number | null,
    eps?: number | null,
  ) => NativeStepOptimizerHandle;
  NativeAdadelta: new (
    params: NativeTensorHandle[],
    lr?: number | null,
    rho?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
  ) => NativeStepOptimizerHandle;
  NativeNAdam: new (
    params: NativeTensorHandle[],
    lr?: number | null,
    beta1?: number | null,
    beta2?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
    momentumDecay?: number | null,
  ) => NativeStepOptimizerHandle;
  NativeRAdam: new (
    params: NativeTensorHandle[],
    lr?: number | null,
    beta1?: number | null,
    beta2?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
  ) => NativeStepOptimizerHandle;
  NativeLion: new (
    params: NativeTensorHandle[],
    lr?: number | null,
    beta1?: number | null,
    beta2?: number | null,
    weightDecay?: number | null,
  ) => NativeStepOptimizerHandle;
  NativeAdafactor: new (
    params: NativeTensorHandle[],
    lr?: number | null,
    decayRate?: number | null,
    eps1?: number | null,
    clipThreshold?: number | null,
    weightDecay?: number | null,
  ) => NativeAdafactorHandle;
  autogradMuonNewtonSchulz5(
    g: Float32Array,
    rows: number,
    cols: number,
    steps?: number | null,
    eps?: number | null,
  ): Float32Array;
  NativeMuon: new (
    lr?: number | null,
    momentum?: number | null,
    nesterov?: boolean | null,
    nsSteps?: number | null,
    weightDecay?: number | null,
    eps?: number | null,
    matchRmsScale?: boolean | null,
  ) => NativeMuonHandle;
  autogradClipGradNorm(
    grads: NativeTensorHandle[],
    maxNorm: number,
  ): NativeClipGradNormResultHandle;
  NativeGradScaler: new (
    initScale?: number | null,
    growthFactor?: number | null,
    backoffFactor?: number | null,
    growthInterval?: number | null,
  ) => NativeGradScalerHandle;
  NativeGradAccumulator: new () => NativeGradAccumulatorHandle;
  autogradCosineWarmupLr(
    baseLr: number,
    minLr: number,
    warmupSteps: number,
    totalSteps: number,
    step: number,
  ): number;
  autogradStepLr(baseLr: number, stepSize: number, gamma: number, step: number): number;
  autogradMultiStepLr(
    baseLr: number,
    milestones: number[],
    gamma: number,
    step: number,
  ): number;
  autogradExponentialLr(baseLr: number, gamma: number, step: number): number;
  autogradLinearLr(
    baseLr: number,
    startFactor: number,
    endFactor: number,
    totalIters: number,
    step: number,
  ): number;
  autogradPolynomialLr(
    baseLr: number,
    endLr: number,
    totalIters: number,
    power: number,
    step: number,
  ): number;
  autogradOneCycleLr(
    maxLr: number,
    totalSteps: number,
    pctStart: number | null | undefined,
    divFactor: number | null | undefined,
    finalDivFactor: number | null | undefined,
    step: number,
  ): number;
  autogradCosineWarmRestartsLr(
    baseLr: number,
    t0: number,
    tMult: number | null | undefined,
    etaMin: number | null | undefined,
    step: number,
  ): number;
  NativeReduceLrOnPlateau: new (
    initialLr: number,
    factor?: number | null,
    patience?: number | null,
    minLr?: number | null,
  ) => NativeReduceLrOnPlateauHandle;
  NativeDualTensor: NativeDualTensorCtor;

  // Layer 3: synop-nn
  NativeLinear: new (
    inFeatures: number,
    outFeatures: number,
    bias?: boolean | null,
    seed?: bigint | null,
  ) => NativeLinearHandle;
  NativeEmbedding: new (
    vocabSize: number,
    dModel: number,
    seed?: bigint | null,
  ) => NativeEmbeddingHandle;
  NativeRmsNorm: new (dModel: number, eps?: number | null) => NativeUnaryLayerHandle;
  NativeLayerNorm: new (normalizedShape: number, eps?: number | null) => NativeUnaryLayerHandle;
  NativeGroupNorm: new (
    numGroups: number,
    numChannels: number,
    eps?: number | null,
  ) => NativeUnaryLayerHandle;
  NativeConv1D: new (
    inChannels: number,
    outChannels: number,
    kernelSize: number,
    stride?: number | null,
    padding?: number | null,
    dilation?: number | null,
    groups?: number | null,
    bias?: boolean | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeConv2D: new (
    inChannels: number,
    outChannels: number,
    kernelSize: number[],
    stride?: number[] | null,
    padding?: number[] | null,
    dilation?: number[] | null,
    groups?: number | null,
    bias?: boolean | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  nnBuildHelmertBasis(n: number): Float32Array;
  nnDloopStageConfidence(probs: number[], metric?: string | null): number;
  nnRtcBlendPrefixInpaint(
    prevChunk: Float32Array,
    proposedChunk: Float32Array,
    horizon: number,
    actionDim: number,
    committedPrefixLen: number,
    delaySteps: number,
    softMaskDecay?: number | null,
  ): Float32Array;
  nnLatentCycleShiftFrames(
    videoLatent: NativeTensorHandle,
    shiftOffset: number,
    inverse?: boolean | null,
  ): NativeTensorHandle;
  NativeRaonHelmertRadialProjector: new (
    numBranches: number,
    eta?: number | null,
  ) => NativeRaonHelmertRadialProjectorHandle;
  NativeSinkhornKnoppProjector: new (
    numBranches: number,
    iters?: number | null,
  ) => NativeSinkhornKnoppProjectorHandle;
  NativeManifoldHyperConnection: NativeManifoldHyperConnectionCtor;
  NativeMultiHeadAttention: new (
    dModel: number,
    nHeads: number,
    seed?: bigint | null,
  ) => NativeMultiHeadAttentionHandle;
  NativeUniversalAttention: NativeUniversalAttentionCtor;
  NativeSparseAttentionBlock: NativeSparseAttentionBlockCtor;
  NativeLinearAttention: new (
    variant: string,
    dModel: number,
    nHeads: number,
    seed?: bigint | null,
  ) => NativeLinearAttentionHandle;
  NativeUniversalMoeBlock: new (
    dModel: number,
    numRoutedExperts: number,
    topK: number,
    dFfnRouted: number,
    numSharedExperts?: number | null,
    dFfnShared?: number | null,
    latentDim?: number | null,
    seed?: bigint | null,
  ) => NativeUniversalMoeBlockHandle;
  NativeKvCache: new (
    nLayers: number,
    batchSize: number,
    nKvHeads: number,
    maxSeqLen: number,
    headDim: number,
  ) => NativeKvCacheHandle;
  NativeLlamaForCausalLm: new (
    vocabSize: number,
    dModel: number,
    nLayers: number,
    nHeads: number,
    nKvHeads?: number | null,
    dFfn?: number | null,
    ropeTheta?: number | null,
    rmsEps?: number | null,
    seed?: bigint | null,
  ) => NativeLlamaForCausalLmHandle;
  NativeSsmBlock: new (
    dModel: number,
    dState?: number | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeEngramMemoryBlock: new (
    dModel: number,
    dMem: number,
    vocabSize: number,
    ngramOrders?: number[] | null,
    headsPerOrder?: number | null,
    baseBucketsPerHead?: number | null,
    seed?: bigint | null,
  ) => NativeEngramMemoryBlockHandle;
  NativeNoiseFlowScheduler: NativeNoiseFlowSchedulerCtor;
  NativeConditionedDiTBlock: new (
    dModel: number,
    dCond: number,
    nHeads: number,
    dFf?: number | null,
    seed?: bigint | null,
  ) => NativeConditionedDiTBlockHandle;
  NativeDiscreteDiffusionScheduler: NativeDiscreteDiffusionSchedulerCtor;
  NativeMtpModuleChain: new (
    vocabSize: number,
    dModel: number,
    depth?: number | null,
    lossWeight?: number | null,
    seed?: bigint | null,
  ) => NativeDrafterHandle;
  NativeDFlashBlockDiffusionDrafter: new (
    vocabSize: number,
    dModel: number,
    blockLen?: number | null,
    numInjectedLayers?: number | null,
    seed?: bigint | null,
  ) => NativeDrafterHandle;
  NativeDSparkConfidenceDrafter: new (
    vocabSize: number,
    dModel: number,
    lowRank?: number | null,
    maxSteps?: number | null,
    seed?: bigint | null,
  ) => NativeDrafterHandle;
  NativeGraphBatch: new (
    numNodes: number,
    edgeSrc: number[],
    edgeDst: number[],
    nodeGraphId?: number[] | null,
    numGraphs?: number | null,
  ) => NativeGraphBatchHandle;
  NativeGcnConv: new (
    inFeatures: number,
    outFeatures: number,
    seed?: bigint | null,
  ) => NativeGcnConvHandle;
  NativeGatV2Conv: new (
    inDim: number,
    outHeadDim: number,
    numHeads: number,
    negSlope?: number | null,
    seed?: bigint | null,
  ) => NativeGraphLayerHandle;
  NativeGraphSageConv: new (
    inDim: number,
    outDim: number,
    agg?: string | null,
    l2Normalize?: boolean | null,
    seed?: bigint | null,
  ) => NativeGraphLayerHandle;
  NativeGinConv: new (
    inDim: number,
    hiddenDim: number,
    outDim: number,
    initEps?: number | null,
    seed?: bigint | null,
  ) => NativeGraphLayerHandle;
  NativeGraphTransformerGpsBlock: new (
    hiddenSize: number,
    numHeads: number,
    ffnHidden?: number | null,
    seed?: bigint | null,
  ) => NativeGraphLayerHandle;
  NativeLifNeuron: new (
    beta?: number | null,
    threshold?: number | null,
    surrogateAlpha?: number | null,
  ) => NativeTwoInputStepHandle;
  NativePlifNeuron: new (
    numNeurons: number,
    initBeta?: number | null,
    threshold?: number | null,
    surrogate?: string | null,
    surrogateAlpha?: number | null,
    resetMode?: string | null,
  ) => NativeTwoInputStepHandle;
  NativeAlifNeuron: new (
    betaMem?: number | null,
    rhoAdapt?: number | null,
    baseThreshold?: number | null,
    betaAdapt?: number | null,
    resetMode?: string | null,
  ) => NativeThreeInputStepHandle;
  NativeAelifNeuron: new (
    numNeurons: number,
    preset?: string | null,
    surrogate?: string | null,
    surrogateAlpha?: number | null,
  ) => NativeThreeInputStepHandle;
  NativeIzhikevichNeuron: NativeIzhikevichNeuronCtor;
  NativeSpikformerBlock: new (
    hiddenSize: number,
    numHeads: number,
    ffnHidden?: number | null,
    numTimesteps?: number | null,
    beta?: number | null,
    threshold?: number | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeBitPackedSpikeLinear: new (
    inFeatures: number,
    outFeatures: number,
    bias?: boolean | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeEpropLinear: new (
    inFeatures: number,
    outFeatures: number,
    betaMem?: number | null,
    threshold?: number | null,
    seed?: bigint | null,
  ) => NativeEpropLinearHandle;
  NativeStdpSynapse: new (
    inFeatures: number,
    outFeatures: number,
    initWeight?: number | null,
    decayPre?: number | null,
    decayPost?: number | null,
    aPlus?: number | null,
    aMinus?: number | null,
  ) => NativeStdpSynapseHandle;
  NativeActionConditionedDynamics: new (
    dLatent: number,
    dAction: number,
    dCond: number,
    nHeads: number,
    dFf?: number | null,
    withRewardHead?: boolean | null,
    seed?: bigint | null,
  ) => NativeActionConditionedDynamicsHandle;
  NativeContinuousActionHead: new (
    dCond: number,
    dHidden: number,
    horizon: number,
    actionDim: number,
    mode?: string | null,
    limit?: number | null,
    maxDelta?: number | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;

  // Layer 3: synop-vision
  visionRoiAlign2D(
    feat: NativeTensorHandle,
    rois: NativeTensorHandle,
    pooledH: number,
    pooledW: number,
    spatialScale?: number | null,
    samplingRatio?: number | null,
    aligned?: boolean | null,
  ): NativeTensorHandle;
  visionGridSample2D(
    input: NativeTensorHandle,
    grid: NativeTensorHandle,
    nearest?: boolean | null,
    paddingMode?: string | null,
    alignCorners?: boolean | null,
  ): NativeTensorHandle;
  visionBoxIouMatrix(boxes1: number[][], boxes2: number[][]): number[][];
  visionNms2D(boxes: number[][], scores: Float32Array, iouThreshold: number): number[];
  visionGiouLossBoxes(pred: number[][], target: number[][]): number;
  visionWindowPartition2D(x: NativeTensorHandle, windowSize: number): NativeTensorHandle;
  visionWindowReverse2D(
    windows: NativeTensorHandle,
    batch: number,
    height: number,
    width: number,
    channels: number,
    windowSize: number,
  ): NativeTensorHandle;
  visionCyclicShift2D(x: NativeTensorHandle, shiftH: number, shiftW: number): NativeTensorHandle;
  visionFlipNchw(x: NativeTensorHandle, vertical?: boolean | null): NativeTensorHandle;
  visionNormalizeNchw(
    x: NativeTensorHandle,
    mean: Float32Array,
    std: Float32Array,
  ): NativeTensorHandle;
  visionCenterCropNchw(x: NativeTensorHandle, outH: number, outW: number): NativeTensorHandle;
  NativeVisionPipeline: new () => NativeVisionPipelineHandle;
  NativeConvNeXtBlock: new (
    channels: number,
    gridH: number,
    gridW: number,
    kernelSize?: number | null,
    mlpRatio?: number | null,
    layerScaleInit?: number | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeSwinTransformerBlock: new (
    dim: number,
    numHeads: number,
    windowSize: number,
    shiftSize?: number | null,
    mlpRatio?: number | null,
    seed?: bigint | null,
  ) => NativeSwinTransformerBlockHandle;
  NativePatchEmbed2D: new (
    inChans: number,
    embedDim: number,
    patchSize: number,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeVitVisionBlock: new (
    dim: number,
    numHeads: number,
    mlpRatio?: number | null,
    layerScaleInit?: number | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeFeaturePyramidNetwork: new (
    inChannelsList: number[],
    outChannels: number,
    seed?: bigint | null,
  ) => NativeFeaturePyramidNetworkHandle;

  // Layer 3: synop-audio
  audioStft(
    signal: Float32Array,
    nFft: number,
    hopLength: number,
    window?: string | null,
  ): StftResult;
  audioIstft(
    real: Float64Array,
    imag: Float64Array,
    numFrames: number,
    nFft: number,
    hopLength: number,
    window?: string | null,
  ): Float32Array;
  audioMelFilterbank(
    sampleRate: number,
    nFft: number,
    nMels: number,
    fMin?: number | null,
    fMax?: number | null,
    scale?: string | null,
    slaneyNorm?: boolean | null,
  ): Float32Array;
  audioLogMelSpectrogram(
    signal: Float32Array,
    sampleRate?: number | null,
    nFft?: number | null,
    hopLength?: number | null,
    nMels?: number | null,
    eps?: number | null,
  ): NativeTensorHandle;
  audioAmplitudeToDb(
    data: Float32Array,
    kind?: string | null,
    amin?: number | null,
    topDb?: number | null,
  ): Float32Array;
  audioMfcc(
    signal: Float32Array,
    sampleRate?: number | null,
    nFft?: number | null,
    hopLength?: number | null,
    nMels?: number | null,
    nMfcc?: number | null,
    scale?: string | null,
  ): MfccResult;
  audioComputeDeltas(
    feats: Float32Array,
    nFrames: number,
    featDim: number,
    winLength?: number | null,
  ): Float32Array;
  audioGriffinLim(
    magnitude: Float32Array,
    nFrames: number,
    nFft: number,
    hopLength: number,
    nIter?: number | null,
    momentum?: number | null,
    seed?: bigint | null,
  ): Float32Array;
  audioResampleSinc(
    signal: Float32Array,
    origFreq: number,
    newFreq: number,
    lowpassFilterWidth?: number | null,
    rolloff?: number | null,
    kaiserBeta?: number | null,
  ): Float32Array;
  audioMuLawEncode(signal: Float32Array, quantizationChannels?: number | null): number[];
  audioMuLawDecode(codes: number[], quantizationChannels?: number | null): Float32Array;
  NativeSpectrogramController: new (
    nFft?: number | null,
    hopLength?: number | null,
    power?: number | null,
    window?: string | null,
    center?: boolean | null,
    padMode?: string | null,
    normalized?: boolean | null,
  ) => NativeSpectrogramControllerHandle;
  NativeConformerBlock: new (
    dModel: number,
    numHeads: number,
    ffnHidden: number,
    convKernel?: number | null,
    seed?: bigint | null,
  ) => NativeUnaryLayerHandle;
  NativeRnntTransducerModel: new (
    dModel: number,
    jointDim: number,
    vocabSize: number,
    blankId?: number | null,
    seed?: bigint | null,
  ) => NativeRnntTransducerModelHandle;
  NativeResidualVectorQuantizer: new (
    numQuantizers: number,
    codebookSize: number,
    dim: number,
    emaDecay?: number | null,
    seed?: bigint | null,
  ) => NativeResidualVectorQuantizerHandle;
  NativeFsqQuantizer: new (levels: number[]) => NativeFsqQuantizerHandle;

  // Layer 3: synop-3d
  NativeCameraIntrinsics: NativeCameraIntrinsicsCtor;
  threeDGaussianSplatRasterizeFwd(
    means2d: NativeTensorHandle,
    conics: NativeTensorHandle,
    colors: NativeTensorHandle,
    opacities: NativeTensorHandle,
    height: number,
    width: number,
    bgRgb?: number[] | null,
  ): NativeTensorHandle[];
  threeDGaussianSplatRasterizeBwd(
    dImg: NativeTensorHandle,
    means2d: NativeTensorHandle,
    conics: NativeTensorHandle,
    colors: NativeTensorHandle,
    opacities: NativeTensorHandle,
    height: number,
    width: number,
    bgRgb?: number[] | null,
  ): NativeTensorHandle[];
  NativeGaussianSplat3DScene: new (
    numGaussians: number,
    seed?: bigint | null,
  ) => NativeGaussianSplat3DSceneHandle;
  NativeHashGridConfig: new (
    numLevels?: number | null,
    tableSize?: number | null,
    featDim?: number | null,
    baseResolution?: number | null,
    perLevelScale?: number | null,
  ) => NativeHashGridConfigHandle;
  threeDHashGridEncodeFwd(
    coords: NativeTensorHandle,
    table: NativeTensorHandle,
    cfg: NativeHashGridConfigHandle,
  ): NativeTensorHandle;
  threeDHashGridEncodeBwd(
    coords: NativeTensorHandle,
    dOut: NativeTensorHandle,
    cfg: NativeHashGridConfigHandle,
  ): NativeTensorHandle;
  threeDNerfVolumeRenderFwd(
    sigmas: NativeTensorHandle,
    rgbs: NativeTensorHandle,
    deltas: NativeTensorHandle,
    zVals: NativeTensorHandle,
    nRays: number,
    nSamples: number,
    bgRgb?: number[] | null,
  ): NativeTensorHandle[];
  NativeInstantNgpNerfModel: new (
    cfg: NativeHashGridConfigHandle,
    hiddenDim?: number | null,
    seed?: bigint | null,
  ) => NativeInstantNgpNerfModelHandle;
  NativePointNet2SetAbstraction: new (
    numCentroids: number,
    radius: number,
    maxSamples: number,
    coordDim: number,
    inFeatDim: number,
    hiddenDim: number,
    outDim: number,
    seed?: bigint | null,
  ) => NativePointNet2SetAbstractionHandle;

  // Layer 3b: synop-inspect
  inspectScanNonFinite(tensor: NativeTensorHandle): NonFiniteCounts;
  inspectAnalyzeParamSpectral(
    weight: NativeTensorHandle,
    pathId?: number | null,
    seed?: bigint | null,
  ): ParamSpectralInfo;
  inspectAnalyzeParamDistribution(
    weight: NativeTensorHandle,
    pathId?: number | null,
    seed?: bigint | null,
  ): ParamDistributionInfo;
  inspectAnalyzeParamDelta(
    weightA: NativeTensorHandle,
    weightB: NativeTensorHandle,
    pathId?: number | null,
    stepA?: bigint | null,
    stepB?: bigint | null,
    seed?: bigint | null,
  ): ParamDeltaInfo;
  inspectAnalyzeHessianMatrix(
    hessianMatrix: NativeTensorHandle,
    topK?: number | null,
    traceSamples?: number | null,
    seed?: bigint | null,
  ): HessianSpectrumInfo;
  inspectLinearCka(x: NativeTensorHandle, y: NativeTensorHandle, epsGuard?: number | null): number;
  inspectOrthogonalProcrustes(
    x: NativeTensorHandle,
    y: NativeTensorHandle,
    epsGuard?: number | null,
  ): number;
  NativeActivationDistributionProbe: new (
    outlierSigma?: number | null,
    migrationAlpha?: number | null,
    epsGuard?: number | null,
  ) => NativeActivationDistributionProbeHandle;
  NativeGradConflictAnalyzer: new (
    stage?: string | null,
    eps?: number | null,
  ) => NativeGradConflictAnalyzerHandle;
  NativeGradScaleAndSnrAnalyzer: new (eps?: number | null) => NativeGradScaleAndSnrAnalyzerHandle;
  NativeQuantSensitivityForensics: new (
    candidateSchemes: string[],
    fallbackDtype: string,
    minSafeSqnrDb?: number | null,
  ) => NativeQuantSensitivityForensicsHandle;
  inspectAnalyzeAttentionWeights(attnProbs: NativeTensorHandle): AttentionForensicsInfo;
  inspectAnalyzeMoeRouting(expertTokenCounts: bigint[]): MoeRoutingForensicsInfo;
  inspectAnalyzeSpikeRates(spikes: NativeTensorHandle): SpikeForensicsInfo;
  inspectAnalyzeLogitEntropy(
    logits: NativeTensorHandle,
    overflowLogitThreshold?: number | null,
    lowEntropyRatioThreshold?: number | null,
    highEntropyRatioThreshold?: number | null,
  ): LogitEntropyForensicsInfo;
  NativeOnlineWelfordState: new () => NativeOnlineWelfordStateHandle;
  NativeTelemetryCollector: new (maxSamples?: number | null) => NativeTelemetryCollectorHandle;
  NativeInspectReport: new (stepIndex: bigint) => NativeInspectReportHandle;
  NativeActiveSessionRegistry: new () => NativeActiveSessionRegistryHandle;

  // Layer 3b: synop-inspect Deep Diagnostics Suite
  diagJacobianExactMatrix(
    jacRowMajor: number[],
    outDim: number,
    inDim: number,
  ): JacobianSpectrumInfo;
  diagJacobianMatrixFree(
    inDim: number,
    outDim: number,
    jvpFn: (v: number[]) => readonly number[] | Float64Array | Float32Array,
    vjpFn: (u: number[]) => readonly number[] | Float64Array | Float32Array,
    config?: JacobianLensConfigInput | null,
  ): JacobianSpectrumInfo;
  diagJacobianDynamicalIsometry(
    layers: readonly NativeDynamicalIsometryLayerSpec[],
    config?: JacobianLensConfigInput | null,
  ): DynamicalIsometryProfileInfo;
  diagJacobianSensitivity(
    jacRowMajor: number[],
    outDim: number,
    inDim: number,
    topK?: number | null,
  ): SensitivityMapInfo;
  diagGradCheckScalar(
    x: number[],
    analyticGrad: number[],
    fFn: (x: number[]) => number,
    config?: GradCheckConfigInput | null,
  ): GradCheckReportInfo;
  diagGradCheckJacobian(
    x: number[],
    outDim: number,
    analyticJacRowMajor: number[],
    fVecFn: (x: number[]) => readonly number[] | Float64Array | Float32Array,
    config?: GradCheckConfigInput | null,
  ): GradCheckReportInfo;
  diagGradCheckAdjoint(
    inDim: number,
    outDim: number,
    jvpFn: (v: number[]) => readonly number[] | Float64Array | Float32Array,
    vjpFn: (u: number[]) => readonly number[] | Float64Array | Float32Array,
    config?: GradCheckConfigInput | null,
  ): AdjointCheckReportInfo;
  diagGradCheckHessianSymmetry(
    dim: number,
    hvpFn: (v: number[]) => readonly number[] | Float64Array | Float32Array,
    config?: GradCheckConfigInput | null,
  ): HessianSymmetryReportInfo;
  diagGradCheckGradgrad(
    x: number[],
    v: number[],
    analyticHvp: number[],
    gradFn: (x: number[]) => readonly number[] | Float64Array | Float32Array,
    config?: GradCheckConfigInput | null,
  ): GradCheckReportInfo;
  diagGradCheckDeterminism(
    evalFn: () => readonly number[] | Float64Array | Float32Array,
    config?: GradCheckConfigInput | null,
  ): DeterminismCheckReportInfo;
  diagTensorNorms(
    data: Float32Array | Float64Array | readonly number[],
    rows?: number | null,
    cols?: number | null,
    powerIters?: number | null,
  ): TensorNormMetricsInfo;
  NativeNormChecker: new (config?: NormCheckerConfigInput | null) => NativeNormCheckerHandle;
  NativeDiagnosticsSuite: new (
    modelName: string,
    normConfig?: NormCheckerConfigInput | null,
    jacConfig?: JacobianLensConfigInput | null,
    gradConfig?: GradCheckConfigInput | null,
  ) => NativeDiagnosticsSuiteHandle;

  // Layer 4: synop-model
  NativeHfConfig: NativeHfConfigCtor;
  NativeArchitectureRegistry: NativeArchitectureRegistryCtor;
  NativeTokenizer: NativeTokenizerCtor;
  modelModalityRequiresFp32Coords(kind: string): boolean;
  modelModalityHash(
    kind: string,
    codecId: number,
    shape: number[],
    dtypeName: string,
    rawBytes: Buffer,
  ): Buffer;
  modelBlake2B256(data: Buffer, personalization?: Buffer | null): Buffer;
  modelPrecisionScopeFromDtype(forwardDtype: string): PrecisionScopeInfo;
  modelAllQuantRecipePresets(): string[];
  NativeActionSafetyBounds: new (
    lower: Float32Array,
    upper: Float32Array,
    maxAbsDelta?: number | null,
  ) => NativeActionSafetyBoundsHandle;
  NativeAdapterLayerWeights: NativeAdapterLayerWeightsCtor;
  NativePathGlobMatcher: new (pattern: string) => NativePathGlobMatcherHandle;
  NativeParamTransform: NativeParamTransformCtor;

  // Layer 5: synop-serve
  serveMonotonicNowNs(): bigint;
  NativeSamplingParams: NativeSamplingParamsCtor;
  NativeStopCriteriaEvaluator: new (
    eosTokenIds: number[],
    maxNewTokens: number,
    minNewTokens?: number | null,
    stopSequences?: number[][] | null,
  ) => NativeStopCriteriaEvaluatorHandle;
  NativeStatelessTokenSampler: new (seed?: bigint | null) => NativeStatelessTokenSamplerHandle;
  serveApplyNoRepeatNgram(
    logits: Float32Array,
    historyTokens: number[],
    ngramSize: number,
  ): Float32Array;
  NativeGrammarBitmaskFsm: NativeGrammarBitmaskFsmCtor;
  NativeKvBlockQuantDesc: NativeKvBlockQuantDescCtor;
  NativePagedKvPool: new (
    quantDesc: NativeKvBlockQuantDescHandle,
    totalBlocks: number,
  ) => NativePagedKvPoolHandle;
  NativePrefixRadixCache: new (
    pool: NativePagedKvPoolHandle,
    quantDesc: NativeKvBlockQuantDescHandle,
    maxCachedPages: number,
  ) => NativePrefixRadixCacheHandle;
  NativeKvCacheManager: new (
    pool: NativePagedKvPoolHandle,
    quantDesc: NativeKvBlockQuantDescHandle,
  ) => NativeKvCacheManagerHandle;
  NativeContinuousBatchScheduler: new (
    maxQueueDepth?: number | null,
    defaultTenantQuota?: number | null,
  ) => NativeContinuousBatchSchedulerHandle;
  NativeDecodeGraphBucketRunner: new (
    buckets?: number[] | null,
  ) => NativeDecodeGraphBucketRunnerHandle;
  NativeByteVocabDetokenizer: new (
    vocabBytes: Buffer[],
    specialIds?: number[] | null,
  ) => NativeByteVocabDetokenizerHandle;
  NativeAdmissionGovernanceController: new (
    maxConcurrent?: number | null,
    maxQueued?: number | null,
    maxKvUtilReject?: number | null,
  ) => NativeAdmissionGovernanceControllerHandle;
  NativeOffloadedSparseKvPrefetcher: new (
    blockTokens?: number | null,
    headDim?: number | null,
    hbmCacheCapacityPages?: number | null,
  ) => NativeOffloadedSparseKvPrefetcherHandle;
  NativePagedStatePool: new (maxSlots: number) => NativePagedStatePoolHandle;
  NativePreemptionCoordinator: new (
    policy?: string | null,
    swapRecomputeTokenThreshold?: number | null,
    watermarkPages?: number | null,
  ) => NativePreemptionCoordinatorHandle;
  NativeLockFreeHdrHistogram: new () => NativeLockFreeHdrHistogramHandle;
  NativeLiveTelemetrySidecar: new (
    seed?: bigint | null,
    samplingRatePpm?: number | null,
  ) => NativeLiveTelemetrySidecarHandle;
  serveScoreDecisionCandidates(
    rawLogScores: number[],
    temperature: number,
    ordinalLevels?: number[] | null,
  ): DecisionScoreInfo;
  serveComputeCalibrationMetrics(
    probsFlat: number[],
    numSamples: number,
    numClasses: number,
    targets: number[],
    numBins: number,
  ): CalibrationMetricsInfo;
  serveFitTemperatureNewton(
    logitsFlat: number[],
    numSamples: number,
    numClasses: number,
    targets: number[],
    maxIters?: number | null,
  ): number;
  serveEvaluateEscalationGate(
    probs: number[],
    minConfidence: number,
    minMargin: number,
    maxNormalizedEntropy: number,
  ): EscalationGateResult;
  serveRecurrentKvEffectiveSlots(mode: string, maxLoops: number): number;
  serveSubcubicDyadicEvictionOrder(numGroups: number): number[];

  // Layer 6: synop-framework
  NativeTrainConfig: new (
    maxSteps?: number | null,
    gradAccumSteps?: number | null,
    learningRate?: number | null,
    maxGradNorm?: number | null,
    seed?: bigint | null,
    logEvery?: number | null,
    evalEvery?: number | null,
    checkpointEvery?: number | null,
    weightSyncEvery?: number | null,
  ) => NativeTrainConfigHandle;
  NativeGradAccumController: new (accumSteps: number) => NativeGradAccumControllerHandle;
  frameworkClipGradNormL2(grads: Float32Array, maxNorm: number): ClipL2Result;
  frameworkDepthLadderSchedule(maxLoops: number, mode?: string | null): number[][];
  frameworkDepthDistillationStep(
    studentLogits: number[],
    teacherLogits: number[],
    studentDepth?: number | null,
    teacherDepth?: number | null,
    maxLoops?: number | null,
    temperature?: number | null,
    mode?: string | null,
    divergence?: string | null,
    jsdBeta?: number | null,
    skewAlpha?: number | null,
    klWeight?: number | null,
    ceWeight?: number | null,
    anchorKlWeight?: number | null,
    anchorLogits?: number[] | null,
    targetToken?: number | null,
  ): DepthDistillationStepResult;
  frameworkMeanFlowStep(
    uPred: number[],
    vT: number[],
    jvpDuDt: number[],
    r: number,
    t: number,
    adaptiveP?: number | null,
    adaptiveC?: number | null,
    jvpClipNorm?: number | null,
  ): MeanFlowStepResult;
  frameworkShortcutScfmStep(
    s2d: number[],
    s1: number[],
    s2: number[],
    t: number,
    stepSizeD: number,
    sBase?: number[] | null,
    vTrue?: number[] | null,
    cumulativeTarget?: number[] | null,
    scWeight?: number | null,
    fmWeight?: number | null,
    cumulativeWeight?: number | null,
  ): NativeShortcutScfmStepResult;
  NativeInMemoryCheckpointStore: new () => NativeInMemoryCheckpointStoreHandle;
  NativeHistoryCallback: new () => NativeHistoryCallbackHandle;
  NativeCallbackChain: new () => NativeCallbackChainHandle;

  // Layer 6: synop::rl
  rlGrpoAdvantages(
    groupIds: bigint[],
    rewards: Float32Array,
    scaleByStd?: boolean | null,
    eps?: number | null,
  ): Float32Array;
  rlRlooAdvantages(groupIds: bigint[], rewards: Float32Array): Float32Array;
  rlGaeAdvantages(
    rewards: Float32Array,
    values: Float32Array,
    dones: boolean[],
    lastValue?: number | null,
    gamma?: number | null,
    gaeLambda?: number | null,
    normalize?: boolean | null,
  ): GaeResult;
  rlMonteCarloReturns(
    rewards: Float32Array,
    dones: boolean[],
    gamma?: number | null,
  ): Float32Array;
  rlNStepTdTargets(
    rewards: Float32Array,
    dones: boolean[],
    bootstrapValues: Float32Array,
    gamma?: number | null,
    nStep?: number | null,
  ): Float32Array;
  rlKlDivergence(logPi: number, logRef: number, klKind?: string | null): number;
  rlPpoClipLoss(
    newLogProbs: Float32Array,
    oldLogProbs: Float32Array,
    advantages: Float32Array,
    clipLow?: number | null,
    clipHigh?: number | null,
    entropyCoef?: number | null,
    refLogProbs?: Float32Array | null,
    klCoef?: number | null,
    klKind?: string | null,
  ): PpoClipLossResult;
  rlDpoLoss(
    policyChosenLogp: Float32Array,
    policyRejectedLogp: Float32Array,
    refChosenLogp?: Float32Array | null,
    refRejectedLogp?: Float32Array | null,
    beta?: number | null,
    kind?: string | null,
    labelSmoothing?: number | null,
    simpoGamma?: number | null,
  ): DpoLossResult;
  rlSftMaskedCeLoss(tokenLogProbs: Float32Array, lossMask: boolean[]): ScalarGradResult;
  rlKtoLoss(
    policyLogp: Float32Array,
    refLogp: Float32Array,
    desirable: boolean[],
    beta?: number | null,
    desirableWeight?: number | null,
    undesirableWeight?: number | null,
  ): ScalarGradResult;
  rlOrpoLoss(
    chosenAvgLogp: Float32Array,
    rejectedAvgLogp: Float32Array,
    lam?: number | null,
  ): PreferenceMarginResult;
  rlBradleyTerryRewardLoss(
    chosenScores: Float32Array,
    rejectedScores: Float32Array,
    margin?: number | null,
  ): PreferenceMarginResult;
  rlOpdDivergenceLossEx(
    studentLogProbs: Float32Array,
    teacherLogProbs: Float32Array,
    weights?: Float32Array | null,
    kind?: string | null,
    beta?: number | null,
    alpha?: number | null,
  ): OpdDivergenceResult;
  rlOpdHybridAdvantage(
    studentLogProbs: Float32Array,
    teacherLogProbs: Float32Array,
    rlAdvantage: number,
    rlWeight?: number | null,
    opdWeight?: number | null,
  ): Float32Array;
  rlDmdScoreMatchingGrad(
    xFake: Float32Array,
    realScorePred: Float32Array,
    fakeScorePred: Float32Array,
    timestepWeight?: number | null,
    normalize?: boolean | null,
  ): ScalarGradResult;
  rlDmd2GanCriticLoss(realLogits: Float32Array, fakeLogits: Float32Array): number;
  rlDmd2GanGeneratorLoss(fakeLogits: Float32Array): number;
  rlDmdRegressionAnchorLoss(
    xFake: Float32Array,
    xAnchor: Float32Array,
    weight?: number | null,
  ): ScalarGradResult;
  rlFakeScoreDenoisingLoss(
    fakeScorePred: Float32Array,
    target: Float32Array,
    weight?: number | null,
  ): number;
  rlScmConsistencyLoss(
    predT: Float32Array,
    targetTMinusDt: Float32Array,
    huberC?: number | null,
    weight?: number | null,
  ): ScalarGradResult;
  rlDdpoFlowGrpoLoss(
    newStepLogProbs: Float32Array,
    oldStepLogProbs: Float32Array,
    advantage: number,
    refStepLogProbs?: Float32Array | null,
    stepWeights?: Float32Array | null,
    clipLow?: number | null,
    clipHigh?: number | null,
    klBeta?: number | null,
    klKind?: string | null,
  ): PolicyStepLossResult;
  rlDiffusionDpoLoss(
    modelPredW: Float32Array,
    targetW: Float32Array,
    refPredW: Float32Array,
    modelPredL: Float32Array,
    targetL: Float32Array,
    refPredL: Float32Array,
    beta?: number | null,
  ): DiffusionDpoResult;
  rlReflDirectRewardLoss(
    rewardScore: number,
    rewardScale: number,
    modelPred: Float32Array,
    anchorPred?: Float32Array | null,
    anchorWeight?: number | null,
  ): ScalarGradResult;
  rlVideoTemporalConsistencyLoss(
    frameLatents: Float32Array[],
    firstOrderWeight?: number | null,
    flickerWeight?: number | null,
  ): number;
  rlRvqMultiCodebookGrpoLoss(
    newTextLp: Float32Array,
    oldTextLp: Float32Array,
    newCbLps: Float32Array[],
    oldCbLps: Float32Array[],
    textWeight: number,
    codebookWeights: number[],
    advantage: number,
    refTextLp?: Float32Array | null,
    refCbLps?: Float32Array[] | null,
    clipLow?: number | null,
    clipHigh?: number | null,
    klBeta?: number | null,
    klKind?: string | null,
  ): PolicyStepLossResult;
  rlAudioTextAlignmentLoss(
    spans: AlignmentSpanInput[],
    minFramesPerTok?: number | null,
    maxFramesPerTok?: number | null,
  ): number;
  rlSacCriticLoss(
    qPred: Float32Array,
    qTarget: Float32Array,
    isWeights?: Float32Array | null,
  ): ScalarGradResult;
  rlSacActorLoss(logProbs: Float32Array, minQValues: Float32Array, alpha: number): number;
  rlSacAlphaLoss(
    logAlpha: number,
    logProbs: Float32Array,
    targetEntropy: number,
  ): SacAlphaResult;
  rlTd3ActorLoss(q1Values: Float32Array): number;
  rlDoubleDqnHuberLoss(
    qTaken: Float32Array,
    targets: Float32Array,
    delta?: number | null,
    isWeights?: Float32Array | null,
  ): ScalarGradResult;
  rlCqlConservativePenalty(
    qAllActions: Float32Array[],
    qDataset: Float32Array,
    cqlAlpha?: number | null,
  ): number;
  rlIqlExpectileLoss(qValues: Float32Array, vValues: Float32Array, tau?: number | null): number;
  rlDreamerLambdaReturns(
    rewards: Float32Array,
    values: Float32Array,
    continues: Float32Array,
    gamma?: number | null,
    gaeLambda?: number | null,
  ): Float32Array;
  rlWorldDynamicsKlLoss(
    postLogProbs: Float32Array,
    priorLogProbs: Float32Array,
    freeBits?: number | null,
  ): number;
  rlSymlog(x: number): number;
  rlSymexp(x: number): number;
  rlCalibratedDecisionLoss(
    candidateLogits: number[],
    targetClass: number,
    rule: string,
    klCoef: number,
    temperature: number,
    refLogits?: number[] | null,
  ): CalibratedLossResult;
  rlRlcdReward(probs: number[], targetClass: number, rule: string): number;
  rlPpoClipLossMasked(
    newLogp: Float32Array,
    oldLogp: Float32Array,
    advantages: Float32Array,
    mask: Float32Array,
    clipEps: number,
    entropyCoef?: number | null,
    refLogp?: Float32Array | null,
    klCoef?: number | null,
    klKind?: string | null,
  ): MaskedPolicyLossResult;
  rlCispoLossMasked(
    newLogp: Float32Array,
    oldLogp: Float32Array,
    advantages: Float32Array,
    mask: Float32Array,
    clipEpsLow: number,
    clipEpsHigh: number,
    refLogp?: Float32Array | null,
    klCoef?: number | null,
    klKind?: string | null,
  ): MaskedPolicyLossResult;
  rlGspoLossMasked(
    newLogp: Float32Array,
    oldLogp: Float32Array,
    advantages: Float32Array,
    mask: Float32Array,
    seqLens: number[],
    clipEps: number,
    refLogp?: Float32Array | null,
    klCoef?: number | null,
    klKind?: string | null,
  ): MaskedPolicyLossResult;
  rlGrpoGuardRegulatedRatio(
    groupLogRatios: number[],
    targetStd?: number | null,
    varianceEps?: number | null,
    epsLow?: number | null,
    epsHigh?: number | null,
    centerLogRatios?: boolean | null,
    alwaysNormalize?: boolean | null,
  ): GrpoGuardRatioResult;
  rlNegativeWerReward(referenceWords: string[], hypothesisWords: string[]): number;
  rlReinflowStepLoss(
    mu: number[][],
    logSigma: number[][],
    nextActions: number[][],
    oldLogProb: number,
    advantage: number,
    refLogProb?: number | null,
    clipLow?: number | null,
    clipHigh?: number | null,
    entropyCoef?: number | null,
    klBeta?: number | null,
    klKind?: string | null,
    minLogSigma?: number | null,
    maxLogSigma?: number | null,
  ): ReinFlowStepResult;
  rlFqlStep(
    input: FqlStepInputObj,
    gamma?: number | null,
    alphaDistill?: number | null,
    bcWeight?: number | null,
    criticWeight?: number | null,
    actorWeight?: number | null,
  ): FqlStepResult;
  NativeUniformReplayBuffer: new (
    capacity: number,
    seed?: bigint | null,
  ) => NativeUniformReplayBufferHandle;
  NativePrioritizedReplayBuffer: new (
    capacity: number,
    alpha?: number | null,
    beta?: number | null,
    seed?: bigint | null,
  ) => NativePrioritizedReplayBufferHandle;

  // ============================================================================
  // Interop Axis 1: synop-translate Central Hub Transpiler & Equivalence Oracle
  // ============================================================================
  translateSupportedDialects(): string[];
  translateSupportedHfFamilies(): string[];
  translateIngestHfConfigJson(configJson: string, modelName?: string | null): string;
  translatePurifyAndVerifyJson(irJson: string): string;
  translateTranspileIrJson(irJson: string, target: string): string;
  translateTranspileHfConfigJson(
    configJson: string,
    target: string,
    modelName?: string | null,
  ): string;
  translateWeaveAllJson(irJson: string): string;
  translateBuildWeightRemapPlanJson(irJson: string, target: string): string;
  translateTranspose2dF32(data: Float32Array, rows: number, cols: number): Float32Array;
  translateTransposeOihwToHwioF32(
    data: Float32Array,
    o: number,
    i: number,
    kh: number,
    kw: number,
  ): Float32Array;
  translateTransposeHwioToOihwF32(
    data: Float32Array,
    kh: number,
    kw: number,
    i: number,
    o: number,
  ): Float32Array;
  translateSplitFusedQkvF32(
    data: Float32Array,
    qDim: number,
    kDim: number,
    vDim: number,
    inDim: number,
  ): Float32Array[];
  translateFuseQkvF32(
    q: Float32Array,
    k: Float32Array,
    v: Float32Array,
    qDim: number,
    kDim: number,
    vDim: number,
    inDim: number,
  ): Float32Array;
  translateRopeInterleavedToHalfF32(
    data: Float32Array,
    numHeads: number,
    headDim: number,
    inDim: number,
  ): Float32Array;
  translateRopeHalfToInterleavedF32(
    data: Float32Array,
    numHeads: number,
    headDim: number,
    inDim: number,
  ): Float32Array;
  translateVerifyEquivalenceF32(
    sourceOut: Float32Array,
    targetOut: Float32Array,
    rtol?: number | null,
    atol?: number | null,
  ): string;
  translateCertifyModelHubJson(
    irJson: string,
    batchDims?: number[] | null,
    seed?: number | null,
  ): string;
  translateListCanonicalRewriteOps(): string[];
  translateResolveCanonicalOp(sourceDialect: string, symbol: string): string | null;
  translateSymbolThroughHubJson(
    sourceDialect: string,
    symbol: string,
    targetDialect: string,
  ): string | null;
  translateKwargThroughHubJson(
    sourceDialect: string,
    canonicalOp: string,
    kwarg: string,
    targetDialect: string,
  ): string;
  translateDialectPreambleJson(targetDialect: string): string;
}

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));

const addonCandidates = [
  path.resolve(__dirname, "..", "..", "synop_node.node"),
  path.resolve(__dirname, "..", "synop_node.node"),
];

let loaded: SynopNativeAddon | null = null;
let lastErr: unknown = null;
for (const candidate of addonCandidates) {
  try {
    loaded = require(candidate) as SynopNativeAddon;
    break;
  } catch (err) {
    lastErr = err;
  }
}

if (loaded === null) {
  throw new Error(
    `Failed to load SynOP Node-API v9 native addon from ${addonCandidates.join(", ")}: ${String(lastErr)}`,
  );
}

export const native: SynopNativeAddon = loaded;
