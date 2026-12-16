import type {
  ComputeDispatchInfo,
  HierarchicalExchangeInfo,
  LoopExecutionInfo,
  NativeDeviceMeshHandle,
  NativeIrGraphHandle,
  NativeLossGradResultHandle,
  NativeMagiSparsePlanHandle,
  NativeTensorHandle,
  PassReportInfo,
  StageScheduleResult,
} from "./native.js";

// ============================================================================
// Foundation (#1 synop-dtype & #2 synop-opschema) DTOs
// ============================================================================

export interface Complex128Pair {
  re: number;
  im: number;
}

export interface FloatSpecLimitsInfo {
  totalBits: number;
  minExponent: number;
  maxExponent: number;
  minNormalBits: number;
  maxFiniteBits: number;
  lowestFiniteBits: number;
  minSubnormalBits?: number | null;
  posInfBits?: number | null;
  negInfBits?: number | null;
  canonicalNanBits?: number | null;
  maxFiniteF32: number;
  minNormalF32: number;
  defaultRounding: string;
}

export interface DTypeCodecCatalog {
  complex32Bytes: number;
  complex64Bytes: number;
  complex128Bytes: number;
  complex256Bytes: number;
  ggufQ40BlockBytes: number;
  ggufQ80BlockBytes: number;
  ggufQ4KBlockBytes: number;
  ggufQ5KBlockBytes: number;
  ggufQ6KBlockBytes: number;
  ggufIq2XxsBlockBytes: number;
  ggufIq4NlBlockBytes: number;
  dtypeTagBytes: number;
  storageFormatTagBytes: number;
}

export interface OpDetailsInfo {
  name: string;
  qualifiedName: string;
  domain: string;
  adjointPolicy: string;
  args: string[];
  returns: string[];
  doc: string;
}

export interface OpSchemaSlotCatalog {
  schemaAbiVersion: number;
  coreOpTableLen: number;
  coreOpSlotsLen: number;
  activeSlotCount: number;
  pathIdBytes: number;
  regionIdBytes: number;
  shardingSpecIdBytes: number;
  symDimIdBytes: number;
  aliasGroupIdBytes: number;
}

// ============================================================================
// Layer 0 (synop-hal) DTOs
// ============================================================================

export interface PjrtBufferTypes {
  f32: number;
  f16: number;
  bf16: number;
  u8: number;
}

// ============================================================================
// Layer 1 (synop-compute) Result Handles & DTOs
// ============================================================================

export interface NativePairLossGradResultHandle {
  readonly loss: number;
  grad1(): NativeTensorHandle;
  grad2(): NativeTensorHandle;
}

export interface NativeTripletLossGradResultHandle {
  readonly loss: number;
  gradAnchor(): NativeTensorHandle;
  gradPositive(): NativeTensorHandle;
  gradNegative(): NativeTensorHandle;
}

export interface NativeBitpackedSpikeMatmulResultHandle {
  output(): NativeTensorHandle;
  readonly activeSpikes: number;
}

export interface NativeConvBwdResultHandle {
  dx(): NativeTensorHandle;
  dw(): NativeTensorHandle;
  db(): NativeTensorHandle | null;
}

export interface NativeLifStepExBwdResultHandle {
  dx(): NativeTensorHandle;
  dvPrev(): NativeTensorHandle;
  dbeta(): Float32Array;
}

export interface FftComplexResult {
  real: Float64Array;
  imag: Float64Array;
}

export interface LogSemiringDpScanResult {
  scores: Float32Array;
  backpointers: number[];
}

export interface SampleGumbelMaxResult {
  token: number;
  score: number;
}

export interface Msa2WindowKlLossResult {
  klLoss: number;
  meanSharedLse: number;
}

export interface EligibilityTraceUpdateResult {
  ePre: Float32Array;
  elig: Float32Array;
  dwAccum: Float32Array;
}

// ============================================================================
// Layer 1.5 (synop-dist) Handles, Ctors & DTOs
// ============================================================================

export interface NativePlacementHandle {
  readonly kind: string;
  readonly shardDim: number | null;
  equals(other: NativePlacementHandle): boolean;
  repr(): string;
}

export interface NativePlacementCtor {
  shard(dim: number): NativePlacementHandle;
  replicate(): NativePlacementHandle;
  partial(reduceOp?: string | null): NativePlacementHandle;
}

export interface NativeDTensorSpecHandle {
  readonly globalShape: number[];
  readonly dtype: string;
  placements(): NativePlacementHandle[];
  localPaddedShape(mesh: NativeDeviceMeshHandle): number[];
}

export interface NativeDTensorHandle {
  readonly globalShape: number[];
  readonly dtype: string;
  readonly localBytesPerRank: number;
  spec(): NativeDTensorSpecHandle;
  placements(): NativePlacementHandle[];
  localShards(): NativeTensorHandle[];
  redistribute(targetPlacements: NativePlacementHandle[]): NativeDTensorHandle;
}

export interface NativeDTensorCtor {
  distribute(
    mesh: NativeDeviceMeshHandle,
    globalTensor: NativeTensorHandle,
    placements: NativePlacementHandle[],
  ): NativeDTensorHandle;
}

export interface NativePipelineSchedule1F1BHandle {
  stageSchedule(stageIdx: number): StageScheduleResult;
}

export interface FragmentCausalBoundInfo {
  docId: number;
  qLocalStart: number;
  qLen: number;
  kLocalStart: number;
  kLen: number;
  causalOffset: number;
  maxNeededKExclusive: number;
}

export interface SeqChunkSliceInfo {
  docId: number;
  docOffset: number;
  len: number;
  globalStart: number;
  flopWeight: bigint;
}

export interface NativeMagiSparseCpEngineHandle {
  readonly blockTokens: number;
  readonly topKBlocks: number;
}

export interface NativeColwiseParallelLinearHandle {
  readonly outFeaturesLocal: number;
  forward(inputs: NativeTensorHandle[]): NativeTensorHandle[];
}

export interface NativeColwiseParallelLinearCtor {
  fromFullWeight(
    mesh: NativeDeviceMeshHandle,
    tpDimName: string,
    wFull: Float32Array,
    outFeatures: number,
    inFeatures: number,
    sequenceParallelInput?: boolean | null,
  ): NativeColwiseParallelLinearHandle;
}

export interface NativeRowwiseParallelLinearHandle {
  readonly inFeaturesLocal: number;
  forward(shardedInputs: NativeTensorHandle[]): NativeTensorHandle[];
}

export interface NativeRowwiseParallelLinearCtor {
  fromFullWeight(
    mesh: NativeDeviceMeshHandle,
    tpDimName: string,
    wFull: Float32Array,
    outFeatures: number,
    inFeatures: number,
    sequenceParallelOutput?: boolean | null,
  ): NativeRowwiseParallelLinearHandle;
}

export interface NativeTensorParallelMlpHandle {
  forward(inputs: NativeTensorHandle[]): NativeTensorHandle[];
}

export interface NativeTensorParallelMlpCtor {
  fromFullWeights(
    mesh: NativeDeviceMeshHandle,
    tpDimName: string,
    w1Full: Float32Array,
    w2Full: Float32Array,
    hiddenDim: number,
    ffnDim: number,
    sequenceParallel?: boolean | null,
  ): NativeTensorParallelMlpHandle;
}

export interface NativeRingAttentionCpHandle {
  forward(
    qChunks: NativeTensorHandle[],
    kChunks: NativeTensorHandle[],
    vChunks: NativeTensorHandle[],
  ): NativeTensorHandle[];
}

export interface NativeUlyssesAllToAllCpHandle {
  forward(
    qChunks: NativeTensorHandle[],
    kChunks: NativeTensorHandle[],
    vChunks: NativeTensorHandle[],
  ): NativeTensorHandle[];
}

export interface MoeRouteEntry {
  expertId: number;
  weight: number;
}

export interface NativeMoEAllToAllDispatcherHandle {
  forward(
    tokensPerRank: NativeTensorHandle[],
    topkRoutesPerRank: MoeRouteEntry[][][],
  ): NativeTensorHandle[];
}

export interface NativeMoEAllToAllDispatcherCtor {
  fromAllExpertWeights(
    mesh: NativeDeviceMeshHandle,
    epDimName: string,
    expertWeights: Float32Array[],
    hiddenDim: number,
  ): NativeMoEAllToAllDispatcherHandle;
}

export interface LatentEpCommStatsInfo {
  dModel: number;
  dLatent: number;
  standardPayloadBytesPerRank: number;
  latentPayloadBytesPerRank: number;
  compressionRatio: number;
}

export interface NativeLatentMoEForwardResultHandle {
  outputs(): NativeTensorHandle[];
  readonly stats: LatentEpCommStatsInfo;
}

export interface NativeLatentMoEAllToAllDispatcherHandle {
  readonly dLatent: number;
  forward(
    tokensPerRank: NativeTensorHandle[],
    topkRoutesPerRank: MoeRouteEntry[][][],
  ): NativeLatentMoEForwardResultHandle;
}

export interface NativeFullyShardConfigHandle {
  readonly prefetchDepth: number;
  readonly coalesceAllGather: boolean;
  readonly coalesceReduceScatter: boolean;
  readonly reshardAfterForward: boolean;
  readonly cpuOffload: boolean;
}

export interface Fsdp2StepTelemetryInfo {
  allGatherLaunches: number;
  reduceScatterLaunches: number;
  hsdpAllReduceLaunches: number;
  coalescedAgBuckets: number;
  coalescedRsBuckets: number;
  forwardPrefetchedUnits: number;
  backwardPrefetchedUnits: number;
  backwardAllGathersSkippedZero2: number;
  overlappedReduceScatters: number;
  permanentDeviceBytesPerRank: number;
  permanentHostOffloadBytesPerRank: number;
  peakUnshardedBytesPerRank: number;
  deviceResidentZeroHostCopy: boolean;
  stepElapsedMs: number;
}

export interface NativeFullyShardedModelHandle {
  shardMlpUnit(
    name: string,
    hiddenDim: number,
    ffnDim: number,
    w1Init: Float32Array,
    w2Init: Float32Array,
    cfg: NativeFullyShardConfigHandle,
  ): void;
  readonly numUnits: number;
  readonly isHsdp2D: boolean;
  readonly permanentDeviceBytesPerRank: number;
  readonly permanentHostOffloadBytesPerRank: number;
  finalizeRoot(): void;
  lastTelemetry(): Fsdp2StepTelemetryInfo;
}

export interface NativeFsdpShardedParamHandle {
  readonly shardNumel: number;
  readonly fullNumel: number;
  readonly perRankPermanentBytes: number;
  allGatherFull(): NativeTensorHandle[];
}

export interface NativeFsdpShardedParamCtor {
  fromF32Slice(
    worldSize: number,
    fullDims: number[],
    initData: Float32Array,
  ): NativeFsdpShardedParamHandle;
}

export interface NativeCommStreamPoolHandle {
  readonly worldSize: number;
}

export interface NativeDdpGroupHandle {
  syncGradients(perRankGrads: NativeTensorHandle[]): NativeTensorHandle[];
}

export interface NcclEnumEntry {
  name: string;
  value: number;
}

export interface NcclDetailedAbiInfo {
  available: boolean;
  splitNocolor: number;
  uniqueIdBytes: number;
  dtypes: NcclEnumEntry[];
  redOps: NcclEnumEntry[];
}

export interface DistRuntimeCatalog {
  exportedSymbolCount: number;
  ncclAvailable: boolean;
  ncclSplitNocolor: number;
  ncclUniqueIdBytes: number;
  ncclVtableBytes: number;
  mixedPrecisionPresets: string[];
  reduceOps: string[];
  parallelismModes: string[];
}

// ============================================================================
// Layer 1/2 (synop-graph) Handles, Ctors & DTOs
// ============================================================================

export interface NativeValueIdHandle {
  readonly id: number;
  repr(): string;
}

export interface GraphNodeDetailInfo {
  id: number;
  op: string;
  outputs: number[];
  alive: boolean;
  checkpointGroup?: number | null;
  rematEpoch: number;
}

export interface GraphValueDetailInfo {
  valueId: number;
  dims: number[];
  dtype: string;
  numel: number;
  producer?: number | null;
}

export interface SlotSpecInfo {
  slot: number;
  numel: number;
  dtype: string;
}

export interface GeneralFusionReportInfo {
  regionsCreated: number;
  nodesAbsorbed: number;
  elementwiseRegions: number;
  rmsnormFusedRegions: number;
  fmaRewrites: number;
}

export interface CompiledJitKernelDescriptor {
  fingerprint: bigint;
  codeBytes: number;
  mappedBytes: number;
  numVregs: number;
  spillSlots: number;
  usedNativeAvx2: boolean;
}

export interface NativeMemoryPlanHandle {
  readonly slotCount: number;
  readonly naiveIntermediateBytes: number;
  readonly plannedIntermediateBytes: number;
  inspectSlots(): SlotSpecInfo[];
  valueLocations(): string[];
  repr(): string;
}

export interface NativeMemoryPlanCtor {
  fromGraph(graph: NativeIrGraphHandle): NativeMemoryPlanHandle;
}

export interface NativeTracedTensorHandle {
  readonly dims: number[];
  readonly valueId: number;
  readonly dtype: string;
  valueIdHandle(): NativeValueIdHandle;
}

export interface NativeGraphTracerHandle {
  input(dims: number[], dtype?: string | null): NativeTracedTensorHandle;
  add(a: NativeTracedTensorHandle, b: NativeTracedTensorHandle): NativeTracedTensorHandle;
  sub(a: NativeTracedTensorHandle, b: NativeTracedTensorHandle): NativeTracedTensorHandle;
  mul(a: NativeTracedTensorHandle, b: NativeTracedTensorHandle): NativeTracedTensorHandle;
  scale(x: NativeTracedTensorHandle, factor: number): NativeTracedTensorHandle;
  relu(x: NativeTracedTensorHandle): NativeTracedTensorHandle;
  gelu(x: NativeTracedTensorHandle): NativeTracedTensorHandle;
  silu(x: NativeTracedTensorHandle): NativeTracedTensorHandle;
  matmul(
    a: NativeTracedTensorHandle,
    b: NativeTracedTensorHandle,
    transposeB?: boolean | null,
  ): NativeTracedTensorHandle;
  swiglu(gate: NativeTracedTensorHandle, up: NativeTracedTensorHandle): NativeTracedTensorHandle;
  finish(outputs: NativeTracedTensorHandle[]): NativeIrGraphHandle;
}

export interface ValueLiveIntervalInfo {
  valueId: number;
  loc: string;
  defNode: number;
  lastUseNode: number;
}

export interface NativePointsToAliasDbHandle {
  verifyHazardFree(): boolean;
  mayAlias(a: number, b: number): boolean;
  readonly hazardCount: number;
  liveIntervals(): ValueLiveIntervalInfo[];
}

export interface NativePointsToAliasDbCtor {
  analyze(graph: NativeIrGraphHandle, plan: NativeMemoryPlanHandle): NativePointsToAliasDbHandle;
}

export interface NativeSymbolicGuardCacheHandle {
  readonly hits: bigint;
  readonly misses: bigint;
  readonly len: number;
  isEmpty(): boolean;
  invalidatePrecisionEpoch(oldEpoch: bigint): number;
  invalidateAdapter(adapterTag: bigint): number;
}

export interface NativeTieredJitEngineHandle {
  readonly callCount: bigint;
  readonly currentTier: string;
  readonly artifactCount: number;
  runF32(inputs: Float32Array[]): Float32Array[];
  freezeToAotV3Bytes(): Buffer;
}

export interface NativeLoopedGraphRunnerHandle {
  runLoop(
    initialState: Float32Array,
    maxSteps: number,
    convergenceTol?: number | null,
  ): LoopExecutionInfo;
}

export interface NativeSymExprHandle {
  add(other: NativeSymExprHandle): NativeSymExprHandle;
  mul(other: NativeSymExprHandle): NativeSymExprHandle;
  floorDiv(other: NativeSymExprHandle): NativeSymExprHandle;
  rem(other: NativeSymExprHandle): NativeSymExprHandle;
  toStringRepr(): string;
  repr(): string;
}

export interface NativeSymExprCtor {
  constant(v: number): NativeSymExprHandle;
}

export interface NativeSymVarHandleHandle {
  readonly id: number;
  expr(): NativeSymExprHandle;
}

export interface SymBinding {
  varId: number;
  value: number;
}

export interface SymBoundsInfo {
  minVal: number;
  maxVal: number;
}

export interface NativeSymEngineHandle {
  newVar(name: string, minVal: number, maxVal: number): NativeSymVarHandleHandle;
  addGeConstraint(expr: NativeSymExprHandle, lb: number): void;
  addDivisibleConstraint(expr: NativeSymExprHandle, divisor: number): void;
  boundsOf(expr: NativeSymExprHandle): SymBoundsInfo;
  eval(expr: NativeSymExprHandle, bindings: SymBinding[]): number;
}

export interface NativeGraphPassOutcomeHandle {
  graph(): NativeIrGraphHandle;
  readonly count: number;
}

export interface NativeFusionPassOutcomeHandle {
  graph(): NativeIrGraphHandle;
  readonly fusedAddRmsnorm: number;
  readonly fusedBiasAct: number;
}

export interface NativeGeneralFusionOutcomeHandle {
  graph(): NativeIrGraphHandle;
  readonly report: GeneralFusionReportInfo;
}

export interface NativeOptimizeOutcomeHandle {
  graph(): NativeIrGraphHandle;
  readonly report: PassReportInfo;
}

export interface GraphDispatchResolution {
  dispatchMode: string;
  domainRoute: string;
}

export interface AttentionMaskScheduleInfo {
  predicates: string[];
  defaultBlockThreads: number;
  defaultVectorWidth: number;
  defaultUnrollFactor: number;
  defaultTileRows: number;
  defaultTileCols: number;
  defaultUseSharedMem: boolean;
}

export interface GraphCompilerCatalog {
  exportedSymbolCount: number;
  hostSupportsNativeJit: boolean;
  cachedCpuJitKernels: number;
  cpuBackendName: string;
  cudaBackendName: string;
  cudaSupportsGraphCapture: boolean;
  codegenTargets: string[];
  attentionMaskPredicates: string[];
  jitTiers: string[];
}

// ============================================================================
// Layer 2 (synop-tensor & synop-io) Catalog DTOs
// ============================================================================

export interface TensorBackendCatalog {
  cusolverHandleCreates: bigint;
  cusolverSvdCalls: bigint;
  gpuKrylovKernelLaunches: bigint;
  cusolverVtableBytes: number;
  csrDeviceBuffersBytes: number;
  inlineShapeStridesBytes: number;
  tensorMetaBytes: number;
  linalgBackendsRegistered: boolean;
  sparseSpatialBackendsRegistered: boolean;
}

export interface IoFormatCatalog {
  ggmlTypeF32: number;
  ggmlTypeF16: number;
  ggmlTypeBf16: number;
  ggmlTypeQ40: number;
  ggmlTypeQ80: number;
  ggmlTypeQ4K: number;
  ggmlTypeQ5K: number;
  ggmlTypeQ6K: number;
  ggmlTypeIq2Xxs: number;
  ggufTensorInfoBytes: number;
  ggufMetaValueBytes: number;
  dataloaderConfigBytes: number;
  samplerKindBytes: number;
  mmapFileBytes: number;
}

// ============================================================================
// Declaration Merging for Newly Added Methods/Getters on Existing Wave A Handles
// ============================================================================

declare module "./native.js" {
  interface NativePhiloxRngHandle {
    fork(subTag: bigint): NativePhiloxRngHandle;
    nextU64(): bigint;
    nextUnitF32(): number;
    nextOpen01F32(): number;
    nextUnitF64(): number;
    nextOpen01F64(): number;
    nextRademacherF64(): number;
    nextBoundedU32(bound: number): number;
    nextBoundedU64(bound: bigint): bigint;
    shuffleIndices(n: number): number[];
  }

  interface NativeNumaSlabAllocatorHandle {
    readonly cacheHits: number;
    readonly osMmaps: number;
  }

  interface HalAbiCatalog {
    pjrtHostSemanticsImmutable: number;
  }

  interface NativeGeneratorHandle {
    multinomialRows(
      probs2d: Float32Array,
      rows: number,
      cols: number,
      numSamples: number,
      replacement?: boolean | null,
    ): number[][];
  }

  interface NativeDeviceMeshHandle {
    repr(): string;
  }

  interface NativeMagiSparsePlanHandle {
    readonly paddingTokens: number;
    readonly rankFlops: bigint[];
    fragmentIndices(qRank: number, kRank: number): FragmentCausalBoundInfo[];
    rankSlices(rank: number): SeqChunkSliceInfo[];
    neededKTokenCount(qRank: number, kRank: number): number;
  }

  interface NativeIrGraphHandle {
    inspectNodesDetailed(): GraphNodeDetailInfo[];
    inspectValuesDetailed(): GraphValueDetailInfo[];
    planMemoryHandle(): NativeMemoryPlanHandle;
    repr(): string;
  }

  interface NativeGraphExecutorHandle {
    readonly passReport: PassReportInfo;
    memoryPlan(): NativeMemoryPlanHandle;
    jitKernelInfos(): CompiledJitKernelDescriptor[];
  }
}

// ============================================================================
// Wave A N-API Addon Extension Surface
// ============================================================================

export interface NumericStatusInfo {
  rawBits: number;
  isClean: boolean;
  hasNan: boolean;
  hasPosInf: boolean;
  hasNegInf: boolean;
  firstOpTag: number;
}

export interface NativeWaveAAddon {
  // Foundation #1: synop-dtype
  dtypeComplexMulF64(aRe: number, aIm: number, bRe: number, bIm: number): Complex128Pair;
  dtypeValidateQuantInnerDim(scheme: string, innerDim: number): boolean;
  dtypeReadDenseElemC128(buf: Buffer, dtype: string, idx: number): Complex128Pair;
  dtypeWriteDenseElemC128(dtype: string, re: number, im: number): Buffer;
  dtypeCustomQuantExists(id: number): boolean;
  dtypeCategory(dtype: string): string;
  dtypeFloatSpecLimits(preset: string): FloatSpecLimitsInfo;
  dtypeValidateSliceF32(values: Float32Array): void;
  dtypeValidateSliceF64(values: Float64Array): void;
  dtypeFiniteF32(v: number): number;
  dtypeFiniteF64(v: number): number;
  dtypePositiveF32(v: number): number;
  dtypeNonNegativeF32(v: number): number;
  dtypeUnitIntervalF32(v: number): number;
  dtypeLogProbF32(v: number): number;
  dtypeCodecCatalog(): DTypeCodecCatalog;

  // Foundation #2: synop-opschema
  opschemaGetOpDetails(opcode: number): OpDetailsInfo;
  opschemaSlotCatalog(): OpSchemaSlotCatalog;

  // Layer 0: synop-hal
  halCpuSupportsTensorCore(dtypeName: string): boolean;
  halPjrtBufferTypes(): PjrtBufferTypes;
  halIsValidDeviceAddr(addr: bigint): boolean;

  // Layer 1: synop-compute
  computeAssertFinite(t: NativeTensorHandle): void;
  computeCausalMaskF32(seqLen: number): NativeTensorHandle;
  computeSoftmaxMaskSafe(logits: NativeTensorHandle): NativeTensorHandle;
  computeNumericStatusSnapshot(): NumericStatusInfo;
  computeNumericStatusClear(): void;
  computeResolveFlashAttentionVersion(major: number, minor: number): string;
  computeResolveComputeDispatch(): ComputeDispatchInfo;
  computeRandRademacherPhilox(shape: number[], seed?: bigint | null): NativeTensorHandle;

  computeConv3D(
    x: NativeTensorHandle,
    w: NativeTensorHandle,
    bias?: NativeTensorHandle | null,
    stride?: number[] | null,
    padding?: number[] | null,
  ): NativeTensorHandle;
  computeConvTranspose2D(
    x: NativeTensorHandle,
    w: NativeTensorHandle,
    bias?: NativeTensorHandle | null,
    stride?: number[] | null,
    padding?: number[] | null,
  ): NativeTensorHandle;
  computeDeformConv2D(
    x: NativeTensorHandle,
    w: NativeTensorHandle,
    offset: NativeTensorHandle,
    mask: NativeTensorHandle,
    stride?: number[] | null,
    padding?: number[] | null,
  ): NativeTensorHandle;
  computeBatchnorm2D(
    x: NativeTensorHandle,
    gamma: NativeTensorHandle,
    beta: NativeTensorHandle,
    runningMean: NativeTensorHandle,
    runningVar: NativeTensorHandle,
    isTrain?: boolean | null,
    momentum?: number | null,
    eps?: number | null,
  ): NativeTensorHandle[];
  computePrelu(x: NativeTensorHandle, weight: NativeTensorHandle): NativeTensorHandle;
  computeEmbedding(table: NativeTensorHandle, ids: NativeTensorHandle): NativeTensorHandle;
  computeAddBias(x: NativeTensorHandle, bias: NativeTensorHandle, axis: number): NativeTensorHandle;
  computeDropout(
    x: NativeTensorHandle,
    p?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  computeLifStep(
    x: NativeTensorHandle,
    vPrev: NativeTensorHandle,
    beta?: number | null,
    threshold?: number | null,
  ): NativeTensorHandle[];

  computeBinaryBroadcast(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    op: string,
  ): NativeTensorHandle;
  computeCmpBroadcast(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    op: string,
  ): NativeTensorHandle;
  computeIndexSelect(
    x: NativeTensorHandle,
    dim: number,
    indices: NativeTensorHandle,
  ): NativeTensorHandle;
  computeGatherDim(
    x: NativeTensorHandle,
    dim: number,
    indices: NativeTensorHandle,
  ): NativeTensorHandle;
  computeScatterAddDim(
    outDims: number[],
    dim: number,
    indices: NativeTensorHandle,
    src: NativeTensorHandle,
  ): NativeTensorHandle;
  computeMaxMinDim(
    x: NativeTensorHandle,
    dim: number,
    isMax?: boolean | null,
    keepdim?: boolean | null,
  ): NativeTensorHandle[];
  computeTranspose12(x: NativeTensorHandle): NativeTensorHandle;
  computeInterpolate2D(
    x: NativeTensorHandle,
    outHw: number[],
    mode?: string | null,
    alignCorners?: boolean | null,
  ): NativeTensorHandle;
  computePad2D(x: NativeTensorHandle, pad: number[], mode?: string | null): NativeTensorHandle;
  computeGroupedDropout(
    x: NativeTensorHandle,
    groupSize: number,
    p?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  computeCastF32ToBf16(x: NativeTensorHandle): NativeTensorHandle;
  computeCastBf16ToF32(x: NativeTensorHandle): NativeTensorHandle;
  computeMatmulEx(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    transposeA?: boolean | null,
    transposeB?: boolean | null,
  ): NativeTensorHandle;
  computeMatmulTyped(
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    transposeB?: boolean | null,
  ): NativeTensorHandle;
  computeQuantMatmul(x: NativeTensorHandle, wQuant: NativeTensorHandle): NativeTensorHandle;
  computeL2NormSqF32(x: NativeTensorHandle): number;
  computeZeroF32(dst: NativeTensorHandle): void;
  computeScaleInplaceF32(dst: NativeTensorHandle, scale: number): void;
  computeUnscaleAndCheckFinite(grad: NativeTensorHandle, invScale: number): boolean;
  computeUnbroadcastGrad(grad: NativeTensorHandle, targetDims: number[]): NativeTensorHandle;
  computeCopyBackInplace(src: NativeTensorHandle, dst: NativeTensorHandle): void;
  computeI32TensorFromSlice(shape: number[], data: number[]): NativeTensorHandle;

  computePartialRopeFwd(
    x: NativeTensorHandle,
    dR: number,
    theta?: number | null,
  ): NativeTensorHandle;
  computeKvCacheUpdate(
    cache: NativeTensorHandle,
    newKv: NativeTensorHandle,
    posOffset: number,
  ): void;
  computeKvCacheSlice(cache: NativeTensorHandle, validLen: number): NativeTensorHandle;
  computeSdpaCached(
    q: NativeTensorHandle,
    kCache: NativeTensorHandle,
    vCache: NativeTensorHandle,
    validKvLen: number,
    isCausal?: boolean | null,
  ): NativeTensorHandle[];
  computeFlashAttnVarlen(
    q: NativeTensorHandle,
    k: NativeTensorHandle,
    v: NativeTensorHandle,
    cuSeqlensQ: NativeTensorHandle,
    cuSeqlensK: NativeTensorHandle,
    scale: number,
    isCausal?: boolean | null,
    slidingWindow?: number | null,
    logitSoftcap?: number | null,
  ): NativeTensorHandle[];
  computeLinearAttentionRecurrence(
    q: NativeTensorHandle,
    k: NativeTensorHandle,
    v: NativeTensorHandle,
    alpha: NativeTensorHandle,
    beta: NativeTensorHandle,
    mode?: string | null,
    kErase?: NativeTensorHandle | null,
    initState?: NativeTensorHandle | null,
  ): NativeTensorHandle[];
  computePagedKvScatter(
    kNew: NativeTensorHandle,
    vNew: NativeTensorHandle,
    slotMapping: NativeTensorHandle,
    kCache: NativeTensorHandle,
    vCache: NativeTensorHandle,
    mode?: string | null,
  ): void;
  computePagedAttentionSplitk(
    q: NativeTensorHandle,
    kCache: NativeTensorHandle,
    vCache: NativeTensorHandle,
    blockTables: NativeTensorHandle,
    contextLens: NativeTensorHandle,
    scale: number,
    numSplits?: number | null,
    mode?: string | null,
    slidingWindow?: number | null,
    logitSoftcap?: number | null,
  ): NativeTensorHandle[];
  computeAbsorbedMlaPagedAttention(
    qAbsorbed: NativeTensorHandle,
    cKvCache: NativeTensorHandle,
    blockTables: NativeTensorHandle,
    contextLens: NativeTensorHandle,
    scale: number,
  ): NativeTensorHandle[];
  computeCascadeMergeLse(
    o1: NativeTensorHandle,
    lse1: NativeTensorHandle,
    o2: NativeTensorHandle,
    lse2: NativeTensorHandle,
  ): NativeTensorHandle[];
  computeBlockDiffusionAttnFwd(
    q: NativeTensorHandle,
    k: NativeTensorHandle,
    v: NativeTensorHandle,
    mask?: string | null,
    param0?: number | null,
    param1?: number | null,
    softcap?: number | null,
  ): NativeTensorHandle[];
  computeDlmTokenConfidenceFwd(
    logits: NativeTensorHandle,
    temperature?: number | null,
  ): NativeTensorHandle[];
  computeEngramMultiheadLookupFwd(
    table: NativeTensorHandle,
    indices: NativeTensorHandle,
  ): NativeTensorHandle;
  computeEngramContextGateFwd(
    hidden2d: NativeTensorHandle,
    hNorm: NativeTensorHandle,
    kNorm: NativeTensorHandle,
    vProj: NativeTensorHandle,
  ): NativeTensorHandle[];
  computeAttnResDepthMixFwd(
    cands: NativeTensorHandle,
    queryW: NativeTensorHandle,
    eps?: number | null,
  ): NativeTensorHandle;
  computeAvgPoolKeysFwd(keys: NativeTensorHandle, win: number): NativeTensorHandle;
  computeConcatLastDim2DFwd(a: NativeTensorHandle, b: NativeTensorHandle): NativeTensorHandle;
  computeRowSigmoidScaleFwd(x: NativeTensorHandle, gLogits: NativeTensorHandle): NativeTensorHandle;
  computeMultiBranchInitFwd(x2d: NativeTensorHandle, nBranches: number): NativeTensorHandle;
  computeMultiBranchReduceFwd(
    streams: NativeTensorHandle,
    weights: NativeTensorHandle,
  ): NativeTensorHandle;
  computeGatedResidualMixFwd(
    streams: NativeTensorHandle,
    sublayer2d: NativeTensorHandle,
    gateLogits: NativeTensorHandle,
    baseH: NativeTensorHandle,
  ): NativeTensorHandle;
  computeMhcBranchMixFwd(
    streams: NativeTensorHandle,
    subOut: NativeTensorHandle,
    hMat: NativeTensorHandle,
    betaPost: NativeTensorHandle,
  ): NativeTensorHandle;
  computeMoeTopkPermute(x: NativeTensorHandle, srcTokens: NativeTensorHandle): NativeTensorHandle;
  computeMoeUnpermuteCombine(
    expertOut: NativeTensorHandle,
    srcTokens: NativeTensorHandle,
    weights: NativeTensorHandle,
    numTokens: number,
  ): NativeTensorHandle;
  computeMsa2SoftmaxPoolKeysFwd(
    kIdx: NativeTensorHandle,
    probeQ: NativeTensorHandle,
    winC: number,
  ): NativeTensorHandle;
  computeMsa2ExpFreeBlockScoreTopk(
    qIdx: NativeTensorHandle,
    kComp: NativeTensorHandle,
    blockTokens: number,
    compressRatio: number,
    topK: number,
  ): NativeTensorHandle[];
  computeMsa2SharedLseWindowKlLoss(
    qMain: NativeTensorHandle,
    kvShared: NativeTensorHandle,
    qIdx: NativeTensorHandle,
    kComp: NativeTensorHandle,
    topkBlocks: NativeTensorHandle,
    blockTokens: number,
    compressRatio: number,
  ): Msa2WindowKlLossResult;
  computeMsa2SharedKvSparseAttnFwd(
    q: NativeTensorHandle,
    kvShared: NativeTensorHandle,
    topkBlocks: NativeTensorHandle,
    dR: number,
    blockTokens: number,
  ): NativeTensorHandle[];
  computeMsa2SharedKvSparseAttnBwd(
    q: NativeTensorHandle,
    kvShared: NativeTensorHandle,
    out: NativeTensorHandle,
    lse: NativeTensorHandle,
    dOut: NativeTensorHandle,
    topkBlocks: NativeTensorHandle,
    dR: number,
    blockTokens: number,
  ): NativeTensorHandle[];
  computeMagisparseFragmentAttnFwd(
    qLocal: NativeTensorHandle,
    kvAll: NativeTensorHandle,
    fragTableI32: number[],
    validQ: number,
    dR: number,
  ): NativeTensorHandle;
  computePackMsa2ScoreBlockU32(score: number, blockId: number): number;
  computeUnpackMsa2BlockId(packed: number): number;

  computeFft1D(real: Float64Array, imag: Float64Array, inverse?: boolean | null): FftComplexResult;
  computeFft2D(
    real: Float64Array,
    imag: Float64Array,
    rows: number,
    cols: number,
    inverse?: boolean | null,
  ): FftComplexResult;
  computeMakeWindow(kind: string, winLength: number): Float64Array;
  computeSpectralConv1D(
    x: NativeTensorHandle,
    wReal: NativeTensorHandle,
    wImag: NativeTensorHandle,
  ): NativeTensorHandle;
  computeSpectralConv2D(
    x: NativeTensorHandle,
    wRe: NativeTensorHandle,
    wIm: NativeTensorHandle,
    modesH: number,
    modesW: number,
  ): NativeTensorHandle;
  computeSphericalHarmonicsL012(coords: NativeTensorHandle): NativeTensorHandle;
  computeE3CgTp(
    x: NativeTensorHandle,
    ySh: NativeTensorHandle,
    w: NativeTensorHandle,
  ): NativeTensorHandle;
  computeGcnAggregate(
    x: NativeTensorHandle,
    edgeSrc: NativeTensorHandle,
    edgeDst: NativeTensorHandle,
    edgeWeight: NativeTensorHandle,
  ): NativeTensorHandle;
  computeTttLinearInnerStep(
    xk: NativeTensorHandle,
    xv: NativeTensorHandle,
    xq: NativeTensorHandle,
    wFast: NativeTensorHandle,
    bFast: NativeTensorHandle,
    eta: Float32Array,
    eps?: number | null,
  ): NativeTensorHandle[];
  computeLogSemiringDpScan(
    emissions: Float32Array,
    transitions: Float32Array,
    initScores: Float32Array,
    tLen: number,
    numStates: number,
    mode?: string | null,
  ): LogSemiringDpScanResult;
  computePackSpikesBitpacked1(spikes: Float32Array, rows: number, cols: number): bigint[];
  computeUnpackSpikesBitpacked1(packed: bigint[], rows: number, cols: number): Float32Array;
  computeBitpackedSpikeMatmul(
    packedSpikes: bigint[],
    m: number,
    k: number,
    weight: NativeTensorHandle,
  ): NativeBitpackedSpikeMatmulResultHandle;
  computeEligibilityTraceUpdate(
    ePre: Float32Array,
    elig: Float32Array,
    dwAccum: Float32Array,
    xPre: Float32Array,
    pseudoDerivPost: Float32Array,
    learningSignalPost: Float32Array,
    decayPre: number,
    decayElig: number,
  ): EligibilityTraceUpdateResult;
  computeSparseConv3DRulebook(
    coords: number[][],
    feats: NativeTensorHandle,
    weight: NativeTensorHandle,
    kernelSize?: number[] | null,
    bias?: NativeTensorHandle | null,
  ): NativeTensorHandle;
  computeSparseConv3DRulebookBwd(
    coords: number[][],
    dy: NativeTensorHandle,
    feats: NativeTensorHandle,
    weight: NativeTensorHandle,
    kernelSize?: number[] | null,
    hasBias?: boolean | null,
  ): NativeConvBwdResultHandle;
  computeNerfVolumeRenderBwdTensor(
    dRgb: NativeTensorHandle,
    sigmas: NativeTensorHandle,
    rgbs: NativeTensorHandle,
    deltas: NativeTensorHandle,
    nRays: number,
    nSamples: number,
    bgRgb?: number[] | null,
  ): NativeTensorHandle[];
  computeBallQueryGpu(
    points: NativeTensorHandle,
    queries: NativeTensorHandle,
    b: number,
    n: number,
    m: number,
    d: number,
    radius: number,
    maxSamples: number,
  ): NativeTensorHandle | null;
  computeScatterSumGpu(
    src: NativeTensorHandle,
    index: number[],
    numNodes: number,
  ): NativeTensorHandle | null;

  computeCtcLossFwdBwd(
    logits: NativeTensorHandle,
    targets: number[][],
    blank?: number | null,
  ): NativeLossGradResultHandle;
  computeTripletMarginLossFwdBwd(
    anchor: NativeTensorHandle,
    positive: NativeTensorHandle,
    negative: NativeTensorHandle,
    margin?: number | null,
    eps?: number | null,
  ): NativeTripletLossGradResultHandle;
  computeL1LossFwdBwd(
    pred: NativeTensorHandle,
    target: NativeTensorHandle,
  ): NativeLossGradResultHandle;
  computeBceWithLogitsFwdBwd(
    logits: NativeTensorHandle,
    targets: NativeTensorHandle,
  ): NativeLossGradResultHandle;
  computeNllLossFwdBwd(
    logProbs: NativeTensorHandle,
    targets: NativeTensorHandle,
    ignoreIndex?: number | null,
    reduction?: string | null,
  ): NativeLossGradResultHandle;
  computeCrossEntropyExFwdBwd(
    logits: NativeTensorHandle,
    targets: NativeTensorHandle,
    ignoreIndex?: number | null,
    labelSmoothing?: number | null,
    reduction?: string | null,
  ): NativeLossGradResultHandle;
  computeSmoothL1LossFwdBwd(
    pred: NativeTensorHandle,
    target: NativeTensorHandle,
    beta?: number | null,
    reduction?: string | null,
  ): NativeLossGradResultHandle;
  computeCosineEmbeddingLossFwdBwd(
    x1: NativeTensorHandle,
    x2: NativeTensorHandle,
    ySign: NativeTensorHandle,
    margin?: number | null,
    eps?: number | null,
  ): NativePairLossGradResultHandle;
  computeMarginRankingLossFwdBwd(
    x1: NativeTensorHandle,
    x2: NativeTensorHandle,
    ySign: NativeTensorHandle,
    margin?: number | null,
  ): NativePairLossGradResultHandle;

  computeMultinomialRows(
    probs2d: Float32Array,
    rows: number,
    cols: number,
    numSamples: number,
    replacement?: boolean | null,
    seed?: bigint | null,
  ): number[][];
  computeAddGumbelNoise(
    logits: Float32Array,
    temperature?: number | null,
    seed?: bigint | null,
    nonce?: bigint | null,
  ): Float64Array;
  computeRandUniformPhilox(
    shape: number[],
    low?: number | null,
    high?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  computeRandnPhilox(
    shape: number[],
    mean?: number | null,
    std?: number | null,
    seed?: bigint | null,
  ): NativeTensorHandle;
  computeRandLike(template: NativeTensorHandle, seed?: bigint | null): NativeTensorHandle;
  computeRandnLike(template: NativeTensorHandle, seed?: bigint | null): NativeTensorHandle;
  computeRandintVec(low: number, high: number, count: number, seed?: bigint | null): number[];
  computeSampleCategoricalProbsF64(probs: Float64Array, seed?: bigint | null): number | null;
  computeSampleGumbelMaxLogits(
    logits: Float32Array,
    temperature?: number | null,
    forbiddenToken?: number | null,
    seed?: bigint | null,
  ): SampleGumbelMaxResult;
  computeSampleLosslessResidualF64(
    targetProbs: Float32Array,
    rejectedTok: number,
    rejectedQ: number,
    draftDist?: Float32Array | null,
    seed?: bigint | null,
  ): number;
  computeSampleLogitNormalTimesteps(
    count: number,
    mean?: number | null,
    std?: number | null,
    seed?: bigint | null,
    stepIdx?: bigint | null,
  ): Float32Array;

  computeUnaryMathBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    op: string,
    p1?: number | null,
    p2?: number | null,
  ): NativeTensorHandle;
  computeBinaryBroadcastBwd(
    dy: NativeTensorHandle,
    a: NativeTensorHandle,
    b: NativeTensorHandle,
    op: string,
  ): NativeTensorHandle[];
  computeLogSoftmaxBwd(dy: NativeTensorHandle, y: NativeTensorHandle): NativeTensorHandle;
  computeLogsumexpDimBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    lse: NativeTensorHandle,
    dim: number,
  ): NativeTensorHandle;
  computeLayernormBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    gamma: NativeTensorHandle,
    mean: NativeTensorHandle,
    rstd: NativeTensorHandle,
  ): NativeTensorHandle[];
  computeGroupnormBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    gamma: NativeTensorHandle,
    mean: NativeTensorHandle,
    rstd: NativeTensorHandle,
    numGroups: number,
  ): NativeTensorHandle[];
  computeBatchnorm2DBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    gamma: NativeTensorHandle,
    saveMean: NativeTensorHandle,
    saveRstd: NativeTensorHandle,
  ): NativeTensorHandle[];
  computeGegluBwd(
    dy: NativeTensorHandle,
    gate: NativeTensorHandle,
    up: NativeTensorHandle,
  ): NativeTensorHandle[];
  computePreluBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    weight: NativeTensorHandle,
  ): NativeTensorHandle[];
  computeBiasBwd(dy: NativeTensorHandle, axis: number): NativeTensorHandle;
  computeRopeBwd(
    dy: NativeTensorHandle,
    theta?: number | null,
    posOffset?: number | null,
  ): NativeTensorHandle;
  computeSumMeanDimBwd(
    dy: NativeTensorHandle,
    inDims: number[],
    dim: number,
    isMean?: boolean | null,
  ): NativeTensorHandle;
  computeVarDimBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    dim: number,
    unbiased?: boolean | null,
  ): NativeTensorHandle;
  computeMaxMinDimBwd(
    dy: NativeTensorHandle,
    indices: NativeTensorHandle,
    inDims: number[],
    dim: number,
  ): NativeTensorHandle;
  computeSliceDimBwd(
    dy: NativeTensorHandle,
    inDims: number[],
    dim: number,
    start: number,
    end: number,
  ): NativeTensorHandle;
  computeIndexSelectBwd(
    dy: NativeTensorHandle,
    indices: NativeTensorHandle,
    inDims: number[],
    dim: number,
  ): NativeTensorHandle;
  computeWhereSelectBwd(dy: NativeTensorHandle, mask: NativeTensorHandle): NativeTensorHandle[];
  computeSsmScanBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    a: NativeTensorHandle,
    bIn: NativeTensorHandle,
    cOut: NativeTensorHandle,
    hStates: NativeTensorHandle,
  ): NativeTensorHandle[];
  computeSdpaBwd(
    doT: NativeTensorHandle,
    q: NativeTensorHandle,
    k: NativeTensorHandle,
    v: NativeTensorHandle,
    o: NativeTensorHandle,
    lse: NativeTensorHandle,
    isCausal?: boolean | null,
  ): NativeTensorHandle[];
  computeEmbeddingBwd(
    dout: NativeTensorHandle,
    ids: NativeTensorHandle,
    vocab: number,
  ): NativeTensorHandle;
  computeConv1DBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    w: NativeTensorHandle,
    hasBias?: boolean | null,
    stride?: number | null,
    padding?: number | null,
    dilation?: number | null,
    groups?: number | null,
  ): NativeConvBwdResultHandle;
  computeConv2DBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    w: NativeTensorHandle,
    hasBias?: boolean | null,
    stride?: number[] | null,
    padding?: number[] | null,
    dilation?: number[] | null,
    groups?: number | null,
  ): NativeConvBwdResultHandle;
  computeConv3DBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    w: NativeTensorHandle,
    hasBias?: boolean | null,
    stride?: number[] | null,
    padding?: number[] | null,
  ): NativeConvBwdResultHandle;
  computeConvTranspose2DBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    w: NativeTensorHandle,
    hasBias?: boolean | null,
    stride?: number[] | null,
    padding?: number[] | null,
  ): NativeConvBwdResultHandle;
  computeDeformConv2DBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    w: NativeTensorHandle,
    offset: NativeTensorHandle,
    mask: NativeTensorHandle,
    stride?: number[] | null,
    padding?: number[] | null,
  ): NativeTensorHandle[];
  computeMaxPool2DBwd(
    dy: NativeTensorHandle,
    argmax: NativeTensorHandle,
    inDims: number[],
  ): NativeTensorHandle;
  computeAvgPool2DBwd(
    dy: NativeTensorHandle,
    kernel: number[],
    stride: number[],
    padding: number[],
    inDims: number[],
  ): NativeTensorHandle;
  computeAdaptiveAvgPool2DBwd(dy: NativeTensorHandle, inDims: number[]): NativeTensorHandle;
  computeInterpolate2DBwd(
    dy: NativeTensorHandle,
    inDims: number[],
    mode?: string | null,
    alignCorners?: boolean | null,
  ): NativeTensorHandle;
  computePad2DBwd(
    dy: NativeTensorHandle,
    inDims: number[],
    pad: number[],
    mode?: string | null,
  ): NativeTensorHandle;
  computeSpectralConv1DBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    wReal: NativeTensorHandle,
    wImag: NativeTensorHandle,
  ): NativeTensorHandle[];
  computeSpectralConv2DBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    wRe: NativeTensorHandle,
    wIm: NativeTensorHandle,
    modesH: number,
    modesW: number,
  ): NativeTensorHandle[];
  computeE3CgTpBwd(
    dy: NativeTensorHandle,
    x: NativeTensorHandle,
    ySh: NativeTensorHandle,
    w: NativeTensorHandle,
  ): NativeTensorHandle[];
  computeGcnAggregateBwd(
    dout: NativeTensorHandle,
    edgeSrc: NativeTensorHandle,
    edgeDst: NativeTensorHandle,
    edgeWeight: NativeTensorHandle,
  ): NativeTensorHandle;
  computeLifStepBwd(
    dspikes: NativeTensorHandle,
    dvNext: NativeTensorHandle,
    vPre: NativeTensorHandle,
    beta?: number | null,
    threshold?: number | null,
    surrogateAlpha?: number | null,
  ): NativeTensorHandle[];
  computeLifStepExBwd(
    ds: NativeTensorHandle,
    dvNext: NativeTensorHandle,
    vPrev: NativeTensorHandle,
    vPre: NativeTensorHandle,
    betaPerNeuron: Float32Array,
    thresholdPerNeuron: Float32Array,
    surrogate?: string | null,
    surrogateAlpha?: number | null,
    resetMode?: string | null,
  ): NativeLifStepExBwdResultHandle;
  computeAelifStepBwd(
    dSpikes: NativeTensorHandle,
    dVNext: NativeTensorHandle,
    dWNext: NativeTensorHandle,
    vPrev: NativeTensorHandle,
    vPre: NativeTensorHandle,
    preset?: string | null,
    surrogate?: string | null,
    surrogateAlpha?: number | null,
  ): NativeTensorHandle[];
  computeParallelAssociativeScanBwd(
    a: NativeTensorHandle,
    h: NativeTensorHandle,
    dh: NativeTensorHandle,
  ): NativeTensorHandle[];

  computeAdamFusedStep(
    param: NativeTensorHandle,
    grad: NativeTensorHandle,
    m: NativeTensorHandle,
    v: NativeTensorHandle,
    lr: number,
    beta1?: number | null,
    beta2?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
    decoupledWd?: boolean | null,
    step?: number | null,
  ): void;
  computeRmspropFusedStep(
    param: NativeTensorHandle,
    grad: NativeTensorHandle,
    v: NativeTensorHandle,
    buf: NativeTensorHandle,
    gAvg: NativeTensorHandle,
    lr: number,
    alpha?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
    momentum?: number | null,
    centered?: boolean | null,
  ): void;
  computeAdagradFusedStep(
    param: NativeTensorHandle,
    grad: NativeTensorHandle,
    sumSq: NativeTensorHandle,
    lr: number,
    lrDecay?: number | null,
    weightDecay?: number | null,
    eps?: number | null,
    step?: number | null,
  ): void;
  computeAdadeltaFusedStep(
    param: NativeTensorHandle,
    grad: NativeTensorHandle,
    sqAvg: NativeTensorHandle,
    accDelta: NativeTensorHandle,
    lr?: number | null,
    rho?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
  ): void;
  computeNadamFusedStep(
    param: NativeTensorHandle,
    grad: NativeTensorHandle,
    m: NativeTensorHandle,
    v: NativeTensorHandle,
    lr: number,
    beta1?: number | null,
    beta2?: number | null,
    eps?: number | null,
    weightDecay?: number | null,
    muT?: number | null,
    muNext?: number | null,
    prodMuT?: number | null,
    prodMuNext?: number | null,
    step?: number | null,
  ): void;
  computeRadamFusedStep(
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
  computeAdafactorStep(
    param: NativeTensorHandle,
    grad: NativeTensorHandle,
    vRow: NativeTensorHandle,
    lr: number,
    beta2T?: number | null,
    eps1?: number | null,
    clipThreshold?: number | null,
    weightDecay?: number | null,
  ): void;

  // Layer 1.5: synop-dist
  NativePlacement: NativePlacementCtor;
  distInitDeviceMesh(meshShape: number[], dimNames: string[]): NativeDeviceMeshHandle;
  NativeDTensorSpec: new (
    globalShape: number[],
    dtype: string | null | undefined,
    placements: NativePlacementHandle[],
  ) => NativeDTensorSpecHandle;
  NativeDTensor: NativeDTensorCtor;
  distDistributeDtensor(
    mesh: NativeDeviceMeshHandle,
    globalTensor: NativeTensorHandle,
    placements: NativePlacementHandle[],
  ): NativeDTensorHandle;
  NativePipelineSchedule1F1B: new (
    numStages: number,
    numMicrobatches: number,
  ) => NativePipelineSchedule1F1BHandle;
  distPlanMagisparseCp(
    docLengths: number[],
    chunkSize: number,
    cpSize: number,
    policy?: string | null,
    ranksPerNode?: number | null,
  ): NativeMagiSparsePlanHandle;
  distAnalyzeHierarchicalKvExchange(
    plan: NativeMagiSparsePlanHandle,
    mode?: string | null,
    ranksPerNode?: number | null,
  ): HierarchicalExchangeInfo;
  NativeMagiSparseCpEngine: new (
    mesh: NativeDeviceMeshHandle,
    cpAxis: number,
    dR: number,
    blockTokens: number,
    topKBlocks: number,
  ) => NativeMagiSparseCpEngineHandle;
  NativeColwiseParallelLinear: NativeColwiseParallelLinearCtor;
  NativeRowwiseParallelLinear: NativeRowwiseParallelLinearCtor;
  NativeTensorParallelMlp: NativeTensorParallelMlpCtor;
  NativeRingAttentionCp: new (
    mesh: NativeDeviceMeshHandle,
    cpDimName: string,
    causal?: boolean | null,
  ) => NativeRingAttentionCpHandle;
  NativeUlyssesAllToAllCp: new (
    mesh: NativeDeviceMeshHandle,
    cpDimName: string,
    causal?: boolean | null,
  ) => NativeUlyssesAllToAllCpHandle;
  NativeMoEAllToAllDispatcher: NativeMoEAllToAllDispatcherCtor;
  NativeLatentMoEAllToAllDispatcher: new (
    mesh: NativeDeviceMeshHandle,
    epDimName: string,
    dModel: number,
    dLatent: number,
    wDown: Float32Array,
    wUp: Float32Array,
    latentExpertWeights: Float32Array[],
  ) => NativeLatentMoEAllToAllDispatcherHandle;
  NativeFullyShardConfig: new (
    reshardAfterForward?: boolean | null,
    cpuOffload?: boolean | null,
    coalesceAllGather?: boolean | null,
    coalesceReduceScatter?: boolean | null,
    prefetchDepth?: number | null,
  ) => NativeFullyShardConfigHandle;
  NativeFullyShardedModel: new (
    mesh: NativeDeviceMeshHandle,
    rootCfg: NativeFullyShardConfigHandle,
  ) => NativeFullyShardedModelHandle;
  NativeFsdpShardedParam: NativeFsdpShardedParamCtor;
  NativeCommStreamPool: new (worldSize: number) => NativeCommStreamPoolHandle;
  NativeDdpGroup: new (worldSize: number) => NativeDdpGroupHandle;
  distNcclAvailable(): boolean;
  distNcclSplitNocolor(): number;
  distNcclAbiInfo(): NcclDetailedAbiInfo;
  distRuntimeCatalog(): DistRuntimeCatalog;

  // Layer 1/2: synop-graph
  NativeValueId: new (id: number) => NativeValueIdHandle;
  NativeMemoryPlan: NativeMemoryPlanCtor;
  NativeGraphTracer: new () => NativeGraphTracerHandle;
  NativePointsToAliasDb: NativePointsToAliasDbCtor;
  NativeSymbolicGuardCache: new () => NativeSymbolicGuardCacheHandle;
  NativeTieredJitEngine: new (
    graph: NativeIrGraphHandle,
    tier1Threshold?: bigint | null,
    tier2Threshold?: bigint | null,
  ) => NativeTieredJitEngineHandle;
  NativeLoopedGraphRunner: new (
    graph: NativeIrGraphHandle,
    stateInputSlot?: number | null,
    stateOutputSlot?: number | null,
    optimize?: boolean | null,
  ) => NativeLoopedGraphRunnerHandle;
  NativeSymExpr: NativeSymExprCtor;
  NativeSymEngine: new () => NativeSymEngineHandle;
  graphCsePass(graph: NativeIrGraphHandle): NativeGraphPassOutcomeHandle;
  graphDcePass(graph: NativeIrGraphHandle): NativeGraphPassOutcomeHandle;
  graphFusionPass(graph: NativeIrGraphHandle): NativeFusionPassOutcomeHandle;
  graphGeneralFusionPass(graph: NativeIrGraphHandle): NativeGeneralFusionOutcomeHandle;
  graphOptimize(graph: NativeIrGraphHandle): NativeOptimizeOutcomeHandle;
  graphOptimizeGeneral(graph: NativeIrGraphHandle): NativeOptimizeOutcomeHandle;
  graphSaveAotContainer(graph: NativeIrGraphHandle): Buffer;
  graphLoadAotContainer(raw: Buffer): NativeIrGraphHandle;
  graphBuildCeBackward(
    graph: NativeIrGraphHandle,
    logitsVal: number,
    targetsVal: number,
    enableCheckpointing?: boolean | null,
  ): NativeIrGraphHandle;
  graphVerifySpirvBinary(bytes: Buffer): number;
  graphResolveDispatch(deviceKind: string): GraphDispatchResolution;
  graphAttentionMaskScheduleInfo(): AttentionMaskScheduleInfo;
  graphCompilerCatalog(): GraphCompilerCatalog;

  // Layer 2: synop-tensor
  tensorBackendCatalog(): TensorBackendCatalog;

  // Layer 2: synop-io
  ioFormatCatalog(): IoFormatCatalog;
}
