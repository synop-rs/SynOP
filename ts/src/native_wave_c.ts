import type {
  CheckpointMetricEntry,
  NativeAdapterBankHandle,
  NativeAdmissionGovernanceControllerHandle,
  NativeBoundModelRuntimeHandle,
  NativeBuiltArchitectureHandle,
  NativeContinuousBatchSchedulerHandle,
  NativeKvCacheManagerHandle,
  NativeLiveTelemetrySidecarHandle,
  NativeModelStateContainerHandle,
  NativePagedKvPoolHandle,
  NativePagedStatePoolHandle,
  NativePrefixRadixCacheHandle,
  NativeSamplingParamsHandle,
  NativeStatelessTokenSamplerHandle,
  NativeStopCriteriaEvaluatorHandle,
  NativeTensorHandle,
  NativeTokenizerHandle,
  NativeWeightBankHandle,
  ServingSloSnapshotInfo,
} from "./native.js";

// ============================================================================
// Layer 4: synop-model Wave C DTOs & Handles
// ============================================================================

export interface ModelBpeMergePair {
  left: string;
  right: string;
}

export interface NativeByteLevelBpeTokenizerHandle {
  readonly vocabSize: number;
  encode(text: string, addSpecialTokens?: boolean | null): number[];
  decode(ids: number[], skipSpecialTokens?: boolean | null): string;
}

export interface NativeWordPieceTokenizerHandle {
  readonly vocabSize: number;
  encode(text: string, addSpecialTokens?: boolean | null): number[];
  decode(ids: number[], skipSpecialTokens?: boolean | null): string;
}

export interface ModelUnigramPiece {
  piece: string;
  score: number;
}

export interface NativeUnigramTokenizerHandle {
  readonly vocabSize: number;
  encode(text: string, addSpecialTokens?: boolean | null): number[];
  decode(ids: number[], skipSpecialTokens?: boolean | null): string;
}

export interface NativeTokenizerRegistryHandle {
  loadHfTokenizerJson(jsonStr: string): NativeTokenizerHandle;
}

export interface NativeWeightKeyMapperHandle {
  addExact(hfKey: string, synopKey: string): void;
  addPrefix(hfPrefix: string, synopPrefix: string): void;
  readonly ruleCount: number;
  mapHfToSynop(hfKey: string): string | null;
  mapSynopToHf(synopKey: string): string | null;
  remapHfKeys(hfKeys: string[]): Record<string, string>;
}

export interface NativeShardedWeightManifestHandle {
  readonly shardCount: number;
  readonly manifestFingerprint: bigint;
}

export interface NativeQatStePolicyHandle {
  readonly isDualAxis: boolean;
  readonly stochasticBwdRounding: boolean;
  readonly clampGradOutsideRange: boolean;
}

export interface NativeModalityPayloadHandle {
  validate(): boolean;
  readonly kind: string;
}

export interface NativeModalityCodecRegistryHandle {
  registerDenseF32Input(id: number, kind: string, featureDim: number): void;
  hasInputCodec(kind: string): boolean;
}

export interface ModelWeightSourceInfo {
  formatFamily: string;
  totalBytes: bigint;
  entryCount: number;
}

export interface ModelRecipeSpecInfo {
  familyName: string;
  supportedModelTypes: string[];
}

export interface ModelGraphBuildSummary {
  modelId: string;
  subnetCount: number;
  paramCount: number;
  edgeCount: number;
  portBindingCount: number;
  roleCapabilitiesBits: bigint;
  paramPaths: string[];
}

export interface NativeModelGraphBuilderHandle {
  addLinearSubnet(role: string, inFeatures: number, outFeatures: number, seed?: bigint | null): void;
  connectPorts(srcRole: string, srcPort: string, dstRole: string, dstPort: string): void;
  pinFp32CoordPath(canonicalPath: string): void;
  buildSummary(): ModelGraphBuildSummary;
}

export interface NativeKvCachePrecisionSpecHandle {
  validate(): boolean;
  readonly kDtype: string;
  readonly vDtype: string;
  readonly quantGroupSize: number;
}

export interface NativeModalitySpanHeaderHandle {
  readonly tokenOffset: number;
  readonly tokenLen: number;
  readonly kind: string;
}

export interface NativeEncoderProjectorBridgeHandle {
  readonly outputDim: number;
  readonly requiresFp32Coords: boolean;
  readonly kind: string;
}

export interface ModelArchitectureTopologyInfo {
  subnetCount: number;
  paramCount: number;
  edgeCount: number;
  portBindingCount: number;
  paramPaths: string[];
}

export interface ModelArchitectureCatalog {
  exportedSymbolCount: number;
  builtinRecipeCount: number;
  builtinFamilyNames: string[];
  quantRecipePresets: string[];
  weightSourceFormats: string[];
  gpt2UnicodeVocabSize: number;
}

// ============================================================================
// Layer 5: synop-serve Wave C DTOs & Handles
// ============================================================================

export interface NativeTokenBudgetPlannerHandle {
  readonly stepTokenBudget: number;
  readonly maxPrefillChunkTokens: number;
  readonly maxRunningSeqs: number;
  readonly kvPageSize: number;
}

export interface NativeTokenBudgetPlannerCtor {
  defaultPlanner(): NativeTokenBudgetPlannerHandle;
}

export interface NativeContinuousBatchSchedulerCtorWithStatics {
  new (
    maxQueueDepth?: number | null,
    defaultTenantQuota?: number | null,
  ): NativeContinuousBatchSchedulerHandle;
  withPlanner(
    planner: NativeTokenBudgetPlannerHandle,
    maxQueueDepth?: number | null,
    defaultTenantQuota?: number | null,
  ): NativeContinuousBatchSchedulerHandle;
}

export interface DecodeBucketStatsInfo {
  bucketSize: number;
  captured: boolean;
  replayCount: bigint;
  eagerFallbackCount: bigint;
}

export interface OffloadPrefetchStatsInfo {
  storedHostPages: number;
  totalHostBytes: bigint;
  prefetchRequests: bigint;
  hbmCacheHits: bigint;
  hbmCacheMisses: bigint;
  pcieH2DBytes: bigint;
}

export interface MinMaxUsInfo {
  minUs: bigint;
  maxUs: bigint;
}

export interface NativeLogitProcessorChainHandle {
  addNoRepeatNgram(ngramSize: number): void;
  addTypicalWarper(mass?: number | null, minTokensToKeep?: number | null): void;
  addEtaWarper(epsilon?: number | null, minTokensToKeep?: number | null): void;
  addEpsilonWarper(epsilon?: number | null, minTokensToKeep?: number | null): void;
}

export interface NativeOnlineSequenceStateTableHandle {
  registerSequence(
    reqId: bigint,
    seqId: bigint,
    state: NativeTensorHandle,
    seqPos: bigint,
  ): void;
  removeSequence(seqId: bigint): void;
}

export interface NativeDisaggConfigHandle {
  readonly role: string;
  readonly localPeerId: number;
  readonly enableLayerwisePipeline: boolean;
}

export interface NativeInProcessKvTransferBackendHandle {
  registerPeerPool(peerId: number, peerPool: NativePagedKvPoolHandle): void;
}

export interface CoalescedPageRunInfo {
  localByteOffset: bigint;
  remoteByteOffset: bigint;
  byteLen: number;
  pageCount: number;
  startSrcPage: number;
  startDstPage: number;
}

export interface NativeDisaggregatedKvTransferPortHandle {
  readonly role: string;
}

export interface NativeDisaggregatedKvTransferPortCtor {
  new (
    config: NativeDisaggConfigHandle,
    kvManager: NativeKvCacheManagerHandle,
    scheduler: NativeContinuousBatchSchedulerHandle,
    backend: NativeInProcessKvTransferBackendHandle,
    telemetry?: NativeLiveTelemetrySidecarHandle | null,
  ): NativeDisaggregatedKvTransferPortHandle;
  coalescePageRuns(
    srcPages: number[],
    dstPages: number[],
    pageBytes: bigint,
  ): CoalescedPageRunInfo[];
}

export interface WeightSwapReceiptInfo {
  previousGen: bigint;
  activeGen: bigint;
  swappedTensorCount: number;
}

export interface NativeWeightHotSwapCoordinatorHandle {
  readonly currentWeightGen: bigint;
  pushWeightCutover(
    newBank: NativeWeightBankHandle,
    expectedPrevGen?: bigint | null,
  ): WeightSwapReceiptInfo;
  commitWeightCutover(expectedActiveGen: bigint): void;
  rollbackWeightCutover(): WeightSwapReceiptInfo;
}

export interface NativeMultiLoraBatchDispatcherHandle {
  readonly adapterCount: number;
}

export interface NativeSpeculativeDecodeCoordinatorHandle {
  readonly ready: boolean;
}

export interface NativeFrontierSpeculativeBridgeHandle {
  readonly strategyDescriptor: string;
}

export interface NativeFrontierSpeculativeBridgeCtor {
  newMtp(
    dModel: number,
    vocabSize: number,
    numDepths?: number | null,
    verifyLen?: number | null,
    seed?: bigint | null,
  ): NativeFrontierSpeculativeBridgeHandle;
}

export interface TokenStreamFrameInfo {
  reqId: bigint;
  tokenId: number;
  seqPos: number;
  logprob?: number | null;
}

export interface NativeInMemoryFrameTransportHandle {
  injectTokenFrame(
    reqId: bigint,
    tokenId: number,
    seqPos: number,
    logprob?: number | null,
    isFinal?: boolean | null,
  ): void;
  drainOutbound(): TokenStreamFrameInfo[];
}

export interface NativeOnlineSubgraphRecSysHookHandle {
  readonly isCpu: boolean;
}

export interface ServingResponseInfo {
  pipelineKind: string;
  stepsExecuted: number;
  generatedTokens: number[];
  latencyUs: bigint;
  deadlineMet: boolean;
  safetyClamped: boolean;
}

export interface NativePipelineRegistryHandle {
  readonly routeCount: number;
  hasRoute(route: string): boolean;
  registerAutoregressive(
    route: string,
    runtime: NativeBoundModelRuntimeHandle,
    sampling: NativeSamplingParamsHandle,
    stopEval: NativeStopCriteriaEvaluatorHandle,
    seed: bigint,
  ): void;
  registerEncoder(
    route: string,
    runtime: NativeBoundModelRuntimeHandle,
    pooling?: string | null,
    l2Normalize?: boolean | null,
  ): void;
  registerDenoisingFlow(
    route: string,
    runtime: NativeBoundModelRuntimeHandle,
    latentShape: number[],
    timeEmbedDim?: number | null,
    shift?: number | null,
  ): void;
  registerDiscreteDiffusion(
    route: string,
    runtime: NativeBoundModelRuntimeHandle,
    vocabSize: number,
    dModel: number,
    genLen?: number | null,
    tidarBlockLen?: number | null,
    seed?: bigint | null,
  ): void;
  registerWorldRollout(route: string, runtime: NativeBoundModelRuntimeHandle): void;
  registerRealtimeControl(
    route: string,
    runtime: NativeBoundModelRuntimeHandle,
    lower: Float32Array,
    upper: Float32Array,
    defaultHz?: number | null,
    historyWindow?: number | null,
  ): void;
  routeKind(route: string): string;
  executeTensor(
    route: string,
    inputTensor: NativeTensorHandle,
    reqId?: bigint | null,
    maxSteps?: number | null,
  ): ServingResponseInfo;
}

export interface NativeServingEngineHandle {
  readonly modelId: string;
  readonly activeWeightGeneration: bigint;
  sloSnapshot(): ServingSloSnapshotInfo;
  gracefulDrain(timeoutMs: bigint): boolean;
}

export interface KvLayerTelemetryRecInfo {
  reqIdRaw: bigint;
  timestampNs: bigint;
  kvBwGbps: number;
  coalesceRatio: number;
  cqLatencyUs: number;
  layerIdx: number;
  recordKind: number;
  flags: number;
}

export interface NativeBoundedTelemetryRingHandle {
  tryPush(
    reqIdRaw: bigint,
    kvBwGbps: number,
    coalesceRatio?: number | null,
    cqLatencyUs?: number | null,
    layerIdx?: number | null,
    recordKind?: number | null,
    flags?: number | null,
    currentIter?: bigint | null,
  ): boolean;
  drainBatch(maxBatch: number): KvLayerTelemetryRecInfo[];
  readonly enqueuedTotal: bigint;
  readonly droppedTotal: bigint;
  readonly lastDropIter: bigint;
}

export interface ServeEnumCatalogInfo {
  msa2OffloadBlockTokens: number;
  msa2OffloadHeadDim: number;
  msa2OffloadPageBytes: number;
  kvQuantKinds: string[];
  pageLeaseKinds: string[];
  waitOutcomes: string[];
}

// ============================================================================
// Layer 6: synop-framework Wave C DTOs & Handles
// ============================================================================

export interface StepSummaryInfo {
  step: number;
  loss: number;
  gradNorm: number;
  weightGeneration: bigint;
  metrics: CheckpointMetricEntry[];
}

export interface NativeStepSummaryHandle {
  readonly step: number;
  readonly loss: number;
  readonly gradNorm: number;
  readonly weightGeneration: bigint;
  readonly metrics: CheckpointMetricEntry[];
  toInfo(): StepSummaryInfo;
}

export interface TrainRunSummaryInfo {
  totalSteps: number;
  stoppedEarly: boolean;
  finalLoss: number;
  finalWeightGeneration: bigint;
  lastMetrics: CheckpointMetricEntry[];
}

export interface NativeTrainRunSummaryHandle {
  readonly totalSteps: number;
  readonly stoppedEarly: boolean;
  readonly finalLoss: number;
  readonly finalWeightGeneration: bigint;
  readonly lastMetrics: CheckpointMetricEntry[];
  toInfo(): TrainRunSummaryInfo;
}

export interface FrameworkRuntimeCatalogInfo {
  callbackActions: string[];
  trainEventKinds: string[];
  exportedSymbolCount: number;
}

// ============================================================================
// Wave C Native Addon Surface (Layer 4-6 newly added exports)
// ============================================================================

export interface NativeWaveCAddon {
  // Layer 4: synop-model
  modelGpt2ByteToUnicode(): string[];
  NativeByteLevelBpeTokenizer: new (
    vocab: Record<string, number>,
    merges?: ModelBpeMergePair[] | null,
    specialTokens?: number[] | null,
  ) => NativeByteLevelBpeTokenizerHandle;
  NativeWordPieceTokenizer: new (
    vocab: Record<string, number>,
    continuingPrefix?: string | null,
    specialTokens?: number[] | null,
    lowercase?: boolean | null,
  ) => NativeWordPieceTokenizerHandle;
  NativeUnigramTokenizer: new (
    pieces: ModelUnigramPiece[],
    specialTokens?: number[] | null,
    addDummyPrefix?: boolean | null,
  ) => NativeUnigramTokenizerHandle;
  NativeTokenizerRegistry: new () => NativeTokenizerRegistryHandle;
  NativeWeightKeyMapper: new () => NativeWeightKeyMapperHandle;
  NativeShardedWeightManifest: new (
    formatFamily: string,
    shardPaths: string[],
    shardByteSizes: bigint[],
    shardDigests: Buffer[],
  ) => NativeShardedWeightManifestHandle;
  NativeQatStePolicy: new (
    dualAxis?: boolean | null,
    stochasticBwdRounding?: boolean | null,
    clampGradOutsideRange?: boolean | null,
  ) => NativeQatStePolicyHandle;
  NativeModalityPayload: new (
    kind: string,
    primary: NativeTensorHandle,
  ) => NativeModalityPayloadHandle;
  NativeModalityCodecRegistry: new () => NativeModalityCodecRegistryHandle;
  modelInspectWeightSourceBytes(
    arch: NativeBuiltArchitectureHandle,
    format: string,
    raw: Buffer,
  ): ModelWeightSourceInfo;
  modelParseJsonKind(jsonStr: string): string;
  modelListBuiltinRecipeSpecs(): ModelRecipeSpecInfo[];
  NativeModelGraphBuilder: new (
    modelId?: string | null,
    hiddenSize?: number | null,
  ) => NativeModelGraphBuilderHandle;
  NativeKvCachePrecisionSpec: new (
    kDtype: string,
    vDtype: string,
    scaleDtype?: string | null,
    descaleGranularity?: string | null,
    kScaling?: string | null,
    vScaling?: string | null,
    allowFp8QkGemm?: boolean | null,
    forceFp32SoftmaxLse?: boolean | null,
    quantGroupSize?: number | null,
  ) => NativeKvCachePrecisionSpecHandle;
  NativeModalitySpanHeader: new (
    tokenOffset: number,
    tokenLen: number,
    encoderRole?: string | null,
    kind?: string | null,
    flags?: number | null,
  ) => NativeModalitySpanHeaderHandle;
  NativeEncoderProjectorBridge: new (
    kind: string,
    encoderRole: string,
    targetRole: string,
    outputDim: number,
    projectorRole?: string | null,
    requiresFp32Coords?: boolean | null,
  ) => NativeEncoderProjectorBridgeHandle;
  modelInspectArchitectureTopology(
    arch: NativeBuiltArchitectureHandle,
  ): ModelArchitectureTopologyInfo;
  modelArchitectureCatalog(): ModelArchitectureCatalog;

  // Layer 5: synop-serve
  NativeTokenBudgetPlanner: NativeTokenBudgetPlannerCtor;
  NativeLogitProcessorChain: new () => NativeLogitProcessorChainHandle;
  NativeOnlineSequenceStateTable: new (
    pool: NativePagedStatePoolHandle,
  ) => NativeOnlineSequenceStateTableHandle;
  NativeDisaggConfig: new (
    role?: string | null,
    localPeerId?: number | null,
    enableLayerwisePipeline?: boolean | null,
  ) => NativeDisaggConfigHandle;
  NativeInProcessKvTransferBackend: new (
    srcPool: NativePagedKvPoolHandle,
  ) => NativeInProcessKvTransferBackendHandle;
  NativeDisaggregatedKvTransferPort: NativeDisaggregatedKvTransferPortCtor;
  NativeWeightHotSwapCoordinator: new (
    adapterBank: NativeAdapterBankHandle,
    telemetry?: NativeLiveTelemetrySidecarHandle | null,
  ) => NativeWeightHotSwapCoordinatorHandle;
  NativeMultiLoraBatchDispatcher: new (
    adapterBank: NativeAdapterBankHandle,
    maxActiveAdaptersPerBatch?: number | null,
    telemetry?: NativeLiveTelemetrySidecarHandle | null,
  ) => NativeMultiLoraBatchDispatcherHandle;
  NativeSpeculativeDecodeCoordinator: new (
    runtime: NativeBoundModelRuntimeHandle,
    kvManager: NativeKvCacheManagerHandle,
    sampler: NativeStatelessTokenSamplerHandle,
    maxDraftTokens?: number | null,
    maxBatchCandidates?: number | null,
    statePool?: NativePagedStatePoolHandle | null,
    telemetry?: NativeLiveTelemetrySidecarHandle | null,
  ) => NativeSpeculativeDecodeCoordinatorHandle;
  NativeFrontierSpeculativeBridge: NativeFrontierSpeculativeBridgeCtor;
  NativeInMemoryFrameTransport: new () => NativeInMemoryFrameTransportHandle;
  NativeOnlineSubgraphRecSysHook: new () => NativeOnlineSubgraphRecSysHookHandle;
  NativePipelineRegistry: new () => NativePipelineRegistryHandle;
  NativeServingEngine: new (
    modelId: string,
    runtime: NativeBoundModelRuntimeHandle,
    stateBank: NativeModelStateContainerHandle,
    kvManager: NativeKvCacheManagerHandle,
    prefixCache: NativePrefixRadixCacheHandle,
    sampler: NativeStatelessTokenSamplerHandle,
    telemetry: NativeLiveTelemetrySidecarHandle,
    governance: NativeAdmissionGovernanceControllerHandle,
    maxQueueDepth?: number | null,
  ) => NativeServingEngineHandle;
  NativeBoundedTelemetryRing: new (
    capacityPow2?: number | null,
  ) => NativeBoundedTelemetryRingHandle;
  serveEnumCatalog(): ServeEnumCatalogInfo;

  // Layer 6: synop-framework
  NativeStepSummary: new (
    step: number,
    loss: number,
    gradNorm?: number | null,
    weightGeneration?: bigint | null,
    metricKeys?: string[] | null,
    metricVals?: number[] | null,
  ) => NativeStepSummaryHandle;
  NativeTrainRunSummary: new (
    totalSteps: number,
    stoppedEarly: boolean,
    finalLoss: number,
    finalWeightGeneration?: bigint | null,
    metricKeys?: string[] | null,
    metricVals?: number[] | null,
  ) => NativeTrainRunSummaryHandle;
  frameworkRuntimeCatalog(): FrameworkRuntimeCatalogInfo;
}

// ============================================================================
// Module Augmentations for Newly Added Methods on Existing Layer 4-6 Handles
// ============================================================================

declare module "./native.js" {
  interface SynopNativeAddon extends NativeWaveCAddon {}

  // Layer 4: synop-model
  interface NativeWeightBankHandle {
    verifyComplete(): boolean;
  }

  interface NativeAdapterBankHandle {
    registerAdapter(
      adapterId: number,
      name: string,
      role: string,
      layers: NativeAdapterLayerWeightsHandle[],
      kind?: string | null,
    ): bigint;
    swapActiveAdapter(adapterId?: number | null): bigint;
    unloadAdapter(adapterId: number): bigint;
  }

  interface NativeBoundModelRuntimeHandle {
    readonly adapterCount: number;
  }

  interface NativeParamTransformCtor {
    spectralNorm(
      uVec: NativeTensorHandle,
      powerIterations?: number | null,
      eps?: number | null,
    ): NativeParamTransformHandle;
    semiStructured2To4(
      mask24: NativeTensorHandle,
      innerAxis?: number | null,
    ): NativeParamTransformHandle;
  }

  // Layer 5: synop-serve
  interface NativeSamplingParamsHandle {
    readonly topK: number;
    readonly topP: number;
  }

  interface NativeKvCacheManagerHandle {
    readonly pinnedPages: number;
    writePageTensors(
      seqId: bigint,
      logicalPageIdx: number,
      kPage: NativeTensorHandle,
      vPage: NativeTensorHandle,
    ): number;
    readPageTensors(seqId: bigint, logicalPageIdx: number): NativeTensorHandle[] | null;
  }

  interface NativeContinuousBatchSchedulerHandle {
    commitStepProgress(
      seqId: bigint,
      promptTokensAdvanced: number,
      decodeTokensAdded: number,
      allocatedKvPages: number,
      finished: boolean,
    ): void;
  }

  interface NativeDecodeGraphBucketRunnerHandle {
    snapshotStats(): DecodeBucketStatsInfo[];
  }

  interface NativeAdmissionGovernanceControllerHandle {
    setTenantPolicy(
      tenantId: bigint,
      maxInFlightReqs?: number | null,
      fairShareWeight?: number | null,
      priorityTier?: number | null,
    ): void;
    fairnessPriorityScore(tenantId: bigint, waitUs: bigint): bigint;
  }

  interface NativeOffloadedSparseKvPrefetcherHandle {
    stats(): OffloadPrefetchStatsInfo;
  }

  interface NativeLockFreeHdrHistogramHandle {
    minMaxUs(): MinMaxUsInfo;
  }

  interface NativeLiveTelemetrySidecarHandle {
    recordQueueWaitUs(us: bigint): void;
  }

  // Layer 6: synop-framework
  interface NativeTrainConfigHandle {
    readonly logEvery: number;
    readonly evalEvery: number | null;
    readonly checkpointEvery: number | null;
    readonly weightSyncEvery: number | null;
  }

  interface NativeCallbackChainHandle {
    emitStepEnd(
      step: number,
      loss: number,
      metricKeys?: string[] | null,
      metricVals?: number[] | null,
    ): string;
  }
}
