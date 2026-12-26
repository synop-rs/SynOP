import {
  native,
  type CalibrationMetricsInfo,
  type DecisionScoreInfo,
  type EscalationGateResult,
  type GrammarMaskResult,
  type KvRewindInfo,
  type NativeAdmissionGovernanceControllerHandle,
  type NativeByteVocabDetokenizerHandle,
  type NativeContinuousBatchSchedulerHandle,
  type NativeDecodeGraphBucketRunnerHandle,
  type NativeGrammarBitmaskFsmHandle,
  type NativeKvBlockQuantDescHandle,
  type NativeKvCacheManagerHandle,
  type NativeLiveTelemetrySidecarHandle,
  type NativeLockFreeHdrHistogramHandle,
  type NativeOffloadedSparseKvPrefetcherHandle,
  type NativePagedKvPoolHandle,
  type NativePagedStatePoolHandle,
  type NativePreemptionCoordinatorHandle,
  type NativePrefixRadixCacheHandle,
  type NativeSamplingParamsHandle,
  type NativeStateSlotHandleHandle,
  type NativeStatelessTokenSamplerHandle,
  type NativeStopCriteriaEvaluatorHandle,
  type PreemptionCandidateInput,
  type PreemptionPlanResult,
  type PrefixCacheMetricsInfo,
  type PrefixMatchInfo,
  type SampledTokenInfo,
  type ServingSloSnapshotInfo,
  type StepPlanInfo,
  type SubmittedIds,
} from "./native.js";
import type {
  CoalescedPageRunInfo,
  DecodeBucketStatsInfo,
  KvLayerTelemetryRecInfo,
  MinMaxUsInfo,
  NativeBoundedTelemetryRingHandle,
  NativeContinuousBatchSchedulerCtorWithStatics,
  NativeDisaggConfigHandle,
  NativeDisaggregatedKvTransferPortHandle,
  NativeFrontierSpeculativeBridgeHandle,
  NativeInMemoryFrameTransportHandle,
  NativeInProcessKvTransferBackendHandle,
  NativeLogitProcessorChainHandle,
  NativeMultiLoraBatchDispatcherHandle,
  NativeOnlineSequenceStateTableHandle,
  NativeOnlineSubgraphRecSysHookHandle,
  NativePipelineRegistryHandle,
  NativeServingEngineHandle,
  NativeSpeculativeDecodeCoordinatorHandle,
  NativeTokenBudgetPlannerHandle,
  NativeWeightHotSwapCoordinatorHandle,
  OffloadPrefetchStatsInfo,
  ServeEnumCatalogInfo,
  ServingResponseInfo,
  TokenStreamFrameInfo,
  WeightSwapReceiptInfo,
} from "./native_wave_c.js";
import {
  AdapterBank,
  BoundModelRuntime,
  ModelStateContainer,
  WeightBank,
  unwrapNativeAdapterBank,
  unwrapNativeBoundModelRuntime,
  unwrapNativeModelStateContainer,
  unwrapNativeWeightBank,
} from "./model.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export type RecurrentKvCacheModeName = "per_loop" | "last_loop";

export type {
  CalibrationMetricsInfo,
  CoalescedPageRunInfo,
  DecisionScoreInfo,
  DecodeBucketStatsInfo,
  EscalationGateResult,
  GrammarMaskResult,
  KvLayerTelemetryRecInfo,
  KvRewindInfo,
  MinMaxUsInfo,
  OffloadPrefetchStatsInfo,
  PreemptionCandidateInput,
  PreemptionPlanResult,
  PrefixCacheMetricsInfo,
  PrefixMatchInfo,
  SampledTokenInfo,
  ServeEnumCatalogInfo,
  ServingResponseInfo,
  ServingSloSnapshotInfo,
  StepPlanInfo,
  SubmittedIds,
  TokenStreamFrameInfo,
  WeightSwapReceiptInfo,
};

const SAMPLING_PARAMS_HANDLE = Symbol("synop.serve.samplingParams");
const STOP_EVAL_HANDLE = Symbol("synop.serve.stopEval");
const TOKEN_SAMPLER_HANDLE = Symbol("synop.serve.tokenSampler");
const KV_QUANT_DESC_HANDLE = Symbol("synop.serve.kvQuantDesc");
const KV_POOL_HANDLE = Symbol("synop.serve.kvPool");
const PREFIX_CACHE_HANDLE = Symbol("synop.serve.prefixCache");
const KV_MANAGER_HANDLE = Symbol("synop.serve.kvManager");
const TOKEN_BUDGET_PLANNER_HANDLE = Symbol("synop.serve.tokenBudgetPlanner");
const SCHEDULER_HANDLE = Symbol("synop.serve.scheduler");
const ADMISSION_GOV_HANDLE = Symbol("synop.serve.admissionGovernance");
const STATE_SLOT_HANDLE = Symbol("synop.serve.stateSlot");
const STATE_POOL_HANDLE = Symbol("synop.serve.statePool");
const TELEMETRY_HANDLE = Symbol("synop.serve.telemetry");
const DISAGG_CONFIG_HANDLE = Symbol("synop.serve.disaggConfig");
const IN_PROCESS_KV_BACKEND_HANDLE = Symbol("synop.serve.inProcessKvBackend");

function toF32(v: Float32Array | readonly number[]): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

export function monotonicNowNs(): bigint {
  return native.serveMonotonicNowNs();
}

export function serveEnumCatalog(): ServeEnumCatalogInfo {
  return native.serveEnumCatalog();
}

export class SamplingParams {
  readonly [SAMPLING_PARAMS_HANDLE]: NativeSamplingParamsHandle;
  private constructor(h: NativeSamplingParamsHandle) {
    this[SAMPLING_PARAMS_HANDLE] = h;
  }
  static greedy(maxNewTokens: number): SamplingParams {
    return new SamplingParams(native.NativeSamplingParams.greedy(maxNewTokens));
  }
  static stochastic(opts?: {
    seed?: bigint | number;
    temperature?: number;
    topK?: number;
    topP?: number;
    maxNewTokens?: number;
    minP?: number;
    repetitionPenalty?: number;
  }): SamplingParams {
    return new SamplingParams(
      native.NativeSamplingParams.stochastic(
        opts?.seed === undefined ? null : BigInt(opts.seed),
        opts?.temperature ?? null,
        opts?.topK ?? null,
        opts?.topP ?? null,
        opts?.maxNewTokens ?? null,
        opts?.minP ?? null,
        opts?.repetitionPenalty ?? null,
      ),
    );
  }
  get seed(): bigint {
    return this[SAMPLING_PARAMS_HANDLE].seed;
  }
  get temperature(): number {
    return this[SAMPLING_PARAMS_HANDLE].temperature;
  }
  get topK(): number {
    return this[SAMPLING_PARAMS_HANDLE].topK;
  }
  get topP(): number {
    return this[SAMPLING_PARAMS_HANDLE].topP;
  }
  get maxNewTokens(): number {
    return this[SAMPLING_PARAMS_HANDLE].maxNewTokens;
  }
  get isGreedy(): boolean {
    return this[SAMPLING_PARAMS_HANDLE].isGreedy;
  }
}

export class StopCriteriaEvaluator {
  readonly [STOP_EVAL_HANDLE]: NativeStopCriteriaEvaluatorHandle;
  constructor(
    eosTokenIds: readonly number[],
    maxNewTokens: number,
    opts?: { minNewTokens?: number; stopSequences?: readonly (readonly number[])[] },
  ) {
    this[STOP_EVAL_HANDLE] = new native.NativeStopCriteriaEvaluator(
      [...eosTokenIds],
      maxNewTokens,
      opts?.minNewTokens ?? null,
      opts?.stopSequences ? opts.stopSequences.map((s) => [...s]) : null,
    );
  }
  evaluate(
    prevGenerated: readonly number[],
    newToken: number,
    newGeneratedLen: number,
    grammarAccept = false,
  ): string {
    return this[STOP_EVAL_HANDLE].evaluate(
      [...prevGenerated],
      newToken,
      newGeneratedLen,
      grammarAccept,
    );
  }
}

export class StatelessTokenSampler {
  readonly [TOKEN_SAMPLER_HANDLE]: NativeStatelessTokenSamplerHandle;
  constructor(seed: bigint | number = 42n) {
    this[TOKEN_SAMPLER_HANDLE] = new native.NativeStatelessTokenSampler(BigInt(seed));
  }
  sampleStep(
    logits: Float32Array | readonly number[],
    params: SamplingParams,
    opts?: {
      seqId?: bigint | number;
      stepIndex?: bigint | number;
      generatedLen?: number;
      prevCumLogprob?: number;
      historyTokens?: readonly number[];
      eosTokenIds?: readonly number[];
    },
  ): SampledTokenInfo {
    return this[TOKEN_SAMPLER_HANDLE].sampleStep(
      toF32(logits),
      params[SAMPLING_PARAMS_HANDLE],
      opts?.seqId === undefined ? null : BigInt(opts.seqId),
      opts?.stepIndex === undefined ? null : BigInt(opts.stepIndex),
      opts?.generatedLen ?? null,
      opts?.prevCumLogprob ?? null,
      opts?.historyTokens ? [...opts.historyTokens] : null,
      opts?.eosTokenIds ? [...opts.eosTokenIds] : null,
    );
  }
}

export function applyNoRepeatNgram(
  logits: Float32Array | readonly number[],
  historyTokens: readonly number[],
  ngramSize: number,
): Float32Array {
  return native.serveApplyNoRepeatNgram(toF32(logits), [...historyTokens], ngramSize);
}

export class GrammarBitmaskFsm {
  readonly #inner: NativeGrammarBitmaskFsmHandle;
  private constructor(h: NativeGrammarBitmaskFsmHandle) {
    this.#inner = h;
  }
  static fromAllowedTokens(vocabSize: number, allowedTokens: readonly number[]): GrammarBitmaskFsm {
    return new GrammarBitmaskFsm(
      native.NativeGrammarBitmaskFsm.fromAllowedTokens(vocabSize, [...allowedTokens]),
    );
  }
  applyMask(
    logits: Float32Array | readonly number[],
    stateId = 0,
    seqId: bigint | number = 1n,
  ): GrammarMaskResult {
    return this.#inner.applyMask(toF32(logits), stateId, BigInt(seqId));
  }
}

export class KvBlockQuantDesc {
  readonly [KV_QUANT_DESC_HANDLE]: NativeKvBlockQuantDescHandle;
  private constructor(h: NativeKvBlockQuantDescHandle) {
    this[KV_QUANT_DESC_HANDLE] = h;
  }
  static denseF32(
    pageSizeTokens: number,
    numKvHeads: number,
    headDim: number,
    numLayers: number,
  ): KvBlockQuantDesc {
    return new KvBlockQuantDesc(
      native.NativeKvBlockQuantDesc.denseF32(pageSizeTokens, numKvHeads, headDim, numLayers),
    );
  }
  get blockBytes(): bigint {
    return this[KV_QUANT_DESC_HANDLE].blockBytes;
  }
  get pageSizeTokens(): number {
    return this[KV_QUANT_DESC_HANDLE].pageSizeTokens;
  }
  get quantFingerprint(): number {
    return this[KV_QUANT_DESC_HANDLE].quantFingerprint;
  }
}

export class PagedKvPool {
  readonly [KV_POOL_HANDLE]: NativePagedKvPoolHandle;
  constructor(quantDesc: KvBlockQuantDesc, totalBlocks: number) {
    this[KV_POOL_HANDLE] = new native.NativePagedKvPool(
      quantDesc[KV_QUANT_DESC_HANDLE],
      totalBlocks,
    );
  }
  get totalBlocks(): number {
    return this[KV_POOL_HANDLE].totalBlocks;
  }
  get freeBlocks(): number {
    return this[KV_POOL_HANDLE].freeBlocks;
  }
  get pinnedBlocks(): number {
    return this[KV_POOL_HANDLE].pinnedBlocks;
  }
}

export class PrefixRadixCache {
  readonly [PREFIX_CACHE_HANDLE]: NativePrefixRadixCacheHandle;
  constructor(pool: PagedKvPool, quantDesc: KvBlockQuantDesc, maxCachedPages: number) {
    this[PREFIX_CACHE_HANDLE] = new native.NativePrefixRadixCache(
      pool[KV_POOL_HANDLE],
      quantDesc[KV_QUANT_DESC_HANDLE],
      maxCachedPages,
    );
  }
  insertPromptPages(
    promptTokens: readonly number[],
    opts?: { adapterSlotId?: bigint | number; mmHash?: Buffer | Uint8Array },
  ): bigint {
    const mh =
      opts?.mmHash === undefined
        ? null
        : Buffer.isBuffer(opts.mmHash)
          ? opts.mmHash
          : Buffer.from(opts.mmHash);
    return this[PREFIX_CACHE_HANDLE].insertPromptPages(
      [...promptTokens],
      opts?.adapterSlotId === undefined ? null : BigInt(opts.adapterSlotId),
      mh,
    );
  }
  matchPrefix(
    promptTokens: readonly number[],
    opts?: { adapterSlotId?: bigint | number; mmHash?: Buffer | Uint8Array },
  ): PrefixMatchInfo {
    const mh =
      opts?.mmHash === undefined
        ? null
        : Buffer.isBuffer(opts.mmHash)
          ? opts.mmHash
          : Buffer.from(opts.mmHash);
    return this[PREFIX_CACHE_HANDLE].matchPrefix(
      [...promptTokens],
      opts?.adapterSlotId === undefined ? null : BigInt(opts.adapterSlotId),
      mh,
    );
  }
  metrics(): PrefixCacheMetricsInfo {
    return this[PREFIX_CACHE_HANDLE].metrics();
  }
}

export class KvCacheManager {
  readonly [KV_MANAGER_HANDLE]: NativeKvCacheManagerHandle;
  constructor(pool: PagedKvPool, quantDesc: KvBlockQuantDesc) {
    this[KV_MANAGER_HANDLE] = new native.NativeKvCacheManager(
      pool[KV_POOL_HANDLE],
      quantDesc[KV_QUANT_DESC_HANDLE],
    );
  }
  get freePages(): number {
    return this[KV_MANAGER_HANDLE].freePages;
  }
  get usedPages(): number {
    return this[KV_MANAGER_HANDLE].usedPages;
  }
  get pinnedPages(): number {
    return this[KV_MANAGER_HANDLE].pinnedPages;
  }
  allocateSequence(
    reqId: bigint | number,
    seqId: bigint | number,
    initialPages: number,
  ): void {
    this[KV_MANAGER_HANDLE].allocateSequence(BigInt(reqId), BigInt(seqId), initialPages);
  }
  setSequenceTokenLen(seqId: bigint | number, tokenLen: number): void {
    this[KV_MANAGER_HANDLE].setSequenceTokenLen(BigInt(seqId), tokenLen);
  }
  writePageTensors(
    seqId: bigint | number,
    logicalPageIdx: number,
    kPage: Tensor,
    vPage: Tensor,
  ): number {
    return this[KV_MANAGER_HANDLE].writePageTensors(
      BigInt(seqId),
      logicalPageIdx,
      unwrapNativeTensor(kPage),
      unwrapNativeTensor(vPage),
    );
  }
  readPageTensors(seqId: bigint | number, logicalPageIdx: number): [Tensor, Tensor] | null {
    const pair = this[KV_MANAGER_HANDLE].readPageTensors(BigInt(seqId), logicalPageIdx);
    if (!pair) {
      return null;
    }
    const k = pair[0];
    const v = pair[1];
    if (!k || !v) {
      return null;
    }
    return [wrapNativeTensor(k), wrapNativeTensor(v)];
  }
  rewindSequencePages(seqId: bigint | number, newTokenLen: number): KvRewindInfo {
    return this[KV_MANAGER_HANDLE].rewindSequencePages(BigInt(seqId), newTokenLen);
  }
  freeSequence(seqId: bigint | number): number {
    return this[KV_MANAGER_HANDLE].freeSequence(BigInt(seqId));
  }
}

export class TokenBudgetPlanner {
  readonly [TOKEN_BUDGET_PLANNER_HANDLE]: NativeTokenBudgetPlannerHandle;
  private constructor(h: NativeTokenBudgetPlannerHandle) {
    this[TOKEN_BUDGET_PLANNER_HANDLE] = h;
  }
  static defaultPlanner(): TokenBudgetPlanner {
    return new TokenBudgetPlanner(native.NativeTokenBudgetPlanner.defaultPlanner());
  }
  get stepTokenBudget(): number {
    return this[TOKEN_BUDGET_PLANNER_HANDLE].stepTokenBudget;
  }
  get maxPrefillChunkTokens(): number {
    return this[TOKEN_BUDGET_PLANNER_HANDLE].maxPrefillChunkTokens;
  }
  get maxRunningSeqs(): number {
    return this[TOKEN_BUDGET_PLANNER_HANDLE].maxRunningSeqs;
  }
  get kvPageSize(): number {
    return this[TOKEN_BUDGET_PLANNER_HANDLE].kvPageSize;
  }
}

export class ContinuousBatchScheduler {
  readonly [SCHEDULER_HANDLE]: NativeContinuousBatchSchedulerHandle;
  constructor(opts?: { maxQueueDepth?: number; defaultTenantQuota?: number }) {
    this[SCHEDULER_HANDLE] = new native.NativeContinuousBatchScheduler(
      opts?.maxQueueDepth ?? null,
      opts?.defaultTenantQuota ?? null,
    );
  }
  static withPlanner(
    planner: TokenBudgetPlanner,
    opts?: { maxQueueDepth?: number; defaultTenantQuota?: number },
  ): ContinuousBatchScheduler {
    const ctor = native.NativeContinuousBatchScheduler as NativeContinuousBatchSchedulerCtorWithStatics;
    const handle = ctor.withPlanner(
      planner[TOKEN_BUDGET_PLANNER_HANDLE],
      opts?.maxQueueDepth ?? null,
      opts?.defaultTenantQuota ?? null,
    );
    const inst = Object.create(ContinuousBatchScheduler.prototype) as ContinuousBatchScheduler;
    Object.defineProperty(inst, SCHEDULER_HANDLE, { value: handle, enumerable: false });
    return inst;
  }
  submitRequest(
    promptTokens: readonly number[],
    opts?: { maxNewTokens?: number; tenantId?: number; priority?: number },
  ): SubmittedIds {
    return this[SCHEDULER_HANDLE].submitRequest(
      [...promptTokens],
      opts?.maxNewTokens ?? null,
      opts?.tenantId ?? null,
      opts?.priority ?? null,
    );
  }
  planNextStep(opts?: {
    availableKvPages?: number;
    availableHostSwapPages?: number;
    availableStateSlots?: number;
  }): StepPlanInfo {
    return this[SCHEDULER_HANDLE].planNextStep(
      opts?.availableKvPages ?? null,
      opts?.availableHostSwapPages ?? null,
      opts?.availableStateSlots ?? null,
    );
  }
  commitStepProgress(
    seqId: bigint | number,
    promptTokensAdvanced: number,
    decodeTokensAdded: number,
    allocatedKvPages: number,
    finished: boolean,
  ): void {
    this[SCHEDULER_HANDLE].commitStepProgress(
      BigInt(seqId),
      promptTokensAdvanced,
      decodeTokensAdded,
      allocatedKvPages,
      finished,
    );
  }
  get activeSequenceCount(): number {
    return this[SCHEDULER_HANDLE].activeSequenceCount;
  }
}

export class DecodeGraphBucketRunner {
  readonly #inner: NativeDecodeGraphBucketRunnerHandle;
  constructor(buckets?: readonly number[]) {
    this.#inner = new native.NativeDecodeGraphBucketRunner(buckets ? [...buckets] : null);
  }
  selectBucket(actualBatch: number): number | null {
    return this.#inner.selectBucket(actualBatch);
  }
  markCaptured(bucket: number): void {
    this.#inner.markCaptured(bucket);
  }
  snapshotStats(): DecodeBucketStatsInfo[] {
    return this.#inner.snapshotStats();
  }
}

export class ByteVocabDetokenizer {
  readonly #inner: NativeByteVocabDetokenizerHandle;
  constructor(vocabBytes: readonly (Buffer | Uint8Array)[], specialIds?: readonly number[]) {
    this.#inner = new native.NativeByteVocabDetokenizer(
      vocabBytes.map((b) => (Buffer.isBuffer(b) ? b : Buffer.from(b))),
      specialIds ? [...specialIds] : null,
    );
  }
  pushToken(tokenId: number): string {
    return this.#inner.pushToken(tokenId);
  }
  flush(): string {
    return this.#inner.flush();
  }
}

export class AdmissionGovernanceController {
  readonly [ADMISSION_GOV_HANDLE]: NativeAdmissionGovernanceControllerHandle;
  constructor(opts?: { maxConcurrent?: number; maxQueued?: number; maxKvUtilReject?: number }) {
    this[ADMISSION_GOV_HANDLE] = new native.NativeAdmissionGovernanceController(
      opts?.maxConcurrent ?? null,
      opts?.maxQueued ?? null,
      opts?.maxKvUtilReject ?? null,
    );
  }
  checkAndReserve(
    tenantId: bigint | number,
    estKvPages: number,
    curKvUtil: number,
    curQueued: number,
  ): number {
    return this[ADMISSION_GOV_HANDLE].checkAndReserve(
      BigInt(tenantId),
      estKvPages,
      curKvUtil,
      curQueued,
    );
  }
  setTenantPolicy(
    tenantId: bigint | number,
    opts?: { maxInFlightReqs?: number; fairShareWeight?: number; priorityTier?: number },
  ): void {
    this[ADMISSION_GOV_HANDLE].setTenantPolicy(
      BigInt(tenantId),
      opts?.maxInFlightReqs ?? null,
      opts?.fairShareWeight ?? null,
      opts?.priorityTier ?? null,
    );
  }
  release(tenantId: bigint | number, relKvPages: number, genTokens: bigint | number): void {
    this[ADMISSION_GOV_HANDLE].release(BigInt(tenantId), relKvPages, BigInt(genTokens));
  }
  fairnessPriorityScore(tenantId: bigint | number, waitUs: bigint | number): bigint {
    return this[ADMISSION_GOV_HANDLE].fairnessPriorityScore(BigInt(tenantId), BigInt(waitUs));
  }
}

export class OffloadedSparseKvPrefetcher {
  readonly #inner: NativeOffloadedSparseKvPrefetcherHandle;
  constructor(opts?: {
    blockTokens?: number;
    headDim?: number;
    hbmCacheCapacityPages?: number;
  }) {
    this.#inner = new native.NativeOffloadedSparseKvPrefetcher(
      opts?.blockTokens ?? null,
      opts?.headDim ?? null,
      opts?.hbmCacheCapacityPages ?? null,
    );
  }
  offloadBlock(
    layerIdx: number,
    blockId: number,
    values: Float32Array | readonly number[],
  ): number {
    return this.#inner.offloadBlock(layerIdx, blockId, toF32(values));
  }
  scheduleLookaheadPrefetch(targetLayer: number, blockIds: readonly number[]): number {
    return this.#inner.scheduleLookaheadPrefetch(targetLayer, [...blockIds]);
  }
  stats(): OffloadPrefetchStatsInfo {
    return this.#inner.stats();
  }
}

export class StateSlotHandle {
  readonly [STATE_SLOT_HANDLE]: NativeStateSlotHandleHandle;
  /** @internal */
  static _fromNative(h: NativeStateSlotHandleHandle): StateSlotHandle {
    return new StateSlotHandle(h);
  }
  private constructor(h: NativeStateSlotHandleHandle) {
    this[STATE_SLOT_HANDLE] = h;
  }
  get slotIndex(): number {
    return this[STATE_SLOT_HANDLE].slotIndex;
  }
  get generation(): number {
    return this[STATE_SLOT_HANDLE].generation;
  }
}

export class PagedStatePool {
  readonly [STATE_POOL_HANDLE]: NativePagedStatePoolHandle;
  constructor(maxSlots: number) {
    this[STATE_POOL_HANDLE] = new native.NativePagedStatePool(maxSlots);
  }
  get availableSlots(): number {
    return this[STATE_POOL_HANDLE].availableSlots;
  }
  allocateSsmSlot(
    seqId: bigint | number,
    state: Tensor,
    seqPos: bigint | number = 0n,
  ): StateSlotHandle {
    return StateSlotHandle._fromNative(
      this[STATE_POOL_HANDLE].allocateSsmSlot(
        BigInt(seqId),
        unwrapNativeTensor(state),
        BigInt(seqPos),
      ),
    );
  }
  createCowSnapshot(handle: StateSlotHandle, reasonFlags = 0): bigint {
    return this[STATE_POOL_HANDLE].createCowSnapshot(handle[STATE_SLOT_HANDLE], reasonFlags);
  }
  freeSlot(handle: StateSlotHandle): void {
    this[STATE_POOL_HANDLE].freeSlot(handle[STATE_SLOT_HANDLE]);
  }
}

export class PreemptionCoordinator {
  readonly #inner: NativePreemptionCoordinatorHandle;
  constructor(opts?: {
    policy?: "recompute" | "swap" | "adaptive";
    swapRecomputeTokenThreshold?: number;
    watermarkPages?: number;
  }) {
    this.#inner = new native.NativePreemptionCoordinator(
      opts?.policy ?? null,
      opts?.swapRecomputeTokenThreshold ?? null,
      opts?.watermarkPages ?? null,
    );
  }
  planPreemptions(
    candidates: readonly PreemptionCandidateInput[],
    deficitPages: number,
    hostSwapPagesAvail: number,
  ): PreemptionPlanResult {
    return this.#inner.planPreemptions([...candidates], deficitPages, hostSwapPagesAvail);
  }
}

export class LockFreeHdrHistogram {
  readonly #inner: NativeLockFreeHdrHistogramHandle;
  constructor() {
    this.#inner = new native.NativeLockFreeHdrHistogram();
  }
  recordUs(latencyUs: bigint | number): void {
    this.#inner.recordUs(BigInt(latencyUs));
  }
  get count(): bigint {
    return this.#inner.count;
  }
  get meanUs(): number {
    return this.#inner.meanUs;
  }
  minMaxUs(): MinMaxUsInfo {
    return this.#inner.minMaxUs();
  }
  percentileUs(quantile: number): bigint {
    return this.#inner.percentileUs(quantile);
  }
}

export class LiveTelemetrySidecar {
  readonly [TELEMETRY_HANDLE]: NativeLiveTelemetrySidecarHandle;
  constructor(opts?: { seed?: bigint | number; samplingRatePpm?: number }) {
    this[TELEMETRY_HANDLE] = new native.NativeLiveTelemetrySidecar(
      opts?.seed === undefined ? null : BigInt(opts.seed),
      opts?.samplingRatePpm ?? null,
    );
  }
  recordTtftUs(us: bigint | number): void {
    this[TELEMETRY_HANDLE].recordTtftUs(BigInt(us));
  }
  recordTpotUs(us: bigint | number): void {
    this[TELEMETRY_HANDLE].recordTpotUs(BigInt(us));
  }
  recordQueueWaitUs(us: bigint | number): void {
    this[TELEMETRY_HANDLE].recordQueueWaitUs(BigInt(us));
  }
  recordKvPages(used: number, total: number): void {
    this[TELEMETRY_HANDLE].recordKvPages(used, total);
  }
  recordPrefixLookup(hit: bigint | number, total: bigint | number): void {
    this[TELEMETRY_HANDLE].recordPrefixLookup(BigInt(hit), BigInt(total));
  }
  recordSpecVerify(acc: bigint | number, prop: bigint | number): void {
    this[TELEMETRY_HANDLE].recordSpecVerify(BigInt(acc), BigInt(prop));
  }
  snapshot(): ServingSloSnapshotInfo {
    return this[TELEMETRY_HANDLE].snapshot();
  }
}

// ============================================================================
// Wave C Serving Engines, Disagg KV, Hot-Swap, Multi-LoRA, Speculative & Pipelines
// ============================================================================

export class LogitProcessorChain {
  readonly #inner: NativeLogitProcessorChainHandle;
  constructor() {
    this.#inner = new native.NativeLogitProcessorChain();
  }
  addNoRepeatNgram(ngramSize: number): void {
    this.#inner.addNoRepeatNgram(ngramSize);
  }
  addTypicalWarper(opts?: { mass?: number; minTokensToKeep?: number }): void {
    this.#inner.addTypicalWarper(opts?.mass ?? null, opts?.minTokensToKeep ?? null);
  }
  addEtaWarper(opts?: { epsilon?: number; minTokensToKeep?: number }): void {
    this.#inner.addEtaWarper(opts?.epsilon ?? null, opts?.minTokensToKeep ?? null);
  }
  addEpsilonWarper(opts?: { epsilon?: number; minTokensToKeep?: number }): void {
    this.#inner.addEpsilonWarper(opts?.epsilon ?? null, opts?.minTokensToKeep ?? null);
  }
}

export class OnlineSequenceStateTable {
  readonly #inner: NativeOnlineSequenceStateTableHandle;
  constructor(pool: PagedStatePool) {
    this.#inner = new native.NativeOnlineSequenceStateTable(pool[STATE_POOL_HANDLE]);
  }
  registerSequence(
    reqId: bigint | number,
    seqId: bigint | number,
    state: Tensor,
    seqPos: bigint | number = 0n,
  ): void {
    this.#inner.registerSequence(
      BigInt(reqId),
      BigInt(seqId),
      unwrapNativeTensor(state),
      BigInt(seqPos),
    );
  }
  removeSequence(seqId: bigint | number): void {
    this.#inner.removeSequence(BigInt(seqId));
  }
}

export class DisaggConfig {
  readonly [DISAGG_CONFIG_HANDLE]: NativeDisaggConfigHandle;
  constructor(opts?: {
    role?: "hybrid" | "prefill" | "decode" | string;
    localPeerId?: number;
    enableLayerwisePipeline?: boolean;
  }) {
    this[DISAGG_CONFIG_HANDLE] = new native.NativeDisaggConfig(
      opts?.role ?? null,
      opts?.localPeerId ?? null,
      opts?.enableLayerwisePipeline ?? null,
    );
  }
  get role(): string {
    return this[DISAGG_CONFIG_HANDLE].role;
  }
  get localPeerId(): number {
    return this[DISAGG_CONFIG_HANDLE].localPeerId;
  }
  get enableLayerwisePipeline(): boolean {
    return this[DISAGG_CONFIG_HANDLE].enableLayerwisePipeline;
  }
}

export class InProcessKvTransferBackend {
  readonly [IN_PROCESS_KV_BACKEND_HANDLE]: NativeInProcessKvTransferBackendHandle;
  constructor(srcPool: PagedKvPool) {
    this[IN_PROCESS_KV_BACKEND_HANDLE] = new native.NativeInProcessKvTransferBackend(
      srcPool[KV_POOL_HANDLE],
    );
  }
  registerPeerPool(peerId: number, peerPool: PagedKvPool): void {
    this[IN_PROCESS_KV_BACKEND_HANDLE].registerPeerPool(peerId, peerPool[KV_POOL_HANDLE]);
  }
}

export class DisaggregatedKvTransferPort {
  readonly #inner: NativeDisaggregatedKvTransferPortHandle;
  constructor(
    config: DisaggConfig,
    kvManager: KvCacheManager,
    scheduler: ContinuousBatchScheduler,
    backend: InProcessKvTransferBackend,
    telemetry?: LiveTelemetrySidecar,
  ) {
    this.#inner = new native.NativeDisaggregatedKvTransferPort(
      config[DISAGG_CONFIG_HANDLE],
      kvManager[KV_MANAGER_HANDLE],
      scheduler[SCHEDULER_HANDLE],
      backend[IN_PROCESS_KV_BACKEND_HANDLE],
      telemetry ? telemetry[TELEMETRY_HANDLE] : null,
    );
  }
  get role(): string {
    return this.#inner.role;
  }
  static coalescePageRuns(
    srcPages: readonly number[],
    dstPages: readonly number[],
    pageBytes: bigint | number,
  ): CoalescedPageRunInfo[] {
    return native.NativeDisaggregatedKvTransferPort.coalescePageRuns(
      [...srcPages],
      [...dstPages],
      BigInt(pageBytes),
    );
  }
}

export class WeightHotSwapCoordinator {
  readonly #inner: NativeWeightHotSwapCoordinatorHandle;
  constructor(adapterBank: AdapterBank, telemetry?: LiveTelemetrySidecar) {
    this.#inner = new native.NativeWeightHotSwapCoordinator(
      unwrapNativeAdapterBank(adapterBank),
      telemetry ? telemetry[TELEMETRY_HANDLE] : null,
    );
  }
  get currentWeightGen(): bigint {
    return this.#inner.currentWeightGen;
  }
  pushWeightCutover(
    newBank: WeightBank,
    expectedPrevGen?: bigint | number,
  ): WeightSwapReceiptInfo {
    return this.#inner.pushWeightCutover(
      unwrapNativeWeightBank(newBank),
      expectedPrevGen === undefined ? null : BigInt(expectedPrevGen),
    );
  }
  commitWeightCutover(expectedActiveGen: bigint | number): void {
    this.#inner.commitWeightCutover(BigInt(expectedActiveGen));
  }
  rollbackWeightCutover(): WeightSwapReceiptInfo {
    return this.#inner.rollbackWeightCutover();
  }
}

export class MultiLoraBatchDispatcher {
  readonly #inner: NativeMultiLoraBatchDispatcherHandle;
  constructor(
    adapterBank: AdapterBank,
    opts?: { maxActiveAdaptersPerBatch?: number; telemetry?: LiveTelemetrySidecar },
  ) {
    this.#inner = new native.NativeMultiLoraBatchDispatcher(
      unwrapNativeAdapterBank(adapterBank),
      opts?.maxActiveAdaptersPerBatch ?? null,
      opts?.telemetry ? opts.telemetry[TELEMETRY_HANDLE] : null,
    );
  }
  get adapterCount(): number {
    return this.#inner.adapterCount;
  }
}

export class SpeculativeDecodeCoordinator {
  readonly #inner: NativeSpeculativeDecodeCoordinatorHandle;
  constructor(
    runtime: BoundModelRuntime,
    kvManager: KvCacheManager,
    sampler: StatelessTokenSampler,
    opts?: {
      maxDraftTokens?: number;
      maxBatchCandidates?: number;
      statePool?: PagedStatePool;
      telemetry?: LiveTelemetrySidecar;
    },
  ) {
    this.#inner = new native.NativeSpeculativeDecodeCoordinator(
      unwrapNativeBoundModelRuntime(runtime),
      kvManager[KV_MANAGER_HANDLE],
      sampler[TOKEN_SAMPLER_HANDLE],
      opts?.maxDraftTokens ?? null,
      opts?.maxBatchCandidates ?? null,
      opts?.statePool ? opts.statePool[STATE_POOL_HANDLE] : null,
      opts?.telemetry ? opts.telemetry[TELEMETRY_HANDLE] : null,
    );
  }
  get ready(): boolean {
    return this.#inner.ready;
  }
}

export class FrontierSpeculativeBridge {
  readonly #inner: NativeFrontierSpeculativeBridgeHandle;
  private constructor(h: NativeFrontierSpeculativeBridgeHandle) {
    this.#inner = h;
  }
  static newMtp(
    dModel: number,
    vocabSize: number,
    opts?: { numDepths?: number; verifyLen?: number; seed?: bigint | number },
  ): FrontierSpeculativeBridge {
    return new FrontierSpeculativeBridge(
      native.NativeFrontierSpeculativeBridge.newMtp(
        dModel,
        vocabSize,
        opts?.numDepths ?? null,
        opts?.verifyLen ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  get strategyDescriptor(): string {
    return this.#inner.strategyDescriptor;
  }
}

export class InMemoryFrameTransport {
  readonly #inner: NativeInMemoryFrameTransportHandle;
  constructor() {
    this.#inner = new native.NativeInMemoryFrameTransport();
  }
  injectTokenFrame(
    reqId: bigint | number,
    tokenId: number,
    seqPos: number,
    opts?: { logprob?: number; isFinal?: boolean },
  ): void {
    this.#inner.injectTokenFrame(
      BigInt(reqId),
      tokenId,
      seqPos,
      opts?.logprob ?? null,
      opts?.isFinal ?? null,
    );
  }
  drainOutbound(): TokenStreamFrameInfo[] {
    return this.#inner.drainOutbound();
  }
}

export class OnlineSubgraphRecSysHook {
  readonly #inner: NativeOnlineSubgraphRecSysHookHandle;
  constructor() {
    this.#inner = new native.NativeOnlineSubgraphRecSysHook();
  }
  get isCpu(): boolean {
    return this.#inner.isCpu;
  }
}

export class PipelineRegistry {
  readonly #inner: NativePipelineRegistryHandle;
  constructor() {
    this.#inner = new native.NativePipelineRegistry();
  }
  get routeCount(): number {
    return this.#inner.routeCount;
  }
  hasRoute(route: string): boolean {
    return this.#inner.hasRoute(route);
  }
  registerAutoregressive(
    route: string,
    runtime: BoundModelRuntime,
    sampling: SamplingParams,
    stopEval: StopCriteriaEvaluator,
    seed: bigint | number = 42n,
  ): void {
    this.#inner.registerAutoregressive(
      route,
      unwrapNativeBoundModelRuntime(runtime),
      sampling[SAMPLING_PARAMS_HANDLE],
      stopEval[STOP_EVAL_HANDLE],
      BigInt(seed),
    );
  }
  registerEncoder(
    route: string,
    runtime: BoundModelRuntime,
    opts?: { pooling?: "mean" | "cls" | "last" | string; l2Normalize?: boolean },
  ): void {
    this.#inner.registerEncoder(
      route,
      unwrapNativeBoundModelRuntime(runtime),
      opts?.pooling ?? null,
      opts?.l2Normalize ?? null,
    );
  }
  registerDenoisingFlow(
    route: string,
    runtime: BoundModelRuntime,
    latentShape: readonly number[],
    opts?: { timeEmbedDim?: number; shift?: number },
  ): void {
    this.#inner.registerDenoisingFlow(
      route,
      unwrapNativeBoundModelRuntime(runtime),
      [...latentShape],
      opts?.timeEmbedDim ?? null,
      opts?.shift ?? null,
    );
  }
  registerDiscreteDiffusion(
    route: string,
    runtime: BoundModelRuntime,
    vocabSize: number,
    dModel: number,
    opts?: { genLen?: number; tidarBlockLen?: number; seed?: bigint | number },
  ): void {
    this.#inner.registerDiscreteDiffusion(
      route,
      unwrapNativeBoundModelRuntime(runtime),
      vocabSize,
      dModel,
      opts?.genLen ?? null,
      opts?.tidarBlockLen ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  registerWorldRollout(route: string, runtime: BoundModelRuntime): void {
    this.#inner.registerWorldRollout(route, unwrapNativeBoundModelRuntime(runtime));
  }
  registerRealtimeControl(
    route: string,
    runtime: BoundModelRuntime,
    lower: Float32Array | readonly number[],
    upper: Float32Array | readonly number[],
    opts?: { defaultHz?: number; historyWindow?: number },
  ): void {
    this.#inner.registerRealtimeControl(
      route,
      unwrapNativeBoundModelRuntime(runtime),
      toF32(lower),
      toF32(upper),
      opts?.defaultHz ?? null,
      opts?.historyWindow ?? null,
    );
  }
  routeKind(route: string): string {
    return this.#inner.routeKind(route);
  }
  executeTensor(
    route: string,
    inputTensor: Tensor,
    opts?: { reqId?: bigint | number; maxSteps?: number },
  ): ServingResponseInfo {
    return this.#inner.executeTensor(
      route,
      unwrapNativeTensor(inputTensor),
      opts?.reqId === undefined ? null : BigInt(opts.reqId),
      opts?.maxSteps ?? null,
    );
  }
}

export class ServingEngine {
  readonly #inner: NativeServingEngineHandle;
  constructor(
    modelId: string,
    runtime: BoundModelRuntime,
    stateBank: ModelStateContainer,
    kvManager: KvCacheManager,
    prefixCache: PrefixRadixCache,
    sampler: StatelessTokenSampler,
    telemetry: LiveTelemetrySidecar,
    governance: AdmissionGovernanceController,
    opts?: { maxQueueDepth?: number },
  ) {
    this.#inner = new native.NativeServingEngine(
      modelId,
      unwrapNativeBoundModelRuntime(runtime),
      unwrapNativeModelStateContainer(stateBank),
      kvManager[KV_MANAGER_HANDLE],
      prefixCache[PREFIX_CACHE_HANDLE],
      sampler[TOKEN_SAMPLER_HANDLE],
      telemetry[TELEMETRY_HANDLE],
      governance[ADMISSION_GOV_HANDLE],
      opts?.maxQueueDepth ?? null,
    );
  }
  get modelId(): string {
    return this.#inner.modelId;
  }
  get activeWeightGeneration(): bigint {
    return this.#inner.activeWeightGeneration;
  }
  sloSnapshot(): ServingSloSnapshotInfo {
    return this.#inner.sloSnapshot();
  }
  gracefulDrain(timeoutMs: bigint | number): boolean {
    return this.#inner.gracefulDrain(BigInt(timeoutMs));
  }
}

export class BoundedTelemetryRing {
  readonly #inner: NativeBoundedTelemetryRingHandle;
  constructor(capacityPow2?: number) {
    this.#inner = new native.NativeBoundedTelemetryRing(capacityPow2 ?? null);
  }
  tryPush(
    reqIdRaw: bigint | number,
    kvBwGbps: number,
    opts?: {
      coalesceRatio?: number;
      cqLatencyUs?: number;
      layerIdx?: number;
      recordKind?: number;
      flags?: number;
      currentIter?: bigint | number;
    },
  ): boolean {
    return this.#inner.tryPush(
      BigInt(reqIdRaw),
      kvBwGbps,
      opts?.coalesceRatio ?? null,
      opts?.cqLatencyUs ?? null,
      opts?.layerIdx ?? null,
      opts?.recordKind ?? null,
      opts?.flags ?? null,
      opts?.currentIter === undefined ? null : BigInt(opts.currentIter),
    );
  }
  drainBatch(maxBatch: number): KvLayerTelemetryRecInfo[] {
    return this.#inner.drainBatch(maxBatch);
  }
  get enqueuedTotal(): bigint {
    return this.#inner.enqueuedTotal;
  }
  get droppedTotal(): bigint {
    return this.#inner.droppedTotal;
  }
  get lastDropIter(): bigint {
    return this.#inner.lastDropIter;
  }
}

// ============================================================================
// Calibrated Decision Scoring, Calibration Metrics, Temperature Scaling & Escalation Gate
// ============================================================================

export function scoreDecisionCandidates(
  rawLogScores: readonly number[],
  temperature = 1.0,
  ordinalLevels?: readonly number[] | null,
): DecisionScoreInfo {
  return native.serveScoreDecisionCandidates(
    [...rawLogScores],
    temperature,
    ordinalLevels ? [...ordinalLevels] : null,
  );
}

export function computeCalibrationMetrics(
  probsFlat: readonly number[],
  numSamples: number,
  numClasses: number,
  targets: readonly number[],
  numBins = 10,
): CalibrationMetricsInfo {
  return native.serveComputeCalibrationMetrics(
    [...probsFlat],
    numSamples,
    numClasses,
    [...targets],
    numBins,
  );
}

export function fitTemperatureNewton(
  logitsFlat: readonly number[],
  numSamples: number,
  numClasses: number,
  targets: readonly number[],
  maxIters = 50,
): number {
  return native.serveFitTemperatureNewton(
    [...logitsFlat],
    numSamples,
    numClasses,
    [...targets],
    maxIters,
  );
}

export function evaluateEscalationGate(
  probs: readonly number[],
  minConfidence = 0.7,
  minMargin = 0.15,
  maxNormalizedEntropy = 0.65,
): EscalationGateResult {
  return native.serveEvaluateEscalationGate(
    [...probs],
    minConfidence,
    minMargin,
    maxNormalizedEntropy,
  );
}

export function recurrentKvEffectiveSlots(
  mode: RecurrentKvCacheModeName,
  maxLoops: number,
): number {
  return native.serveRecurrentKvEffectiveSlots(mode, maxLoops);
}

/**
 * Computes the exact binary-partition midpoint dyadic eviction order over `[0, numGroups)`
 * for SubCubic-LLM weight input-sum (`I^W`) vs. KV-cache co-management.
 */
export function subcubicDyadicEvictionOrder(numGroups: number): number[] {
  return native.serveSubcubicDyadicEvictionOrder(numGroups);
}
