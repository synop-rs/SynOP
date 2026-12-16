import {
  native,
  type HierarchicalExchangeInfo,
  type KvClipStatsInfo,
  type NativeDeviceMeshHandle,
  type NativeMagiSparsePlanHandle,
  type NcclAbiInfo,
  type PipelineActionItem,
  type StageScheduleResult,
} from "./native.js";
import type {
  DistRuntimeCatalog,
  FragmentCausalBoundInfo,
  Fsdp2StepTelemetryInfo,
  LatentEpCommStatsInfo,
  MoeRouteEntry,
  NativeColwiseParallelLinearHandle,
  NativeCommStreamPoolHandle,
  NativeDTensorHandle,
  NativeDTensorSpecHandle,
  NativeDdpGroupHandle,
  NativeFsdpShardedParamHandle,
  NativeFullyShardConfigHandle,
  NativeFullyShardedModelHandle,
  NativeLatentMoEAllToAllDispatcherHandle,
  NativeMagiSparseCpEngineHandle,
  NativeMoEAllToAllDispatcherHandle,
  NativePipelineSchedule1F1BHandle,
  NativePlacementHandle,
  NativeRingAttentionCpHandle,
  NativeRowwiseParallelLinearHandle,
  NativeTensorParallelMlpHandle,
  NativeUlyssesAllToAllCpHandle,
  NcclDetailedAbiInfo,
  NcclEnumEntry,
  SeqChunkSliceInfo,
} from "./native_wave_a.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export type {
  DistRuntimeCatalog,
  FragmentCausalBoundInfo,
  Fsdp2StepTelemetryInfo,
  HierarchicalExchangeInfo,
  KvClipStatsInfo,
  LatentEpCommStatsInfo,
  MoeRouteEntry,
  NcclAbiInfo,
  NcclDetailedAbiInfo,
  NcclEnumEntry,
  PipelineActionItem,
  SeqChunkSliceInfo,
  StageScheduleResult,
};

export interface LatentMoEForwardOutput {
  outputs: Tensor[];
  stats: LatentEpCommStatsInfo;
}

const toF32 = (v: Float32Array | readonly number[]): Float32Array =>
  v instanceof Float32Array ? v : Float32Array.from(v);

const MESH_HANDLE = Symbol("synop.dist.meshHandle");
const PLACEMENT_HANDLE = Symbol("synop.dist.placementHandle");
const MAGISPARSE_PLAN_HANDLE = Symbol("synop.dist.magisparsePlanHandle");
const FSDP_CFG_HANDLE = Symbol("synop.dist.fsdpCfgHandle");

export class Placement {
  readonly [PLACEMENT_HANDLE]: NativePlacementHandle;

  /** @internal */
  static _fromNative(handle: NativePlacementHandle): Placement {
    return new Placement(handle);
  }

  private constructor(handle: NativePlacementHandle) {
    this[PLACEMENT_HANDLE] = handle;
  }

  static shard(dim: number): Placement {
    return new Placement(native.NativePlacement.shard(dim));
  }

  static replicate(): Placement {
    return new Placement(native.NativePlacement.replicate());
  }

  static partial(reduceOp?: "sum" | "avg" | "mean" | "max" | "min" | "prod"): Placement {
    return new Placement(native.NativePlacement.partial(reduceOp ?? null));
  }

  get kind(): string {
    return this[PLACEMENT_HANDLE].kind;
  }

  get shardDim(): number | null {
    return this[PLACEMENT_HANDLE].shardDim;
  }

  equals(other: Placement): boolean {
    return this[PLACEMENT_HANDLE].equals(other[PLACEMENT_HANDLE]);
  }

  repr(): string {
    return this[PLACEMENT_HANDLE].repr();
  }
}

export class DeviceMesh {
  readonly [MESH_HANDLE]: NativeDeviceMeshHandle;

  /** @internal */
  static _fromNative(handle: NativeDeviceMeshHandle): DeviceMesh {
    return new DeviceMesh(handle);
  }

  private constructor(handle: NativeDeviceMeshHandle) {
    this[MESH_HANDLE] = handle;
  }

  static inProcess(meshShape: readonly number[], dimNames: readonly string[]): DeviceMesh {
    return new DeviceMesh(native.NativeDeviceMesh.inProcess([...meshShape], [...dimNames]));
  }

  get meshShape(): number[] {
    return this[MESH_HANDLE].meshShape;
  }

  get dimNames(): string[] {
    return this[MESH_HANDLE].dimNames;
  }

  get ndim(): number {
    return this[MESH_HANDLE].ndim;
  }

  get worldSize(): number {
    return this[MESH_HANDLE].worldSize;
  }

  dimSize(dimName: string): number {
    return this[MESH_HANDLE].dimSize(dimName);
  }

  coordOf(globalRank: number): number[] {
    return this[MESH_HANDLE].coordOf(globalRank);
  }

  globalRankAt(coords: readonly number[]): number {
    return this[MESH_HANDLE].globalRankAt([...coords]);
  }

  axisGroupRanks(dimName: string): number[][] {
    return this[MESH_HANDLE].axisGroupRanks(dimName);
  }

  flatten(dimNames: readonly string[], mergedName: string): DeviceMesh {
    return new DeviceMesh(this[MESH_HANDLE].flatten([...dimNames], mergedName));
  }

  repr(): string {
    return this[MESH_HANDLE].repr();
  }
}

export function initDeviceMesh(
  meshShape: readonly number[],
  dimNames: readonly string[],
): DeviceMesh {
  return DeviceMesh._fromNative(native.distInitDeviceMesh([...meshShape], [...dimNames]));
}

const DTENSOR_SPEC_WRAP = Symbol("synop.dist.dtensorSpecWrap");

export class DTensorSpec {
  readonly #inner: NativeDTensorSpecHandle;

  constructor(globalShape: readonly number[], placements: readonly Placement[], dtype?: string);
  /** @internal */
  constructor(handle: NativeDTensorSpecHandle, token: typeof DTENSOR_SPEC_WRAP);
  constructor(
    shapeOrHandle: readonly number[] | NativeDTensorSpecHandle,
    placementsOrToken: readonly Placement[] | typeof DTENSOR_SPEC_WRAP,
    dtype?: string,
  ) {
    if (placementsOrToken === DTENSOR_SPEC_WRAP) {
      this.#inner = shapeOrHandle as NativeDTensorSpecHandle;
    } else {
      this.#inner = new native.NativeDTensorSpec(
        [...(shapeOrHandle as readonly number[])],
        dtype ?? null,
        (placementsOrToken as readonly Placement[]).map((p) => p[PLACEMENT_HANDLE]),
      );
    }
  }

  /** @internal */
  static _fromNative(handle: NativeDTensorSpecHandle): DTensorSpec {
    return new DTensorSpec(handle, DTENSOR_SPEC_WRAP);
  }

  get globalShape(): number[] {
    return this.#inner.globalShape;
  }

  get dtype(): string {
    return this.#inner.dtype;
  }

  placements(): Placement[] {
    return this.#inner.placements().map((p) => Placement._fromNative(p));
  }

  localPaddedShape(mesh: DeviceMesh): number[] {
    return this.#inner.localPaddedShape(mesh[MESH_HANDLE]);
  }
}

export class DTensor {
  readonly #inner: NativeDTensorHandle;

  /** @internal */
  static _fromNative(handle: NativeDTensorHandle): DTensor {
    return new DTensor(handle);
  }

  private constructor(handle: NativeDTensorHandle) {
    this.#inner = handle;
  }

  static distribute(
    mesh: DeviceMesh,
    globalTensor: Tensor,
    placements: readonly Placement[],
  ): DTensor {
    return new DTensor(
      native.NativeDTensor.distribute(
        mesh[MESH_HANDLE],
        unwrapNativeTensor(globalTensor),
        placements.map((p) => p[PLACEMENT_HANDLE]),
      ),
    );
  }

  get globalShape(): number[] {
    return this.#inner.globalShape;
  }

  get dtype(): string {
    return this.#inner.dtype;
  }

  get localBytesPerRank(): number {
    return this.#inner.localBytesPerRank;
  }

  spec(): DTensorSpec {
    return DTensorSpec._fromNative(this.#inner.spec());
  }

  placements(): Placement[] {
    return this.#inner.placements().map((p) => Placement._fromNative(p));
  }

  localShards(): Tensor[] {
    return this.#inner.localShards().map(wrapNativeTensor);
  }

  redistribute(targetPlacements: readonly Placement[]): DTensor {
    return new DTensor(
      this.#inner.redistribute(targetPlacements.map((p) => p[PLACEMENT_HANDLE])),
    );
  }
}

export function distributeDTensor(
  mesh: DeviceMesh,
  globalTensor: Tensor,
  placements: readonly Placement[],
): DTensor {
  return DTensor._fromNative(
    native.distDistributeDtensor(
      mesh[MESH_HANDLE],
      unwrapNativeTensor(globalTensor),
      placements.map((p) => p[PLACEMENT_HANDLE]),
    ),
  );
}

export class PipelineSchedule1F1B {
  readonly #inner: NativePipelineSchedule1F1BHandle;

  constructor(numStages: number, numMicrobatches: number) {
    this.#inner = new native.NativePipelineSchedule1F1B(numStages, numMicrobatches);
  }

  stageSchedule(stageIdx: number): StageScheduleResult {
    return this.#inner.stageSchedule(stageIdx);
  }
}

export class MagiSparsePlan {
  readonly [MAGISPARSE_PLAN_HANDLE]: NativeMagiSparsePlanHandle;

  /** @internal */
  static _fromNative(handle: NativeMagiSparsePlanHandle): MagiSparsePlan {
    return new MagiSparsePlan(handle);
  }

  private constructor(handle: NativeMagiSparsePlanHandle) {
    this[MAGISPARSE_PLAN_HANDLE] = handle;
  }

  static plan(
    docLengths: readonly number[],
    chunkSize: number,
    cpSize: number,
    opts?: { policy?: "min_heap" | "topology_aware"; ranksPerNode?: number },
  ): MagiSparsePlan {
    return new MagiSparsePlan(
      native.NativeMagiSparsePlan.plan(
        [...docLengths],
        chunkSize,
        cpSize,
        opts?.policy ?? null,
        opts?.ranksPerNode ?? null,
      ),
    );
  }

  get cpSize(): number {
    return this[MAGISPARSE_PLAN_HANDLE].cpSize;
  }

  get totalTokens(): number {
    return this[MAGISPARSE_PLAN_HANDLE].totalTokens;
  }

  get paddingTokens(): number {
    return this[MAGISPARSE_PLAN_HANDLE].paddingTokens;
  }

  get rankTokens(): number[] {
    return this[MAGISPARSE_PLAN_HANDLE].rankTokens;
  }

  get rankFlops(): bigint[] {
    return this[MAGISPARSE_PLAN_HANDLE].rankFlops;
  }

  flopImbalanceRatio(): number {
    return this[MAGISPARSE_PLAN_HANDLE].flopImbalanceRatio();
  }

  fragmentIndices(qRank: number, kRank: number): FragmentCausalBoundInfo[] {
    return this[MAGISPARSE_PLAN_HANDLE].fragmentIndices(qRank, kRank);
  }

  rankSlices(rank: number): SeqChunkSliceInfo[] {
    return this[MAGISPARSE_PLAN_HANDLE].rankSlices(rank);
  }

  neededKTokenCount(qRank: number, kRank: number): number {
    return this[MAGISPARSE_PLAN_HANDLE].neededKTokenCount(qRank, kRank);
  }

  analyzeKvClip(): KvClipStatsInfo {
    return this[MAGISPARSE_PLAN_HANDLE].analyzeKvClip();
  }

  analyzeHierarchicalKvExchange(
    mode?: "flat" | "two_stage" | "three_stage",
    ranksPerNode?: number,
  ): HierarchicalExchangeInfo {
    return this[MAGISPARSE_PLAN_HANDLE].analyzeHierarchicalKvExchange(
      mode ?? null,
      ranksPerNode ?? null,
    );
  }
}

export function planMagisparseCp(
  docLengths: readonly number[],
  chunkSize: number,
  cpSize: number,
  opts?: { policy?: "min_heap" | "topology_aware"; ranksPerNode?: number },
): MagiSparsePlan {
  return MagiSparsePlan._fromNative(
    native.distPlanMagisparseCp(
      [...docLengths],
      chunkSize,
      cpSize,
      opts?.policy ?? null,
      opts?.ranksPerNode ?? null,
    ),
  );
}

export function analyzeHierarchicalKvExchange(
  plan: MagiSparsePlan,
  mode?: "flat" | "two_stage" | "three_stage",
  ranksPerNode?: number,
): HierarchicalExchangeInfo {
  return native.distAnalyzeHierarchicalKvExchange(
    plan[MAGISPARSE_PLAN_HANDLE],
    mode ?? null,
    ranksPerNode ?? null,
  );
}

export class MagiSparseCpEngine {
  readonly #inner: NativeMagiSparseCpEngineHandle;

  constructor(
    mesh: DeviceMesh,
    cpAxis: number,
    dR: number,
    blockTokens: number,
    topKBlocks: number,
  ) {
    this.#inner = new native.NativeMagiSparseCpEngine(
      mesh[MESH_HANDLE],
      cpAxis,
      dR,
      blockTokens,
      topKBlocks,
    );
  }

  get blockTokens(): number {
    return this.#inner.blockTokens;
  }

  get topKBlocks(): number {
    return this.#inner.topKBlocks;
  }
}

export class ColwiseParallelLinear {
  readonly #inner: NativeColwiseParallelLinearHandle;

  private constructor(handle: NativeColwiseParallelLinearHandle) {
    this.#inner = handle;
  }

  static fromFullWeight(
    mesh: DeviceMesh,
    tpDimName: string,
    wFull: Float32Array | readonly number[],
    outFeatures: number,
    inFeatures: number,
    sequenceParallelInput = false,
  ): ColwiseParallelLinear {
    return new ColwiseParallelLinear(
      native.NativeColwiseParallelLinear.fromFullWeight(
        mesh[MESH_HANDLE],
        tpDimName,
        toF32(wFull),
        outFeatures,
        inFeatures,
        sequenceParallelInput,
      ),
    );
  }

  get outFeaturesLocal(): number {
    return this.#inner.outFeaturesLocal;
  }

  forward(inputs: readonly Tensor[]): Tensor[] {
    return this.#inner.forward(inputs.map(unwrapNativeTensor)).map(wrapNativeTensor);
  }
}

export class RowwiseParallelLinear {
  readonly #inner: NativeRowwiseParallelLinearHandle;

  private constructor(handle: NativeRowwiseParallelLinearHandle) {
    this.#inner = handle;
  }

  static fromFullWeight(
    mesh: DeviceMesh,
    tpDimName: string,
    wFull: Float32Array | readonly number[],
    outFeatures: number,
    inFeatures: number,
    sequenceParallelOutput = false,
  ): RowwiseParallelLinear {
    return new RowwiseParallelLinear(
      native.NativeRowwiseParallelLinear.fromFullWeight(
        mesh[MESH_HANDLE],
        tpDimName,
        toF32(wFull),
        outFeatures,
        inFeatures,
        sequenceParallelOutput,
      ),
    );
  }

  get inFeaturesLocal(): number {
    return this.#inner.inFeaturesLocal;
  }

  forward(shardedInputs: readonly Tensor[]): Tensor[] {
    return this.#inner.forward(shardedInputs.map(unwrapNativeTensor)).map(wrapNativeTensor);
  }
}

export class TensorParallelMlp {
  readonly #inner: NativeTensorParallelMlpHandle;

  private constructor(handle: NativeTensorParallelMlpHandle) {
    this.#inner = handle;
  }

  static fromFullWeights(
    mesh: DeviceMesh,
    tpDimName: string,
    w1Full: Float32Array | readonly number[],
    w2Full: Float32Array | readonly number[],
    hiddenDim: number,
    ffnDim: number,
    sequenceParallel = false,
  ): TensorParallelMlp {
    return new TensorParallelMlp(
      native.NativeTensorParallelMlp.fromFullWeights(
        mesh[MESH_HANDLE],
        tpDimName,
        toF32(w1Full),
        toF32(w2Full),
        hiddenDim,
        ffnDim,
        sequenceParallel,
      ),
    );
  }

  forward(inputs: readonly Tensor[]): Tensor[] {
    return this.#inner.forward(inputs.map(unwrapNativeTensor)).map(wrapNativeTensor);
  }
}

export class RingAttentionCp {
  readonly #inner: NativeRingAttentionCpHandle;

  constructor(mesh: DeviceMesh, cpDimName: string, causal = true) {
    this.#inner = new native.NativeRingAttentionCp(mesh[MESH_HANDLE], cpDimName, causal);
  }

  forward(
    qChunks: readonly Tensor[],
    kChunks: readonly Tensor[],
    vChunks: readonly Tensor[],
  ): Tensor[] {
    return this.#inner
      .forward(
        qChunks.map(unwrapNativeTensor),
        kChunks.map(unwrapNativeTensor),
        vChunks.map(unwrapNativeTensor),
      )
      .map(wrapNativeTensor);
  }
}

export class UlyssesAllToAllCp {
  readonly #inner: NativeUlyssesAllToAllCpHandle;

  constructor(mesh: DeviceMesh, cpDimName: string, causal = true) {
    this.#inner = new native.NativeUlyssesAllToAllCp(mesh[MESH_HANDLE], cpDimName, causal);
  }

  forward(
    qChunks: readonly Tensor[],
    kChunks: readonly Tensor[],
    vChunks: readonly Tensor[],
  ): Tensor[] {
    return this.#inner
      .forward(
        qChunks.map(unwrapNativeTensor),
        kChunks.map(unwrapNativeTensor),
        vChunks.map(unwrapNativeTensor),
      )
      .map(wrapNativeTensor);
  }
}

export class MoEAllToAllDispatcher {
  readonly #inner: NativeMoEAllToAllDispatcherHandle;

  private constructor(handle: NativeMoEAllToAllDispatcherHandle) {
    this.#inner = handle;
  }

  static fromAllExpertWeights(
    mesh: DeviceMesh,
    epDimName: string,
    expertWeights: readonly (Float32Array | readonly number[])[],
    hiddenDim: number,
  ): MoEAllToAllDispatcher {
    return new MoEAllToAllDispatcher(
      native.NativeMoEAllToAllDispatcher.fromAllExpertWeights(
        mesh[MESH_HANDLE],
        epDimName,
        expertWeights.map(toF32),
        hiddenDim,
      ),
    );
  }

  forward(
    tokensPerRank: readonly Tensor[],
    topkRoutesPerRank: readonly (readonly (readonly MoeRouteEntry[])[])[],
  ): Tensor[] {
    return this.#inner
      .forward(
        tokensPerRank.map(unwrapNativeTensor),
        topkRoutesPerRank.map((r) => r.map((t) => [...t])),
      )
      .map(wrapNativeTensor);
  }
}

export class LatentMoEAllToAllDispatcher {
  readonly #inner: NativeLatentMoEAllToAllDispatcherHandle;

  constructor(
    mesh: DeviceMesh,
    epDimName: string,
    dModel: number,
    dLatent: number,
    wDown: Float32Array | readonly number[],
    wUp: Float32Array | readonly number[],
    latentExpertWeights: readonly (Float32Array | readonly number[])[],
  ) {
    this.#inner = new native.NativeLatentMoEAllToAllDispatcher(
      mesh[MESH_HANDLE],
      epDimName,
      dModel,
      dLatent,
      toF32(wDown),
      toF32(wUp),
      latentExpertWeights.map(toF32),
    );
  }

  get dLatent(): number {
    return this.#inner.dLatent;
  }

  forward(
    tokensPerRank: readonly Tensor[],
    topkRoutesPerRank: readonly (readonly (readonly MoeRouteEntry[])[])[],
  ): LatentMoEForwardOutput {
    const res = this.#inner.forward(
      tokensPerRank.map(unwrapNativeTensor),
      topkRoutesPerRank.map((r) => r.map((t) => [...t])),
    );
    return {
      outputs: res.outputs().map(wrapNativeTensor),
      stats: res.stats,
    };
  }
}

export class FullyShardConfig {
  readonly [FSDP_CFG_HANDLE]: NativeFullyShardConfigHandle;

  constructor(opts?: {
    reshardAfterForward?: boolean;
    cpuOffload?: boolean;
    coalesceAllGather?: boolean;
    coalesceReduceScatter?: boolean;
    prefetchDepth?: number;
  }) {
    this[FSDP_CFG_HANDLE] = new native.NativeFullyShardConfig(
      opts?.reshardAfterForward ?? null,
      opts?.cpuOffload ?? null,
      opts?.coalesceAllGather ?? null,
      opts?.coalesceReduceScatter ?? null,
      opts?.prefetchDepth ?? null,
    );
  }

  get prefetchDepth(): number {
    return this[FSDP_CFG_HANDLE].prefetchDepth;
  }

  get coalesceAllGather(): boolean {
    return this[FSDP_CFG_HANDLE].coalesceAllGather;
  }

  get coalesceReduceScatter(): boolean {
    return this[FSDP_CFG_HANDLE].coalesceReduceScatter;
  }

  get reshardAfterForward(): boolean {
    return this[FSDP_CFG_HANDLE].reshardAfterForward;
  }

  get cpuOffload(): boolean {
    return this[FSDP_CFG_HANDLE].cpuOffload;
  }
}

export class FullyShardedModel {
  readonly #inner: NativeFullyShardedModelHandle;
  readonly #rootCfg: FullyShardConfig;

  constructor(mesh: DeviceMesh, rootCfg: FullyShardConfig = new FullyShardConfig()) {
    this.#rootCfg = rootCfg;
    this.#inner = new native.NativeFullyShardedModel(mesh[MESH_HANDLE], rootCfg[FSDP_CFG_HANDLE]);
  }

  shardMlpUnit(
    name: string,
    hiddenDim: number,
    ffnDim: number,
    w1Init: Float32Array | readonly number[],
    w2Init: Float32Array | readonly number[],
    cfg: FullyShardConfig = this.#rootCfg,
  ): void {
    this.#inner.shardMlpUnit(
      name,
      hiddenDim,
      ffnDim,
      toF32(w1Init),
      toF32(w2Init),
      cfg[FSDP_CFG_HANDLE],
    );
  }

  get numUnits(): number {
    return this.#inner.numUnits;
  }

  get isHsdp2D(): boolean {
    return this.#inner.isHsdp2D;
  }

  get permanentDeviceBytesPerRank(): number {
    return this.#inner.permanentDeviceBytesPerRank;
  }

  get permanentHostOffloadBytesPerRank(): number {
    return this.#inner.permanentHostOffloadBytesPerRank;
  }

  finalizeRoot(): void {
    this.#inner.finalizeRoot();
  }

  lastTelemetry(): Fsdp2StepTelemetryInfo {
    return this.#inner.lastTelemetry();
  }
}

export class FsdpShardedParam {
  readonly #inner: NativeFsdpShardedParamHandle;

  private constructor(handle: NativeFsdpShardedParamHandle) {
    this.#inner = handle;
  }

  static fromF32Slice(
    worldSize: number,
    fullDims: readonly number[],
    initData: Float32Array | readonly number[],
  ): FsdpShardedParam {
    return new FsdpShardedParam(
      native.NativeFsdpShardedParam.fromF32Slice(worldSize, [...fullDims], toF32(initData)),
    );
  }

  get shardNumel(): number {
    return this.#inner.shardNumel;
  }

  get fullNumel(): number {
    return this.#inner.fullNumel;
  }

  get perRankPermanentBytes(): number {
    return this.#inner.perRankPermanentBytes;
  }

  allGatherFull(): Tensor[] {
    return this.#inner.allGatherFull().map(wrapNativeTensor);
  }
}

export class CommStreamPool {
  readonly #inner: NativeCommStreamPoolHandle;

  constructor(worldSize: number) {
    this.#inner = new native.NativeCommStreamPool(worldSize);
  }

  get worldSize(): number {
    return this.#inner.worldSize;
  }
}

export class DdpGroup {
  readonly #inner: NativeDdpGroupHandle;

  constructor(worldSize: number) {
    this.#inner = new native.NativeDdpGroup(worldSize);
  }

  syncGradients(perRankGrads: readonly Tensor[]): Tensor[] {
    return this.#inner.syncGradients(perRankGrads.map(unwrapNativeTensor)).map(wrapNativeTensor);
  }
}

export function pipeline1f1bSchedule(
  numStages: number,
  numMicrobatches: number,
  stageIdx: number,
): StageScheduleResult {
  return native.distPipeline1F1BSchedule(numStages, numMicrobatches, stageIdx);
}

export function distributeTensor(
  mesh: DeviceMesh,
  globalTensor: Tensor,
  placements: readonly string[],
): Tensor[] {
  return native
    .distDistributeTensor(mesh[MESH_HANDLE], unwrapNativeTensor(globalTensor), [...placements])
    .map(wrapNativeTensor);
}

export function ddpSyncGradients(perRankGrads: readonly Tensor[]): Tensor[] {
  return native.distDdpSyncGradients(perRankGrads.map(unwrapNativeTensor)).map(wrapNativeTensor);
}

export function fsdpShardAllGather(
  worldSize: number,
  fullDims: readonly number[],
  initData: Float32Array | readonly number[],
): Tensor[] {
  return native
    .distFsdpShardAllGather(worldSize, [...fullDims], toF32(initData))
    .map(wrapNativeTensor);
}

export function ncclInfo(): NcclAbiInfo {
  return native.distNcclInfo();
}

export function ncclAvailable(): boolean {
  return native.distNcclAvailable();
}

export function ncclSplitNocolor(): number {
  return native.distNcclSplitNocolor();
}

export function ncclAbiInfo(): NcclDetailedAbiInfo {
  return native.distNcclAbiInfo();
}

export function distRuntimeCatalog(): DistRuntimeCatalog {
  return native.distRuntimeCatalog();
}
