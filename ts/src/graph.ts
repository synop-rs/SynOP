import {
  native,
  type GraphNodeInfo,
  type GraphValueInfo,
  type LoopExecutionInfo,
  type MemoryPlanInfo,
  type NativeGraphBuilderHandle,
  type NativeGraphExecutorHandle,
  type NativeIrGraphHandle,
  type PassReportInfo,
} from "./native.js";
import type {
  AttentionMaskScheduleInfo,
  CompiledJitKernelDescriptor,
  GeneralFusionReportInfo,
  GraphCompilerCatalog,
  GraphDispatchResolution,
  GraphNodeDetailInfo,
  GraphValueDetailInfo,
  NativeGraphTracerHandle,
  NativeLoopedGraphRunnerHandle,
  NativeMemoryPlanHandle,
  NativePointsToAliasDbHandle,
  NativeSymEngineHandle,
  NativeSymExprHandle,
  NativeSymVarHandleHandle,
  NativeSymbolicGuardCacheHandle,
  NativeTieredJitEngineHandle,
  NativeTracedTensorHandle,
  NativeValueIdHandle,
  SlotSpecInfo,
  SymBinding,
  SymBoundsInfo,
  ValueLiveIntervalInfo,
} from "./native_wave_a.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export type {
  AttentionMaskScheduleInfo,
  CompiledJitKernelDescriptor,
  GeneralFusionReportInfo,
  GraphCompilerCatalog,
  GraphDispatchResolution,
  GraphNodeDetailInfo,
  GraphNodeInfo,
  GraphValueDetailInfo,
  GraphValueInfo,
  LoopExecutionInfo,
  MemoryPlanInfo,
  PassReportInfo,
  SlotSpecInfo,
  SymBinding,
  SymBoundsInfo,
  ValueLiveIntervalInfo,
};

export interface GraphPassOutcome {
  graph: IrGraph;
  count: number;
}

export interface FusionPassOutcome {
  graph: IrGraph;
  fusedAddRmsnorm: number;
  fusedBiasAct: number;
}

export interface GeneralFusionOutcome {
  graph: IrGraph;
  report: GeneralFusionReportInfo;
}

export interface OptimizeOutcome {
  graph: IrGraph;
  report: PassReportInfo;
}

const toF32 = (v: Float32Array | readonly number[]): Float32Array =>
  v instanceof Float32Array ? v : Float32Array.from(v);

const GRAPH_HANDLE = Symbol("synop.graph.irHandle");
const MEMORY_PLAN_HANDLE = Symbol("synop.graph.memoryPlanHandle");
const TRACED_TENSOR_HANDLE = Symbol("synop.graph.tracedTensorHandle");
const SYM_EXPR_HANDLE = Symbol("synop.graph.symExprHandle");
const VALUE_ID_WRAP = Symbol("synop.graph.valueIdWrap");

export class ValueId {
  readonly #inner: NativeValueIdHandle;

  constructor(id: number);
  /** @internal */
  constructor(handle: NativeValueIdHandle, token: typeof VALUE_ID_WRAP);
  constructor(idOrHandle: number | NativeValueIdHandle, token?: typeof VALUE_ID_WRAP) {
    if (token === VALUE_ID_WRAP) {
      this.#inner = idOrHandle as NativeValueIdHandle;
    } else {
      this.#inner = new native.NativeValueId(idOrHandle as number);
    }
  }

  /** @internal */
  static _fromNative(handle: NativeValueIdHandle): ValueId {
    return new ValueId(handle, VALUE_ID_WRAP);
  }

  get id(): number {
    return this.#inner.id;
  }

  repr(): string {
    return this.#inner.repr();
  }
}

export class MemoryPlan {
  readonly [MEMORY_PLAN_HANDLE]: NativeMemoryPlanHandle;

  /** @internal */
  static _fromNative(handle: NativeMemoryPlanHandle): MemoryPlan {
    return new MemoryPlan(handle);
  }

  private constructor(handle: NativeMemoryPlanHandle) {
    this[MEMORY_PLAN_HANDLE] = handle;
  }

  static fromGraph(graph: IrGraph): MemoryPlan {
    return new MemoryPlan(native.NativeMemoryPlan.fromGraph(graph[GRAPH_HANDLE]));
  }

  get slotCount(): number {
    return this[MEMORY_PLAN_HANDLE].slotCount;
  }

  get naiveIntermediateBytes(): number {
    return this[MEMORY_PLAN_HANDLE].naiveIntermediateBytes;
  }

  get plannedIntermediateBytes(): number {
    return this[MEMORY_PLAN_HANDLE].plannedIntermediateBytes;
  }

  inspectSlots(): SlotSpecInfo[] {
    return this[MEMORY_PLAN_HANDLE].inspectSlots();
  }

  valueLocations(): string[] {
    return this[MEMORY_PLAN_HANDLE].valueLocations();
  }

  repr(): string {
    return this[MEMORY_PLAN_HANDLE].repr();
  }
}

export class IrGraph {
  readonly [GRAPH_HANDLE]: NativeIrGraphHandle;

  /** @internal */
  static _fromNative(handle: NativeIrGraphHandle): IrGraph {
    return new IrGraph(handle);
  }

  private constructor(handle: NativeIrGraphHandle) {
    this[GRAPH_HANDLE] = handle;
  }

  static loadAotBytes(raw: Buffer | Uint8Array): IrGraph {
    const buf = Buffer.isBuffer(raw) ? raw : Buffer.from(raw);
    return new IrGraph(native.NativeIrGraph.loadAotBytes(buf));
  }

  get numNodes(): number {
    return this[GRAPH_HANDLE].numNodes;
  }

  get numValues(): number {
    return this[GRAPH_HANDLE].numValues;
  }

  get liveComputeOps(): number {
    return this[GRAPH_HANDLE].liveComputeOps;
  }

  inspectNodes(): GraphNodeInfo[] {
    return this[GRAPH_HANDLE].inspectNodes();
  }

  inspectNodesDetailed(): GraphNodeDetailInfo[] {
    return this[GRAPH_HANDLE].inspectNodesDetailed();
  }

  inspectValues(): GraphValueInfo[] {
    return this[GRAPH_HANDLE].inspectValues();
  }

  inspectValuesDetailed(): GraphValueDetailInfo[] {
    return this[GRAPH_HANDLE].inspectValuesDetailed();
  }

  planMemory(): MemoryPlanInfo {
    return this[GRAPH_HANDLE].planMemory();
  }

  planMemoryHandle(): MemoryPlan {
    return MemoryPlan._fromNative(this[GRAPH_HANDLE].planMemoryHandle());
  }

  verifyAliasHazardFree(): boolean {
    return this[GRAPH_HANDLE].verifyAliasHazardFree();
  }

  optimize(): PassReportInfo {
    return this[GRAPH_HANDLE].optimize();
  }

  saveAotBytes(): Buffer {
    return this[GRAPH_HANDLE].saveAotBytes();
  }

  repr(): string {
    return this[GRAPH_HANDLE].repr();
  }
}

export class GraphBuilder {
  readonly #inner: NativeGraphBuilderHandle;

  constructor() {
    this.#inner = new native.NativeGraphBuilder();
  }

  input(shape: readonly number[], dtype?: string): number {
    return this.#inner.input([...shape], dtype ?? null);
  }

  param(name: string, tensor: Tensor): number {
    return this.#inner.param(name, unwrapNativeTensor(tensor));
  }

  add(a: number, b: number): number {
    return this.#inner.add(a, b);
  }

  sub(a: number, b: number): number {
    return this.#inner.sub(a, b);
  }

  mul(a: number, b: number): number {
    return this.#inner.mul(a, b);
  }

  scale(x: number, factor: number): number {
    return this.#inner.scale(x, factor);
  }

  matmul(a: number, b: number, transposeB = false): number {
    return this.#inner.matmul(a, b, transposeB);
  }

  activation(x: number, kind?: string): number {
    return this.#inner.activation(x, kind ?? null);
  }

  rmsnorm(x: number, weight: number, eps?: number): number {
    return this.#inner.rmsnorm(x, weight, eps ?? null);
  }

  swiglu(gate: number, up: number): number {
    return this.#inner.swiglu(gate, up);
  }

  setOutputs(outputs: readonly number[]): void {
    this.#inner.setOutputs([...outputs]);
  }

  build(): IrGraph {
    return IrGraph._fromNative(this.#inner.build());
  }
}

export class TracedTensor {
  readonly [TRACED_TENSOR_HANDLE]: NativeTracedTensorHandle;

  /** @internal */
  static _fromNative(handle: NativeTracedTensorHandle): TracedTensor {
    return new TracedTensor(handle);
  }

  private constructor(handle: NativeTracedTensorHandle) {
    this[TRACED_TENSOR_HANDLE] = handle;
  }

  get dims(): number[] {
    return this[TRACED_TENSOR_HANDLE].dims;
  }

  get valueId(): number {
    return this[TRACED_TENSOR_HANDLE].valueId;
  }

  get dtype(): string {
    return this[TRACED_TENSOR_HANDLE].dtype;
  }

  valueIdHandle(): ValueId {
    return ValueId._fromNative(this[TRACED_TENSOR_HANDLE].valueIdHandle());
  }
}

export class GraphTracer {
  readonly #inner: NativeGraphTracerHandle;

  constructor() {
    this.#inner = new native.NativeGraphTracer();
  }

  input(dims: readonly number[], dtype?: string): TracedTensor {
    return TracedTensor._fromNative(this.#inner.input([...dims], dtype ?? null));
  }

  add(a: TracedTensor, b: TracedTensor): TracedTensor {
    return TracedTensor._fromNative(
      this.#inner.add(a[TRACED_TENSOR_HANDLE], b[TRACED_TENSOR_HANDLE]),
    );
  }

  sub(a: TracedTensor, b: TracedTensor): TracedTensor {
    return TracedTensor._fromNative(
      this.#inner.sub(a[TRACED_TENSOR_HANDLE], b[TRACED_TENSOR_HANDLE]),
    );
  }

  mul(a: TracedTensor, b: TracedTensor): TracedTensor {
    return TracedTensor._fromNative(
      this.#inner.mul(a[TRACED_TENSOR_HANDLE], b[TRACED_TENSOR_HANDLE]),
    );
  }

  scale(x: TracedTensor, factor: number): TracedTensor {
    return TracedTensor._fromNative(this.#inner.scale(x[TRACED_TENSOR_HANDLE], factor));
  }

  relu(x: TracedTensor): TracedTensor {
    return TracedTensor._fromNative(this.#inner.relu(x[TRACED_TENSOR_HANDLE]));
  }

  gelu(x: TracedTensor): TracedTensor {
    return TracedTensor._fromNative(this.#inner.gelu(x[TRACED_TENSOR_HANDLE]));
  }

  silu(x: TracedTensor): TracedTensor {
    return TracedTensor._fromNative(this.#inner.silu(x[TRACED_TENSOR_HANDLE]));
  }

  matmul(a: TracedTensor, b: TracedTensor, transposeB = false): TracedTensor {
    return TracedTensor._fromNative(
      this.#inner.matmul(a[TRACED_TENSOR_HANDLE], b[TRACED_TENSOR_HANDLE], transposeB),
    );
  }

  swiglu(gate: TracedTensor, up: TracedTensor): TracedTensor {
    return TracedTensor._fromNative(
      this.#inner.swiglu(gate[TRACED_TENSOR_HANDLE], up[TRACED_TENSOR_HANDLE]),
    );
  }

  finish(outputs: readonly TracedTensor[]): IrGraph {
    return IrGraph._fromNative(
      this.#inner.finish(outputs.map((o) => o[TRACED_TENSOR_HANDLE])),
    );
  }
}

export class PointsToAliasDb {
  readonly #inner: NativePointsToAliasDbHandle;

  private constructor(handle: NativePointsToAliasDbHandle) {
    this.#inner = handle;
  }

  static analyze(graph: IrGraph, plan: MemoryPlan): PointsToAliasDb {
    return new PointsToAliasDb(
      native.NativePointsToAliasDb.analyze(graph[GRAPH_HANDLE], plan[MEMORY_PLAN_HANDLE]),
    );
  }

  verifyHazardFree(): boolean {
    return this.#inner.verifyHazardFree();
  }

  mayAlias(a: number, b: number): boolean {
    return this.#inner.mayAlias(a, b);
  }

  get hazardCount(): number {
    return this.#inner.hazardCount;
  }

  liveIntervals(): ValueLiveIntervalInfo[] {
    return this.#inner.liveIntervals();
  }
}

export class SymbolicGuardCache {
  readonly #inner: NativeSymbolicGuardCacheHandle;

  constructor() {
    this.#inner = new native.NativeSymbolicGuardCache();
  }

  get hits(): bigint {
    return this.#inner.hits;
  }

  get misses(): bigint {
    return this.#inner.misses;
  }

  get len(): number {
    return this.#inner.len;
  }

  isEmpty(): boolean {
    return this.#inner.isEmpty();
  }

  invalidatePrecisionEpoch(oldEpoch: bigint | number): number {
    return this.#inner.invalidatePrecisionEpoch(BigInt(oldEpoch));
  }

  invalidateAdapter(adapterTag: bigint | number): number {
    return this.#inner.invalidateAdapter(BigInt(adapterTag));
  }
}

export class GraphExecutor {
  readonly #inner: NativeGraphExecutorHandle;

  private constructor(handle: NativeGraphExecutorHandle) {
    this.#inner = handle;
  }

  static compile(
    graph: IrGraph,
    opts?: { optimize?: boolean; jit?: boolean },
  ): GraphExecutor {
    return new GraphExecutor(
      native.NativeGraphExecutor.compile(
        graph[GRAPH_HANDLE],
        opts?.optimize ?? null,
        opts?.jit ?? null,
      ),
    );
  }

  get passReport(): PassReportInfo {
    return this.#inner.passReport;
  }

  memoryPlan(): MemoryPlan {
    return MemoryPlan._fromNative(this.#inner.memoryPlan());
  }

  get liveKernelCount(): number {
    return this.#inner.liveKernelCount;
  }

  get jitKernelCount(): number {
    return this.#inner.jitKernelCount;
  }

  jitKernelInfos(): CompiledJitKernelDescriptor[] {
    return this.#inner.jitKernelInfos();
  }

  setInputF32(slot: number, data: Float32Array | readonly number[]): void {
    this.#inner.setInputF32(slot, toF32(data));
  }

  execute(): void {
    this.#inner.execute();
  }

  readOutputF32(outIdx = 0): Float32Array {
    return this.#inner.readOutputF32(outIdx);
  }

  outputTensor(outIdx = 0): Tensor {
    return wrapNativeTensor(this.#inner.outputTensor(outIdx));
  }
}

export class TieredJitEngine {
  readonly #inner: NativeTieredJitEngineHandle;

  constructor(
    graph: IrGraph,
    opts?: { tier1Threshold?: bigint | number; tier2Threshold?: bigint | number },
  ) {
    this.#inner = new native.NativeTieredJitEngine(
      graph[GRAPH_HANDLE],
      opts?.tier1Threshold === undefined ? null : BigInt(opts.tier1Threshold),
      opts?.tier2Threshold === undefined ? null : BigInt(opts.tier2Threshold),
    );
  }

  get callCount(): bigint {
    return this.#inner.callCount;
  }

  get currentTier(): string {
    return this.#inner.currentTier;
  }

  get artifactCount(): number {
    return this.#inner.artifactCount;
  }

  runF32(inputs: readonly (Float32Array | readonly number[])[]): Float32Array[] {
    return this.#inner.runF32(inputs.map(toF32));
  }

  freezeToAotV3Bytes(): Buffer {
    return this.#inner.freezeToAotV3Bytes();
  }
}

export class LoopedGraphRunner {
  readonly #inner: NativeLoopedGraphRunnerHandle;

  constructor(
    graph: IrGraph,
    opts?: { stateInputSlot?: number; stateOutputSlot?: number; optimize?: boolean },
  ) {
    this.#inner = new native.NativeLoopedGraphRunner(
      graph[GRAPH_HANDLE],
      opts?.stateInputSlot ?? null,
      opts?.stateOutputSlot ?? null,
      opts?.optimize ?? null,
    );
  }

  runLoop(
    initialState: Float32Array | readonly number[],
    maxSteps: number,
    convergenceTol?: number,
  ): LoopExecutionInfo {
    return this.#inner.runLoop(toF32(initialState), maxSteps, convergenceTol ?? null);
  }
}

export class SymExpr {
  readonly [SYM_EXPR_HANDLE]: NativeSymExprHandle;

  /** @internal */
  static _fromNative(handle: NativeSymExprHandle): SymExpr {
    return new SymExpr(handle);
  }

  private constructor(handle: NativeSymExprHandle) {
    this[SYM_EXPR_HANDLE] = handle;
  }

  static constant(v: number): SymExpr {
    return new SymExpr(native.NativeSymExpr.constant(v));
  }

  add(other: SymExpr): SymExpr {
    return new SymExpr(this[SYM_EXPR_HANDLE].add(other[SYM_EXPR_HANDLE]));
  }

  mul(other: SymExpr): SymExpr {
    return new SymExpr(this[SYM_EXPR_HANDLE].mul(other[SYM_EXPR_HANDLE]));
  }

  floorDiv(other: SymExpr): SymExpr {
    return new SymExpr(this[SYM_EXPR_HANDLE].floorDiv(other[SYM_EXPR_HANDLE]));
  }

  rem(other: SymExpr): SymExpr {
    return new SymExpr(this[SYM_EXPR_HANDLE].rem(other[SYM_EXPR_HANDLE]));
  }

  toStringRepr(): string {
    return this[SYM_EXPR_HANDLE].toStringRepr();
  }

  repr(): string {
    return this[SYM_EXPR_HANDLE].repr();
  }
}

export class SymVarHandle {
  readonly #inner: NativeSymVarHandleHandle;

  /** @internal */
  static _fromNative(handle: NativeSymVarHandleHandle): SymVarHandle {
    return new SymVarHandle(handle);
  }

  private constructor(handle: NativeSymVarHandleHandle) {
    this.#inner = handle;
  }

  get id(): number {
    return this.#inner.id;
  }

  expr(): SymExpr {
    return SymExpr._fromNative(this.#inner.expr());
  }
}

export class SymEngine {
  readonly #inner: NativeSymEngineHandle;

  constructor() {
    this.#inner = new native.NativeSymEngine();
  }

  newVar(name: string, minVal: number, maxVal: number): SymVarHandle {
    return SymVarHandle._fromNative(this.#inner.newVar(name, minVal, maxVal));
  }

  addGeConstraint(expr: SymExpr, lb: number): void {
    this.#inner.addGeConstraint(expr[SYM_EXPR_HANDLE], lb);
  }

  addDivisibleConstraint(expr: SymExpr, divisor: number): void {
    this.#inner.addDivisibleConstraint(expr[SYM_EXPR_HANDLE], divisor);
  }

  boundsOf(expr: SymExpr): SymBoundsInfo {
    return this.#inner.boundsOf(expr[SYM_EXPR_HANDLE]);
  }

  eval(expr: SymExpr, bindings: readonly SymBinding[]): number {
    return this.#inner.eval(expr[SYM_EXPR_HANDLE], [...bindings]);
  }
}

export function runLoop(
  graph: IrGraph,
  initialState: Float32Array | readonly number[],
  maxSteps: number,
  convergenceTol?: number,
): LoopExecutionInfo {
  return native.graphRunLoop(graph[GRAPH_HANDLE], toF32(initialState), maxSteps, convergenceTol ?? null);
}

export function csePass(graph: IrGraph): GraphPassOutcome {
  const res = native.graphCsePass(graph[GRAPH_HANDLE]);
  return { graph: IrGraph._fromNative(res.graph()), count: res.count };
}

export function dcePass(graph: IrGraph): GraphPassOutcome {
  const res = native.graphDcePass(graph[GRAPH_HANDLE]);
  return { graph: IrGraph._fromNative(res.graph()), count: res.count };
}

export function fusionPass(graph: IrGraph): FusionPassOutcome {
  const res = native.graphFusionPass(graph[GRAPH_HANDLE]);
  return {
    graph: IrGraph._fromNative(res.graph()),
    fusedAddRmsnorm: res.fusedAddRmsnorm,
    fusedBiasAct: res.fusedBiasAct,
  };
}

export function generalFusionPass(graph: IrGraph): GeneralFusionOutcome {
  const res = native.graphGeneralFusionPass(graph[GRAPH_HANDLE]);
  return { graph: IrGraph._fromNative(res.graph()), report: res.report };
}

export function optimizeGraph(graph: IrGraph): OptimizeOutcome {
  const res = native.graphOptimize(graph[GRAPH_HANDLE]);
  return { graph: IrGraph._fromNative(res.graph()), report: res.report };
}

export function optimizeGraphGeneral(graph: IrGraph): OptimizeOutcome {
  const res = native.graphOptimizeGeneral(graph[GRAPH_HANDLE]);
  return { graph: IrGraph._fromNative(res.graph()), report: res.report };
}

export function saveAotContainer(graph: IrGraph): Buffer {
  return native.graphSaveAotContainer(graph[GRAPH_HANDLE]);
}

export function loadAotContainer(raw: Buffer | Uint8Array): IrGraph {
  const buf = Buffer.isBuffer(raw) ? raw : Buffer.from(raw);
  return IrGraph._fromNative(native.graphLoadAotContainer(buf));
}

export function buildMseBackward(
  graph: IrGraph,
  predVal: number,
  targetVal: number,
  enableCheckpointing = false,
): IrGraph {
  return IrGraph._fromNative(
    native.graphBuildMseBackward(graph[GRAPH_HANDLE], predVal, targetVal, enableCheckpointing),
  );
}

export function buildCeBackward(
  graph: IrGraph,
  logitsVal: number,
  targetsVal: number,
  enableCheckpointing = false,
): IrGraph {
  return IrGraph._fromNative(
    native.graphBuildCeBackward(graph[GRAPH_HANDLE], logitsVal, targetsVal, enableCheckpointing),
  );
}

export function verifySpirvBinary(bytes: Buffer | Uint8Array): number {
  const buf = Buffer.isBuffer(bytes) ? bytes : Buffer.from(bytes);
  return native.graphVerifySpirvBinary(buf);
}

export function resolveGraphDispatch(deviceKind: string): GraphDispatchResolution {
  return native.graphResolveDispatch(deviceKind);
}

export function emitX8664Avx2AddKernel(totalElems?: number): Buffer {
  return native.graphEmitX8664Avx2AddKernel(totalElems ?? null);
}

export function symBoundsDemo(
  name: string,
  minVal: number,
  maxVal: number,
  divisor: number,
): [number, number] {
  const [lo, hi] = native.graphSymBoundsDemo(name, minVal, maxVal, divisor);
  if (lo === undefined || hi === undefined) {
    throw new Error("expected 2 bounds from symBoundsDemo");
  }
  return [lo, hi];
}

export function listCodegenTargets(): string[] {
  return native.graphListCodegenTargets();
}

export function listAttentionMaskPredicates(): string[] {
  return native.graphListAttentionMaskPredicates();
}

export function attentionMaskScheduleInfo(): AttentionMaskScheduleInfo {
  return native.graphAttentionMaskScheduleInfo();
}

export function graphCompilerCatalog(): GraphCompilerCatalog {
  return native.graphCompilerCatalog();
}
