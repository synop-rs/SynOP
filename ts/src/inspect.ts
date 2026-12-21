import {
  native,
  type ActivationStatsInfo,
  type AttentionForensicsInfo,
  type ChannelEqualizationInfo,
  type GradConflictInfo,
  type GradSnrInfo,
  type HessianSpectrumInfo,
  type LogitEntropyForensicsInfo,
  type MoeRoutingForensicsInfo,
  type NativeActivationDistributionProbeHandle,
  type NativeActiveSessionRegistryHandle,
  type NativeGradConflictAnalyzerHandle,
  type NativeGradScaleAndSnrAnalyzerHandle,
  type NativeInspectReportHandle,
  type NativeOnlineWelfordStateHandle,
  type NativeProbeSessionHandle,
  type NativeProbeSessionStreamHandle,
  type NativeQuantSensitivityForensicsHandle,
  type NativeTelemetryCollectorHandle,
  type NonFiniteCounts,
  type ParamDeltaInfo,
  type ParamDistributionInfo,
  type ParamSpectralInfo,
  type QuantPathRecInfo,
  type QuantRecommendationInfo,
  type SpikeForensicsInfo,
} from "./native.js";
import type {
  HwTelemetrySampleInfo,
  InspectRuntimeCatalog,
  LayerQuantMetricsInfo,
  NativeGradTapHandle,
  NativePluginRegistryHandle,
  NativeProbeWeaveDirectiveHandle,
  PluginSummaryInfo,
  ProbeStreamRecordInfo,
} from "./native_wave_b.js";
import { Tensor, unwrapNativeTensor } from "./tensor_core.js";

export type {
  ActivationStatsInfo,
  AttentionForensicsInfo,
  ChannelEqualizationInfo,
  GradConflictInfo,
  GradSnrInfo,
  HessianSpectrumInfo,
  HwTelemetrySampleInfo,
  InspectRuntimeCatalog,
  LayerQuantMetricsInfo,
  LogitEntropyForensicsInfo,
  MoeRoutingForensicsInfo,
  NonFiniteCounts,
  ParamDeltaInfo,
  ParamDistributionInfo,
  ParamSpectralInfo,
  PluginSummaryInfo,
  ProbeStreamRecordInfo,
  QuantPathRecInfo,
  QuantRecommendationInfo,
  SpikeForensicsInfo,
};

const ACT_PROBE_HANDLE = Symbol("synop.inspect.actProbe");
const QUANT_FORENSICS_HANDLE = Symbol("synop.inspect.quantForensics");
const DIRECTIVE_HANDLE = Symbol("synop.inspect.directive");

export function scanNonFinite(tensor: Tensor): NonFiniteCounts {
  return native.inspectScanNonFinite(unwrapNativeTensor(tensor));
}

export function analyzeParamSpectral(
  weight: Tensor,
  opts?: { pathId?: number; seed?: bigint | number },
): ParamSpectralInfo {
  return native.inspectAnalyzeParamSpectral(
    unwrapNativeTensor(weight),
    opts?.pathId ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
  );
}

export function analyzeParamDistribution(
  weight: Tensor,
  opts?: { pathId?: number; seed?: bigint | number },
): ParamDistributionInfo {
  return native.inspectAnalyzeParamDistribution(
    unwrapNativeTensor(weight),
    opts?.pathId ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
  );
}

export function analyzeParamDelta(
  weightA: Tensor,
  weightB: Tensor,
  opts?: { pathId?: number; stepA?: bigint | number; stepB?: bigint | number; seed?: bigint | number },
): ParamDeltaInfo {
  return native.inspectAnalyzeParamDelta(
    unwrapNativeTensor(weightA),
    unwrapNativeTensor(weightB),
    opts?.pathId ?? null,
    opts?.stepA === undefined ? null : BigInt(opts.stepA),
    opts?.stepB === undefined ? null : BigInt(opts.stepB),
    opts?.seed === undefined ? null : BigInt(opts.seed),
  );
}

export function analyzeHessianMatrix(
  hessianMatrix: Tensor,
  opts?: { topK?: number; traceSamples?: number; seed?: bigint | number },
): HessianSpectrumInfo {
  return native.inspectAnalyzeHessianMatrix(
    unwrapNativeTensor(hessianMatrix),
    opts?.topK ?? null,
    opts?.traceSamples ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
  );
}

export function linearCka(x: Tensor, y: Tensor, epsGuard = 1e-12): number {
  return native.inspectLinearCka(unwrapNativeTensor(x), unwrapNativeTensor(y), epsGuard);
}

export function orthogonalProcrustes(x: Tensor, y: Tensor, epsGuard = 1e-12): number {
  return native.inspectOrthogonalProcrustes(
    unwrapNativeTensor(x),
    unwrapNativeTensor(y),
    epsGuard,
  );
}

export class ActivationDistributionProbe {
  readonly [ACT_PROBE_HANDLE]: NativeActivationDistributionProbeHandle;
  constructor(opts?: { outlierSigma?: number; migrationAlpha?: number; epsGuard?: number }) {
    this[ACT_PROBE_HANDLE] = new native.NativeActivationDistributionProbe(
      opts?.outlierSigma ?? null,
      opts?.migrationAlpha ?? null,
      opts?.epsGuard ?? null,
    );
  }
  observeActivation(pathId: number, activation: Tensor): void {
    this[ACT_PROBE_HANDLE].observeActivation(pathId, unwrapNativeTensor(activation));
  }
  finalizePath(pathId: number): ActivationStatsInfo {
    return this[ACT_PROBE_HANDLE].finalizePath(pathId);
  }
  computeChannelEqualization(pathId: number, weight: Tensor): ChannelEqualizationInfo {
    return this[ACT_PROBE_HANDLE].computeChannelEqualization(pathId, unwrapNativeTensor(weight));
  }
}

export function computeChannelEqualization(
  probe: ActivationDistributionProbe,
  pathId: number,
  weight: Tensor,
): ChannelEqualizationInfo {
  return native.inspectComputeChannelEqualization(
    probe[ACT_PROBE_HANDLE],
    pathId,
    unwrapNativeTensor(weight),
  );
}

export class GradConflictAnalyzer {
  readonly #inner: NativeGradConflictAnalyzerHandle;
  constructor(stage: "pre_sync" | "post_sync" = "post_sync", eps = 1e-12) {
    this.#inner = new native.NativeGradConflictAnalyzer(stage, eps);
  }
  submitGrad(
    taskId: bigint | number,
    pathId: number,
    grad: Tensor,
    stage: "pre_sync" | "post_sync" = "post_sync",
  ): void {
    this.#inner.submitGrad(BigInt(taskId), pathId, unwrapNativeTensor(grad), stage);
  }
  finalizeTask(taskId: bigint | number): GradConflictInfo[] {
    return this.#inner.finalizeTask(BigInt(taskId));
  }
}

export class GradScaleAndSnrAnalyzer {
  readonly #inner: NativeGradScaleAndSnrAnalyzerHandle;
  constructor(eps = 1e-12) {
    this.#inner = new native.NativeGradScaleAndSnrAnalyzer(eps);
  }
  observeMicrobatchGrad(pathId: number, grad: Tensor): void {
    this.#inner.observeMicrobatchGrad(pathId, unwrapNativeTensor(grad));
  }
  finalizePath(pathId: number, paramL2Norm: number, lrHint: number): GradSnrInfo {
    return this.#inner.finalizePath(pathId, paramL2Norm, lrHint);
  }
}

export class QuantSensitivityForensics {
  readonly [QUANT_FORENSICS_HANDLE]: NativeQuantSensitivityForensicsHandle;
  constructor(
    candidateSchemes: readonly string[],
    fallbackDtype = "bf16",
    minSafeSqnrDb = 20.0,
  ) {
    this[QUANT_FORENSICS_HANDLE] = new native.NativeQuantSensitivityForensics(
      [...candidateSchemes],
      fallbackDtype,
      minSafeSqnrDb,
    );
  }
  observe(pathId: number, cleanTensor: Tensor): void {
    this[QUANT_FORENSICS_HANDLE].observe(pathId, unwrapNativeTensor(cleanTensor));
  }
  metricsFor(pathId: number, scheme: string): LayerQuantMetricsInfo | null {
    return this[QUANT_FORENSICS_HANDLE].metricsFor(pathId, scheme);
  }
  recommendPrecisionMap(opts?: {
    minSafeSqnrDb?: number;
    reportEpoch?: bigint | number;
  }): QuantRecommendationInfo {
    return this[QUANT_FORENSICS_HANDLE].recommendPrecisionMap(
      opts?.minSafeSqnrDb ?? null,
      opts?.reportEpoch === undefined ? null : BigInt(opts.reportEpoch),
    );
  }
}

export function recommendPrecisionMap(
  forensics: QuantSensitivityForensics,
  opts?: { minSafeSqnrDb?: number; reportEpoch?: bigint | number },
): QuantRecommendationInfo {
  return native.inspectRecommendPrecisionMap(
    forensics[QUANT_FORENSICS_HANDLE],
    opts?.minSafeSqnrDb ?? null,
    opts?.reportEpoch === undefined ? null : BigInt(opts.reportEpoch),
  );
}

export function analyzeAttentionWeights(attnProbs: Tensor): AttentionForensicsInfo {
  return native.inspectAnalyzeAttentionWeights(unwrapNativeTensor(attnProbs));
}

export function analyzeMoeRouting(
  expertTokenCounts: readonly (bigint | number)[],
): MoeRoutingForensicsInfo {
  return native.inspectAnalyzeMoeRouting(expertTokenCounts.map((c) => BigInt(c)));
}

export function analyzeSpikeRates(spikes: Tensor): SpikeForensicsInfo {
  return native.inspectAnalyzeSpikeRates(unwrapNativeTensor(spikes));
}

export function analyzeLogitEntropy(
  logits: Tensor,
  opts?: {
    overflowLogitThreshold?: number;
    lowEntropyRatioThreshold?: number;
    highEntropyRatioThreshold?: number;
  },
): LogitEntropyForensicsInfo {
  return native.inspectAnalyzeLogitEntropy(
    unwrapNativeTensor(logits),
    opts?.overflowLogitThreshold ?? null,
    opts?.lowEntropyRatioThreshold ?? null,
    opts?.highEntropyRatioThreshold ?? null,
  );
}

export class OnlineWelfordState {
  readonly #inner: NativeOnlineWelfordStateHandle;
  constructor() {
    this.#inner = new native.NativeOnlineWelfordState();
  }
  update(values: Float32Array | readonly number[]): void {
    const f32 = values instanceof Float32Array ? values : Float32Array.from(values);
    this.#inner.update(f32);
  }
  get count(): bigint {
    return this.#inner.count;
  }
  get mean(): number {
    return this.#inner.mean;
  }
  variance(): number {
    return this.#inner.variance();
  }
  std(): number {
    return this.#inner.std();
  }
  l2Norm(): number {
    return this.#inner.l2Norm();
  }
  skewness(): number {
    return this.#inner.skewness();
  }
  excessKurtosis(): number {
    return this.#inner.excessKurtosis();
  }
}

export class TelemetryCollector {
  readonly #inner: NativeTelemetryCollectorHandle;
  constructor(maxSamples = 256) {
    this.#inner = new native.NativeTelemetryCollector(maxSamples);
  }
  record(
    allocatedBytes: bigint | number,
    peakBytes: bigint | number,
    kernelLaunches: bigint | number,
    elapsedUs: bigint | number,
  ): void {
    this.#inner.record(
      BigInt(allocatedBytes),
      BigInt(peakBytes),
      BigInt(kernelLaunches),
      BigInt(elapsedUs),
    );
  }
  maxPeakBytes(): bigint {
    return this.#inner.maxPeakBytes();
  }
  snapshot(): HwTelemetrySampleInfo[] {
    return this.#inner.snapshot();
  }
}

export class InspectReport {
  readonly #inner: NativeInspectReportHandle;
  constructor(stepIndex: bigint | number) {
    this.#inner = new native.NativeInspectReport(BigInt(stepIndex));
  }
  pushFinding(severity: "info" | "warning" | "critical", pathId: number, message: string): void {
    this.#inner.pushFinding(severity, pathId, message);
  }
  hasCritical(): boolean {
    return this.#inner.hasCritical();
  }
  countBySeverity(severity: "info" | "warning" | "critical"): number {
    return this.#inner.countBySeverity(severity);
  }
  formatWarnings(minSeverity: "info" | "warning" | "critical" = "warning"): string {
    return this.#inner.formatWarnings(minSeverity);
  }
  warningMessages(minSeverity: "info" | "warning" | "critical" = "warning"): string[] {
    return this.#inner.warningMessages(minSeverity);
  }
  emitWarningsStderr(minSeverity: "info" | "warning" | "critical" = "warning"): number {
    return this.#inner.emitWarningsStderr(minSeverity);
  }
}

export class ProbeWeaveDirective {
  readonly [DIRECTIVE_HANDLE]: NativeProbeWeaveDirectiveHandle;
  constructor(
    targetPathId: number,
    opts?: {
      pointKind?: string;
      fieldMask?: bigint | number;
      sinkTag?: bigint | number;
      sampleEveryN?: number;
      directiveId?: number;
      flags?: number;
    },
  ) {
    this[DIRECTIVE_HANDLE] = new native.NativeProbeWeaveDirective(
      targetPathId,
      opts?.pointKind ?? null,
      opts?.fieldMask === undefined ? null : BigInt(opts.fieldMask),
      opts?.sinkTag === undefined ? null : BigInt(opts.sinkTag),
      opts?.sampleEveryN ?? null,
      opts?.directiveId ?? null,
      opts?.flags ?? null,
    );
  }
  get targetPathId(): number {
    return this[DIRECTIVE_HANDLE].targetPathId;
  }
  get fieldMask(): bigint {
    return this[DIRECTIVE_HANDLE].fieldMask;
  }
  get sinkTag(): bigint {
    return this[DIRECTIVE_HANDLE].sinkTag;
  }
  get sampleEveryN(): number {
    return this[DIRECTIVE_HANDLE].sampleEveryN;
  }
  get directiveId(): number {
    return this[DIRECTIVE_HANDLE].directiveId;
  }
  get flags(): number {
    return this[DIRECTIVE_HANDLE].flags;
  }
  get pointKind(): string {
    return this[DIRECTIVE_HANDLE].pointKind;
  }
}

export class ProbeSessionStream {
  readonly #inner: NativeProbeSessionStreamHandle;
  /** @internal */
  static _fromNative(h: NativeProbeSessionStreamHandle): ProbeSessionStream {
    return new ProbeSessionStream(h);
  }
  private constructor(h: NativeProbeSessionStreamHandle) {
    this.#inner = h;
  }
  get sessionId(): bigint {
    return this.#inner.sessionId;
  }
  get isClosed(): boolean {
    return this.#inner.isClosed;
  }
  get activeSignatureBits(): bigint {
    return this.#inner.activeSignatureBits;
  }
  get publishedCount(): bigint {
    return this.#inner.publishedCount;
  }
  get droppedCount(): bigint {
    return this.#inner.droppedCount;
  }
  drainCount(): number {
    return this.#inner.drainCount();
  }
  publishRecord(
    stepIndex: bigint | number,
    pathId: number,
    opts?: {
      mean?: number;
      std?: number;
      l2Norm?: number;
      minVal?: number;
      maxVal?: number;
      nonFiniteCount?: bigint | number;
      pointKind?: string;
      sinkTag?: bigint | number;
      payloadBytes?: number;
    },
  ): boolean {
    return this.#inner.publishRecord(
      BigInt(stepIndex),
      pathId,
      opts?.mean ?? null,
      opts?.std ?? null,
      opts?.l2Norm ?? null,
      opts?.minVal ?? null,
      opts?.maxVal ?? null,
      opts?.nonFiniteCount === undefined ? null : BigInt(opts.nonFiniteCount),
      opts?.pointKind ?? null,
      opts?.sinkTag === undefined ? null : BigInt(opts.sinkTag),
      opts?.payloadBytes ?? null,
    );
  }
  drainRecords(): ProbeStreamRecordInfo[] {
    return this.#inner.drainRecords();
  }
}

export class ProbeSession {
  readonly #inner: NativeProbeSessionHandle;
  /** @internal */
  static _fromNative(h: NativeProbeSessionHandle): ProbeSession {
    return new ProbeSession(h);
  }
  private constructor(h: NativeProbeSessionHandle) {
    this.#inner = h;
  }
  get sessionId(): bigint {
    return this.#inner.sessionId;
  }
  get activeSignatureBits(): bigint {
    return this.#inner.activeSignatureBits;
  }
  stream(): ProbeSessionStream {
    return ProbeSessionStream._fromNative(this.#inner.stream());
  }
  detach(): bigint {
    return this.#inner.detach();
  }
}

export class ActiveSessionRegistry {
  readonly #inner: NativeActiveSessionRegistryHandle;
  constructor() {
    this.#inner = new native.NativeActiveSessionRegistry();
  }
  get isDetached(): boolean {
    return this.#inner.isDetached;
  }
  get activeSessionCount(): number {
    return this.#inner.activeSessionCount;
  }
  attachGlobal(opts?: {
    signatureBits?: bigint | number;
    maxRecords?: number;
    maxBytes?: number;
  }): ProbeSession {
    return ProbeSession._fromNative(
      this.#inner.attachGlobal(
        opts?.signatureBits === undefined ? null : BigInt(opts.signatureBits),
        opts?.maxRecords ?? null,
        opts?.maxBytes ?? null,
      ),
    );
  }
  attachGlobalWithDirectives(
    directives: readonly ProbeWeaveDirective[],
    opts?: { signatureBits?: bigint | number; maxRecords?: number; maxBytes?: number },
  ): ProbeSession {
    return ProbeSession._fromNative(
      this.#inner.attachGlobalWithDirectives(
        opts?.signatureBits === undefined ? null : BigInt(opts.signatureBits),
        directives.map((d) => d[DIRECTIVE_HANDLE]),
        opts?.maxRecords ?? null,
        opts?.maxBytes ?? null,
      ),
    );
  }
  emitTap(
    requiredSigBits: bigint | number,
    stepIndex: bigint | number,
    pathId: number,
    opts?: { mean?: number; std?: number; l2Norm?: number; pointKind?: string },
  ): number {
    return this.#inner.emitTap(
      BigInt(requiredSigBits),
      BigInt(stepIndex),
      pathId,
      opts?.mean ?? null,
      opts?.std ?? null,
      opts?.l2Norm ?? null,
      opts?.pointKind ?? null,
    );
  }
  pushStepBoundary(
    stepIndex: bigint | number,
    opts?: { microBatchIdx?: bigint | number; epoch?: bigint | number; flags?: bigint | number },
  ): void {
    this.#inner.pushStepBoundary(
      BigInt(stepIndex),
      opts?.microBatchIdx === undefined ? null : BigInt(opts.microBatchIdx),
      opts?.epoch === undefined ? null : BigInt(opts.epoch),
      opts?.flags === undefined ? null : BigInt(opts.flags),
    );
  }
  latestStepIndex(): bigint {
    return this.#inner.latestStepIndex();
  }
}

export class PluginRegistry {
  readonly #inner: NativePluginRegistryHandle;
  constructor() {
    this.#inner = new native.NativePluginRegistry();
  }
  summaries(): PluginSummaryInfo[] {
    return this.#inner.summaries();
  }
}

export class GradTap {
  readonly #inner: NativeGradTapHandle;
  constructor(
    gradPathId: number,
    opts?: {
      stage?: "pre_sync" | "post_sync" | string;
      fieldMask?: bigint | number;
      sinkTag?: bigint | number;
      irAnchorNode?: number;
      directiveId?: number;
      captureTier?: number;
    },
  ) {
    this.#inner = new native.NativeGradTap(
      gradPathId,
      opts?.stage ?? null,
      opts?.fieldMask === undefined ? null : BigInt(opts.fieldMask),
      opts?.sinkTag === undefined ? null : BigInt(opts.sinkTag),
      opts?.irAnchorNode ?? null,
      opts?.directiveId ?? null,
      opts?.captureTier ?? null,
    );
  }
  get gradPathId(): number {
    return this.#inner.gradPathId;
  }
  get fieldMask(): bigint {
    return this.#inner.fieldMask;
  }
  get sinkTag(): bigint {
    return this.#inner.sinkTag;
  }
  get irAnchorNode(): number {
    return this.#inner.irAnchorNode;
  }
  get directiveId(): number {
    return this.#inner.directiveId;
  }
  get captureTier(): number {
    return this.#inner.captureTier;
  }
  get stage(): string {
    return this.#inner.stage;
  }
}

export function inspectRuntimeCatalog(): InspectRuntimeCatalog {
  return native.inspectRuntimeCatalog();
}
