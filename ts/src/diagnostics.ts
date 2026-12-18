import {
  native,
  type AdjointCheckReportInfo,
  type DeterminismCheckReportInfo,
  type DiagnosticFindingInfo,
  type DynamicalIsometryProfileInfo,
  type FiniteDiffMethodName,
  type GradCheckConfigInput,
  type GradCheckReportInfo,
  type HessianSymmetryReportInfo,
  type JacobianLensConfigInput,
  type JacobianSpectrumInfo,
  type LayerFlowRatioInfo,
  type LayerIsometryRecordInfo,
  type LayerNormHealthInfo,
  type NativeDiagnosticsSuiteHandle,
  type NativeDynamicalIsometryLayerSpec,
  type NativeLayerNormInputObj,
  type NativeNormCheckerHandle,
  type NormCheckReportInfo,
  type NormCheckerConfigInput,
  type SensitivityMapInfo,
  type TensorNormMetricsInfo,
  type TopInfluentialInputInfo,
} from "./native.js";

export type {
  AdjointCheckReportInfo,
  DeterminismCheckReportInfo,
  DiagnosticFindingInfo,
  DynamicalIsometryProfileInfo,
  FiniteDiffMethodName,
  GradCheckConfigInput,
  GradCheckReportInfo,
  HessianSymmetryReportInfo,
  JacobianLensConfigInput,
  JacobianSpectrumInfo,
  LayerFlowRatioInfo,
  LayerIsometryRecordInfo,
  LayerNormHealthInfo,
  NormCheckReportInfo,
  NormCheckerConfigInput,
  SensitivityMapInfo,
  TensorNormMetricsInfo,
  TopInfluentialInputInfo,
};

export type VectorInput = readonly number[] | Float64Array | Float32Array;
export type VectorCallback = (v: number[]) => VectorInput;
export type ScalarCallback = (x: number[]) => number;
export type NullaryVectorCallback = () => VectorInput;

export interface DynamicalIsometryLayerSpec {
  readonly layerName: string;
  readonly inDim: number;
  readonly outDim: number;
  readonly jvpFn: VectorCallback;
  readonly vjpFn: VectorCallback;
}

export interface LayerNormSpec {
  readonly layerName: string;
  readonly pathId?: number | undefined;
  readonly weights: VectorInput;
  readonly rows?: number | undefined;
  readonly cols?: number | undefined;
  readonly grads?: VectorInput | null | undefined;
  readonly activations?: VectorInput | null | undefined;
  readonly updates?: VectorInput | null | undefined;
}

export interface TensorNormOptions {
  readonly rows?: number | undefined;
  readonly cols?: number | undefined;
  readonly powerIters?: number | undefined;
}

export interface ObserveLayerOptions {
  readonly pathId?: number | undefined;
  readonly rows?: number | undefined;
  readonly cols?: number | undefined;
  readonly grads?: VectorInput | null | undefined;
  readonly activations?: VectorInput | null | undefined;
  readonly updates?: VectorInput | null | undefined;
}

export interface DiagnosticsSuiteOptions {
  readonly normConfig?: NormCheckerConfigInput | undefined;
  readonly jacobianConfig?: JacobianLensConfigInput | undefined;
  readonly gradCheckConfig?: GradCheckConfigInput | undefined;
}

function toNumberArray(v: VectorInput): number[] {
  return Array.isArray(v) ? [...v] : Array.from(v);
}

function mergeDefined<T extends object>(base?: T, override?: T): T | null {
  if (base === undefined && override === undefined) {
    return null;
  }
  return { ...(base ?? {}), ...(override ?? {}) } as T;
}

// ============================================================================
// Direct Functional Bindings
// ============================================================================

export function diagJacobianExactMatrix(
  jacRowMajor: VectorInput,
  outDim: number,
  inDim: number,
): JacobianSpectrumInfo {
  return native.diagJacobianExactMatrix(toNumberArray(jacRowMajor), outDim, inDim);
}

export function diagJacobianMatrixFree(
  inDim: number,
  outDim: number,
  jvpFn: VectorCallback,
  vjpFn: VectorCallback,
  config?: JacobianLensConfigInput,
): JacobianSpectrumInfo {
  return native.diagJacobianMatrixFree(inDim, outDim, jvpFn, vjpFn, config ?? null);
}

export function diagJacobianDynamicalIsometry(
  layers: readonly DynamicalIsometryLayerSpec[],
  config?: JacobianLensConfigInput,
): DynamicalIsometryProfileInfo {
  const specs: NativeDynamicalIsometryLayerSpec[] = layers.map((l) => ({
    layerName: l.layerName,
    inDim: l.inDim,
    outDim: l.outDim,
    jvpFn: l.jvpFn,
    vjpFn: l.vjpFn,
  }));
  return native.diagJacobianDynamicalIsometry(specs, config ?? null);
}

export function diagJacobianSensitivity(
  jacRowMajor: VectorInput,
  outDim: number,
  inDim: number,
  topK?: number,
): SensitivityMapInfo {
  return native.diagJacobianSensitivity(toNumberArray(jacRowMajor), outDim, inDim, topK ?? null);
}

export function diagGradCheckScalar(
  x: VectorInput,
  analyticGrad: VectorInput,
  fFn: ScalarCallback,
  config?: GradCheckConfigInput,
): GradCheckReportInfo {
  return native.diagGradCheckScalar(
    toNumberArray(x),
    toNumberArray(analyticGrad),
    fFn,
    config ?? null,
  );
}

export function diagGradCheckAdjoint(
  inDim: number,
  outDim: number,
  jvpFn: VectorCallback,
  vjpFn: VectorCallback,
  config?: GradCheckConfigInput,
): AdjointCheckReportInfo {
  return native.diagGradCheckAdjoint(inDim, outDim, jvpFn, vjpFn, config ?? null);
}

export function diagGradCheckHessianSymmetry(
  dim: number,
  hvpFn: VectorCallback,
  config?: GradCheckConfigInput,
): HessianSymmetryReportInfo {
  return native.diagGradCheckHessianSymmetry(dim, hvpFn, config ?? null);
}

export function diagTensorNorms(
  data: VectorInput,
  opts?: TensorNormOptions,
): TensorNormMetricsInfo {
  return native.diagTensorNorms(
    data,
    opts?.rows ?? null,
    opts?.cols ?? null,
    opts?.powerIters ?? null,
  );
}

// ============================================================================
// 1. JacobianLens
// ============================================================================

/**
 * Exact and matrix-free Jacobian spectral analyzer, multi-layer dynamical isometry
 * profiler, and directional input/output L2 sensitivity lens.
 */
export class JacobianLens {
  readonly #config: JacobianLensConfigInput | undefined;

  constructor(config?: JacobianLensConfigInput) {
    this.#config = config ? { ...config } : undefined;
  }

  static analyzeExactMatrix(
    jacRowMajor: VectorInput,
    outDim: number,
    inDim: number,
  ): JacobianSpectrumInfo {
    return native.diagJacobianExactMatrix(toNumberArray(jacRowMajor), outDim, inDim);
  }

  static sensitivityFromMatrix(
    jacRowMajor: VectorInput,
    outDim: number,
    inDim: number,
    topK?: number,
  ): SensitivityMapInfo {
    return native.diagJacobianSensitivity(toNumberArray(jacRowMajor), outDim, inDim, topK ?? null);
  }

  analyzeExactMatrix(
    jacRowMajor: VectorInput,
    outDim: number,
    inDim: number,
  ): JacobianSpectrumInfo {
    return native.diagJacobianExactMatrix(toNumberArray(jacRowMajor), outDim, inDim);
  }

  analyzeMatrixFree(
    inDim: number,
    outDim: number,
    jvpFn: VectorCallback,
    vjpFn: VectorCallback,
    config?: JacobianLensConfigInput,
  ): JacobianSpectrumInfo {
    return native.diagJacobianMatrixFree(
      inDim,
      outDim,
      jvpFn,
      vjpFn,
      mergeDefined(this.#config, config),
    );
  }

  analyzeDynamicalIsometry(
    layers: readonly DynamicalIsometryLayerSpec[],
    config?: JacobianLensConfigInput,
  ): DynamicalIsometryProfileInfo {
    const specs: NativeDynamicalIsometryLayerSpec[] = layers.map((l) => ({
      layerName: l.layerName,
      inDim: l.inDim,
      outDim: l.outDim,
      jvpFn: l.jvpFn,
      vjpFn: l.vjpFn,
    }));
    return native.diagJacobianDynamicalIsometry(specs, mergeDefined(this.#config, config));
  }

  sensitivityFromMatrix(
    jacRowMajor: VectorInput,
    outDim: number,
    inDim: number,
    topK?: number,
  ): SensitivityMapInfo {
    return native.diagJacobianSensitivity(toNumberArray(jacRowMajor), outDim, inDim, topK ?? null);
  }
}

// ============================================================================
// 2. GradientChecker
// ============================================================================

/**
 * Higher-order numerical gradient, Jacobian, matrix-free VJP/JVP adjoint, Hessian symmetry,
 * gradgrad (HVP), and IEEE-754 bitwise determinism verifier.
 */
export class GradientChecker {
  readonly #config: GradCheckConfigInput | undefined;

  constructor(config?: GradCheckConfigInput) {
    this.#config = config ? { ...config } : undefined;
  }

  checkScalarGrad(
    x: VectorInput,
    analyticGrad: VectorInput,
    fFn: ScalarCallback,
    config?: GradCheckConfigInput,
  ): GradCheckReportInfo {
    return native.diagGradCheckScalar(
      toNumberArray(x),
      toNumberArray(analyticGrad),
      fFn,
      mergeDefined(this.#config, config),
    );
  }

  checkJacobian(
    x: VectorInput,
    outDim: number,
    analyticJacRowMajor: VectorInput,
    fVecFn: VectorCallback,
    config?: GradCheckConfigInput,
  ): GradCheckReportInfo {
    return native.diagGradCheckJacobian(
      toNumberArray(x),
      outDim,
      toNumberArray(analyticJacRowMajor),
      fVecFn,
      mergeDefined(this.#config, config),
    );
  }

  checkAdjointVjpJvp(
    inDim: number,
    outDim: number,
    jvpFn: VectorCallback,
    vjpFn: VectorCallback,
    config?: GradCheckConfigInput,
  ): AdjointCheckReportInfo {
    return native.diagGradCheckAdjoint(
      inDim,
      outDim,
      jvpFn,
      vjpFn,
      mergeDefined(this.#config, config),
    );
  }

  checkHessianSymmetry(
    dim: number,
    hvpFn: VectorCallback,
    config?: GradCheckConfigInput,
  ): HessianSymmetryReportInfo {
    return native.diagGradCheckHessianSymmetry(dim, hvpFn, mergeDefined(this.#config, config));
  }

  checkGradgrad(
    x: VectorInput,
    v: VectorInput,
    analyticHvp: VectorInput,
    gradFn: VectorCallback,
    config?: GradCheckConfigInput,
  ): GradCheckReportInfo {
    return native.diagGradCheckGradgrad(
      toNumberArray(x),
      toNumberArray(v),
      toNumberArray(analyticHvp),
      gradFn,
      mergeDefined(this.#config, config),
    );
  }

  checkDeterminism(
    evalFn: NullaryVectorCallback,
    config?: GradCheckConfigInput,
  ): DeterminismCheckReportInfo {
    return native.diagGradCheckDeterminism(evalFn, mergeDefined(this.#config, config));
  }
}

// ============================================================================
// 3. NormChecker (with TC39 Explicit Resource Management)
// ============================================================================

/**
 * Stateful layer-wise tensor norm, 2D spectral norm / stable rank, dynamic-range headroom
 * (FP8 E4M3 / BF16), update-to-weight ratio, adjacent gradient flow, and Welford z-score
 * spike monitor. Implements TC39 `Disposable` (`using checker = new NormChecker()`).
 */
export class NormChecker implements Disposable {
  readonly #inner: NativeNormCheckerHandle;

  constructor(config?: NormCheckerConfigInput) {
    this.#inner = new native.NativeNormChecker(config ?? null);
  }

  static computeTensorNorms(
    data: VectorInput,
    opts?: TensorNormOptions,
  ): TensorNormMetricsInfo {
    return native.diagTensorNorms(
      data,
      opts?.rows ?? null,
      opts?.cols ?? null,
      opts?.powerIters ?? null,
    );
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  computeTensorNorms(
    data: VectorInput,
    opts?: { readonly rows?: number | undefined; readonly cols?: number | undefined },
  ): TensorNormMetricsInfo {
    return this.#inner.computeTensorNorms(data, opts?.rows ?? null, opts?.cols ?? null);
  }

  observeStep(
    step: number,
    layers: readonly LayerNormSpec[],
    gradClipThreshold?: number,
  ): NormCheckReportInfo {
    const specs: NativeLayerNormInputObj[] = layers.map((l) => ({
      layerName: l.layerName,
      pathId: l.pathId,
      weights: l.weights,
      rows: l.rows,
      cols: l.cols,
      grads: l.grads,
      activations: l.activations,
      updates: l.updates,
    }));
    return this.#inner.observeStep(step, specs, gradClipThreshold ?? null);
  }

  globalClipSaturationRate(): number {
    return this.#inner.globalClipSaturationRate();
  }

  reset(): void {
    this.#inner.reset();
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

// ============================================================================
// 4. DiagnosticsSuite (with TC39 Explicit Resource Management)
// ============================================================================

function isAdjointReport(
  report: GradCheckReportInfo | AdjointCheckReportInfo,
): report is AdjointCheckReportInfo {
  return "numProbes" in report && !("numElements" in report);
}

/**
 * Unified stateful training & numerical diagnostics suite combining `NormChecker`,
 * `JacobianLens` spectra, and `GradientChecker` results with zero-dependency RFC 8259 JSON,
 * GitHub-Flavored Markdown, and self-contained interactive SVG HTML5 exporters.
 *
 * Implements TC39 Explicit Resource Management (`using suite = new DiagnosticsSuite("model")`).
 */
export class DiagnosticsSuite implements Disposable {
  readonly #inner: NativeDiagnosticsSuiteHandle;

  constructor(modelName: string, opts?: DiagnosticsSuiteOptions) {
    this.#inner = new native.NativeDiagnosticsSuite(
      modelName,
      opts?.normConfig ?? null,
      opts?.jacobianConfig ?? null,
      opts?.gradCheckConfig ?? null,
    );
  }

  get modelName(): string {
    return this.#inner.modelName;
  }

  get isDisposed(): boolean {
    return this.#inner.isDisposed;
  }

  setStep(step: number): this {
    this.#inner.setStep(step);
    return this;
  }

  setGradClipThreshold(threshold?: number | null): this {
    this.#inner.setGradClipThreshold(threshold ?? null);
    return this;
  }

  observeLayer(layerName: string, weights: VectorInput, opts?: ObserveLayerOptions): this {
    this.#inner.observeLayer(
      layerName,
      weights,
      opts?.pathId ?? null,
      opts?.rows ?? null,
      opts?.cols ?? null,
      opts?.grads ?? null,
      opts?.activations ?? null,
      opts?.updates ?? null,
    );
    return this;
  }

  recordJacobian(layerName: string, spectrum: JacobianSpectrumInfo, pathId?: number): this {
    this.#inner.recordJacobian(layerName, spectrum, pathId ?? null);
    return this;
  }

  recordIsometryProfile(profile: DynamicalIsometryProfileInfo, startPathId?: number): this {
    this.#inner.recordIsometryProfile(profile, startPathId ?? null);
    return this;
  }

  recordGradCheck(
    name: string,
    report: GradCheckReportInfo | AdjointCheckReportInfo,
    pathId?: number,
  ): this {
    if (isAdjointReport(report)) {
      this.#inner.recordAdjointCheck(name, report, pathId ?? null);
    } else {
      this.#inner.recordGradCheck(name, report, pathId ?? null);
    }
    return this;
  }

  recordAdjointCheck(name: string, report: AdjointCheckReportInfo, pathId?: number): this {
    this.#inner.recordAdjointCheck(name, report, pathId ?? null);
    return this;
  }

  flushStep(nextStep?: number): this {
    this.#inner.flushStep(nextStep ?? null);
    return this;
  }

  toJson(): string {
    return this.#inner.toJson();
  }

  toMarkdown(): string {
    return this.#inner.toMarkdown();
  }

  toHtml(): string {
    return this.#inner.toHtml();
  }

  hasCritical(): boolean {
    return this.#inner.hasCritical();
  }

  dispose(): void {
    this.#inner.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}
