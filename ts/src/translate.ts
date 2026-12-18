import { native } from "./native.js";

/** Canonical target/source framework dialect identifiers orbiting the SynOP Central Hub. */
export type FrameworkDialectName =
  | "synop_rust"
  | "synop_python"
  | "pytorch"
  | "huggingface"
  | "jax_flax_linen"
  | "jax_flax_nnx"
  | "jax_pure";

/** Single automatic purification rewrite performed by `DialectVerifier`. */
export interface RewriteRecord {
  readonly kind: string;
  readonly location: string;
  readonly detail: string;
}

/** Diagnostic finding emitted by `DialectVerifier` (`synop-inspect`). */
export interface VerificationFinding {
  readonly severity: "info" | "warn" | "critical";
  readonly category: string;
  readonly path_id: number;
  readonly message: string;
}

/** Structured verification & purification summary returned by `purifyAndVerify`. */
export interface VerificationSummary {
  readonly passed: boolean;
  readonly known_op_count: number;
  readonly custom_op_count: number;
  readonly coverage_pct: number;
  readonly rewrites_applied: number;
  readonly critical_count: number;
  readonly warn_count: number;
  readonly info_count: number;
  readonly rewrites: readonly RewriteRecord[];
  readonly findings: readonly VerificationFinding[];
  readonly canonical_ir_json: string;
}

/** Verification block embedded inside a multi-target `WeaveAllReport`. */
export interface WeaveVerificationSummary {
  readonly passed: boolean;
  readonly known_op_count: number;
  readonly custom_op_count: number;
  readonly coverage_pct: number;
  readonly rewrites_applied: number;
  readonly critical_count: number;
  readonly warn_count: number;
  readonly info_count: number;
  readonly rewrites: readonly RewriteRecord[];
  readonly findings: readonly VerificationFinding[];
}

/** Complete auditable receipt produced when transpiling a model through the SynOP Central Hub. */
export interface TranslationReceipt {
  readonly model_name: string;
  readonly source_dialect: FrameworkDialectName | string;
  readonly target_dialect: FrameworkDialectName | string;
  readonly architecture_family: string;
  readonly file_extension: "rs" | "py" | string;
  readonly code: string;
  readonly canonical_ir_json: string;
  readonly weight_plan_json: string;
  readonly weight_remap_script: string;
  readonly weight_entry_count: number;
  readonly receipt_markdown: string;
  readonly extra_files: Readonly<Record<string, string>>;
  readonly warnings: readonly string[];
  readonly rewrites_applied: number;
  readonly coverage_pct: number;
  readonly rewrites: readonly RewriteRecord[];
}

/** Multi-target weave bundle spanning all 7 dialects emitted from a single canonical IR. */
export interface WeaveAllReport {
  readonly model_name: string;
  readonly source_dialect: FrameworkDialectName | string;
  readonly architecture_family: string;
  readonly canonical_ir_json: string;
  readonly verification: WeaveVerificationSummary;
  readonly targets: Readonly<Record<string, TranslationReceipt>>;
}

/** Synthesized weight remap plan JSON + standalone Python safetensors remapping script. */
export interface WeightRemapPlanBundle {
  readonly model_name: string;
  readonly source_dialect: FrameworkDialectName | string;
  readonly target_dialect: FrameworkDialectName | string;
  readonly plan_json: string;
  readonly python_script: string;
  readonly entry_count: number;
}

/** Numerical equivalence comparison between two framework output buffers. */
export interface EquivalenceReport {
  readonly passed: boolean;
  readonly num_elements: number;
  readonly max_abs_err: number | null;
  readonly max_rel_err: number | null;
  readonly cosine_similarity: number;
  readonly non_finite_count: number;
}

/** Per-batch-dimension output L2 norm recorded during Hub certification. */
export interface HubDimL2 {
  readonly dim: number;
  readonly l2: number | null;
}

/** Multi-batch live Hub certification report (`execute_canonical_f32` + `NormChecker` + `GradientChecker`). */
export interface HubCertificationReport {
  readonly model_name: string;
  readonly certified: boolean;
  readonly dims_tested: readonly number[];
  readonly all_finite: boolean;
  readonly grad_check_passed: boolean;
  readonly grad_max_rel_err: number | null;
  readonly norm_has_critical: boolean;
  readonly output_l2_by_dim: readonly HubDimL2[];
}

/** Target-side source rewrite rule emitted by the 58-op `RewriteRegistry`. */
export interface TargetRewriteRule {
  readonly canonical_op: string;
  readonly purified_op: string;
  readonly target_dialect: FrameworkDialectName | string;
  readonly target_expr: string;
  readonly call_style:
    | "function"
    | "constructor"
    | "binary_infix"
    | "synop_activation"
    | "rng_split"
    | "container_list"
    | string;
  readonly style_tag: string | null;
  readonly extra_kwargs: Readonly<Record<string, string>>;
  readonly purifies_inplace: boolean;
  readonly requires_rng_key: boolean;
  readonly is_layer: boolean;
  readonly note: string | null;
}

/** Keyword-argument projection result through the SynOP Hub (`source_kw -> canonical_kw -> target_kw`). */
export interface KwargProjection {
  readonly source_kwarg: string;
  readonly canonical_kwarg: string;
  readonly target_kwarg: string | null;
  readonly dropped: boolean;
}

/** Dialect preamble metadata (imports, base class, init/forward conventions). */
export interface DialectPreamble {
  readonly dialect: FrameworkDialectName | string;
  readonly imports: readonly string[];
  readonly base_class: string;
  readonly forward_method: string;
  readonly init_method: string;
  readonly needs_rngs_in_init: boolean;
  readonly jax_jit_sensitive: boolean;
}

export interface EquivalenceOptions {
  readonly rtol?: number | undefined;
  readonly atol?: number | undefined;
}

export interface CertifyHubOptions {
  readonly batchDims?: readonly number[] | undefined;
  readonly seed?: number | undefined;
}

export type F32Input = Float32Array | readonly number[];

function toF32(v: F32Input): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

// ============================================================================
// Discovery & Hub Transpilation Functions
// ============================================================================

/** Returns all 7 supported target framework dialects orbiting the SynOP Hub. */
export function supportedDialects(): string[] {
  return native.translateSupportedDialects();
}

/** Returns all supported HuggingFace `config.json` architecture families. */
export function supportedHfFamilies(): string[] {
  return native.translateSupportedHfFamilies();
}

/** Ingests a HuggingFace `config.json` string (or plain object) into canonical SynOP IR JSON. */
export function ingestHfConfigJson(
  configJson: string | Readonly<Record<string, unknown>>,
  modelName?: string | null,
): string {
  const raw = typeof configJson === "string" ? configJson : JSON.stringify(configJson);
  return native.translateIngestHfConfigJson(raw, modelName ?? null);
}

/** Purifies in-place mutations / stateful RNG and verifies all canonical SSA invariants. */
export function purifyAndVerify(irJson: string): VerificationSummary {
  return JSON.parse(native.translatePurifyAndVerifyJson(irJson)) as VerificationSummary;
}

/** Purifies, verifies, and transpiles a canonical IR JSON model to `target`. */
export function transpileIr(irJson: string, target: string): TranslationReceipt {
  return JSON.parse(native.translateTranspileIrJson(irJson, target)) as TranslationReceipt;
}

/** Ingests a HuggingFace `config.json` and transpiles it through the SynOP Hub to `target`. */
export function transpileHfConfig(
  configJson: string | Readonly<Record<string, unknown>>,
  target: string,
  modelName?: string | null,
): TranslationReceipt {
  const raw = typeof configJson === "string" ? configJson : JSON.stringify(configJson);
  return JSON.parse(
    native.translateTranspileHfConfigJson(raw, target, modelName ?? null),
  ) as TranslationReceipt;
}

/** Purifies & verifies a canonical IR model once and weaves it to ALL 7 target dialects. */
export function weaveAll(irJson: string): WeaveAllReport {
  return JSON.parse(native.translateWeaveAllJson(irJson)) as WeaveAllReport;
}

/** Builds a target `WeightRemapPlan` JSON and standalone Python safetensors remapping script. */
export function buildWeightRemapPlan(irJson: string, target: string): WeightRemapPlanBundle {
  return JSON.parse(
    native.translateBuildWeightRemapPlanJson(irJson, target),
  ) as WeightRemapPlanBundle;
}

// ============================================================================
// Bidirectional Weight & Tensor Layout Algebra (`Float32Array`)
// ============================================================================

/** Exact 2D transpose `[rows, cols] -> [cols, rows]` (`OutIn` <-> `InOut`). */
export function transpose2dF32(data: F32Input, rows: number, cols: number): Float32Array {
  return native.translateTranspose2dF32(toF32(data), rows, cols);
}

/** Exact 4D Conv2d kernel transposition `[O, I, kH, kW] -> [kH, kW, I, O]`. */
export function transposeOihwToHwioF32(
  data: F32Input,
  o: number,
  i: number,
  kh: number,
  kw: number,
): Float32Array {
  return native.translateTransposeOihwToHwioF32(toF32(data), o, i, kh, kw);
}

/** Exact 4D Conv2d kernel transposition `[kH, kW, I, O] -> [O, I, kH, kW]`. */
export function transposeHwioToOihwF32(
  data: F32Input,
  kh: number,
  kw: number,
  i: number,
  o: number,
): Float32Array {
  return native.translateTransposeHwioToOihwF32(toF32(data), kh, kw, i, o);
}

/** Splits a fused QKV weight `[qDim + kDim + vDim, inDim]` into `[Q, K, V]`. */
export function splitFusedQkvF32(
  data: F32Input,
  qDim: number,
  kDim: number,
  vDim: number,
  inDim: number,
): [Float32Array, Float32Array, Float32Array] {
  const parts = native.translateSplitFusedQkvF32(toF32(data), qDim, kDim, vDim, inDim);
  const q = parts[0];
  const k = parts[1];
  const v = parts[2];
  if (q === undefined || k === undefined || v === undefined) {
    throw new Error("translateSplitFusedQkvF32 returned fewer than 3 tensors");
  }
  return [q, k, v];
}

/** Fuses separate `(Q, K, V)` weights into `[qDim + kDim + vDim, inDim]`. */
export function fuseQkvF32(
  q: F32Input,
  k: F32Input,
  v: F32Input,
  qDim: number,
  kDim: number,
  vDim: number,
  inDim: number,
): Float32Array {
  return native.translateFuseQkvF32(toF32(q), toF32(k), toF32(v), qDim, kDim, vDim, inDim);
}

/** Permutes Q/K weights `[numHeads * headDim, inDim]` from interleaved RoPE to split-half RoPE. */
export function ropeInterleavedToHalfF32(
  data: F32Input,
  numHeads: number,
  headDim: number,
  inDim: number,
): Float32Array {
  return native.translateRopeInterleavedToHalfF32(toF32(data), numHeads, headDim, inDim);
}

/** Permutes Q/K weights `[numHeads * headDim, inDim]` from split-half RoPE to interleaved RoPE. */
export function ropeHalfToInterleavedF32(
  data: F32Input,
  numHeads: number,
  headDim: number,
  inDim: number,
): Float32Array {
  return native.translateRopeHalfToInterleavedF32(toF32(data), numHeads, headDim, inDim);
}

// ============================================================================
// Live Numerical Equivalence Oracle & Multi-Batch Hub Certification
// ============================================================================

/** Verifies numerical equivalence (`|s - t| <= atol + rtol * max(|s|, |t|)`) and cosine similarity. */
export function verifyEquivalenceF32(
  sourceOut: F32Input,
  targetOut: F32Input,
  opts?: EquivalenceOptions,
): EquivalenceReport {
  return JSON.parse(
    native.translateVerifyEquivalenceF32(
      toF32(sourceOut),
      toF32(targetOut),
      opts?.rtol ?? null,
      opts?.atol ?? null,
    ),
  ) as EquivalenceReport;
}

/** Certifies a canonical IR model across multiple batch dims via live CPU execution, NormChecker & GradientChecker. */
export function certifyModelHub(
  irJson: string,
  opts?: CertifyHubOptions,
): HubCertificationReport {
  return JSON.parse(
    native.translateCertifyModelHubJson(
      irJson,
      opts?.batchDims === undefined ? null : Array.from(opts.batchDims),
      opts?.seed ?? null,
    ),
  ) as HubCertificationReport;
}

// ============================================================================
// 58-Op Surgical Source-to-Source Rewrite Registry
// ============================================================================

/** Lists all canonical SynOP rewrite op keys (`synop::<category>::<name>`). */
export function listCanonicalRewriteOps(): string[] {
  return native.translateListCanonicalRewriteOps();
}

/** Resolves a source framework symbol into its canonical SynOP hub key, or `null` if unknown. */
export function resolveCanonicalOp(sourceDialect: string, symbol: string): string | null {
  return native.translateResolveCanonicalOp(sourceDialect, symbol);
}

/** Projects a source framework symbol through the SynOP Central Hub into a target rewrite rule. */
export function translateSymbolThroughHub(
  sourceDialect: string,
  symbol: string,
  targetDialect: string,
): TargetRewriteRule | null {
  const raw = native.translateSymbolThroughHubJson(sourceDialect, symbol, targetDialect);
  return raw === null ? null : (JSON.parse(raw) as TargetRewriteRule);
}

/** Projects a source keyword argument through the SynOP Hub into a target `KwargProjection`. */
export function translateKwargThroughHub(
  sourceDialect: string,
  canonicalOp: string,
  kwarg: string,
  targetDialect: string,
): KwargProjection {
  return JSON.parse(
    native.translateKwargThroughHubJson(sourceDialect, canonicalOp, kwarg, targetDialect),
  ) as KwargProjection;
}

/** Returns dialect imports, base class, and init/forward conventions. */
export function dialectPreamble(targetDialect: string): DialectPreamble {
  return JSON.parse(native.translateDialectPreambleJson(targetDialect)) as DialectPreamble;
}

/**
 * Facade object grouping all SynOP Central Hub translation, weight layout, equivalence oracle,
 * and 58-op RewriteRegistry capabilities.
 */
export const SynopTranslateHub = {
  supportedDialects,
  supportedHfFamilies,
  ingestHfConfigJson,
  purifyAndVerify,
  transpileIr,
  transpileHfConfig,
  weaveAll,
  buildWeightRemapPlan,
  transpose2dF32,
  transposeOihwToHwioF32,
  transposeHwioToOihwF32,
  splitFusedQkvF32,
  fuseQkvF32,
  ropeInterleavedToHalfF32,
  ropeHalfToInterleavedF32,
  verifyEquivalenceF32,
  certifyModelHub,
  listCanonicalRewriteOps,
  resolveCanonicalOp,
  translateSymbolThroughHub,
  translateKwargThroughHub,
  dialectPreamble,
} as const;
