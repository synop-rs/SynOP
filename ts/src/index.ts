import { native, type GrpoLossResult } from "./native.js";
import { Tensor } from "./tensor_core.js";
import * as dtype from "./dtype.js";
import * as opschema from "./opschema.js";
import * as hal from "./hal.js";
import * as compute from "./compute.js";
import * as dist from "./dist.js";
import * as graph from "./graph.js";
import * as tensor from "./tensor.js";
import * as io from "./io.js";
import * as autograd from "./autograd.js";
import * as nn from "./nn.js";
import * as vision from "./vision.js";
import * as audio from "./audio.js";
import * as threeD from "./three_d.js";
import * as inspect from "./inspect.js";
import * as diagnostics from "./diagnostics.js";
import * as model from "./model.js";
import * as serve from "./serve.js";
import * as framework from "./framework.js";
import * as rl from "./rl.js";
import * as translate from "./translate.js";

export {
  Tensor,
  dtype,
  opschema,
  hal,
  compute,
  dist,
  graph,
  tensor,
  io,
  autograd,
  nn,
  vision,
  audio,
  threeD,
  inspect,
  diagnostics,
  model,
  serve,
  framework,
  rl,
  translate,
};
export {
  GrpoTrainer,
  PpoTrainer,
  DpoTrainer,
  SftTrainer,
  OpdTrainer,
  RewardTrainer,
  EnvPpoTrainer,
  SacTrainer,
  DqnTrainer,
  DreamerTrainer,
  FlowGrpoTrainer,
  DiffusionDpoTrainer,
  ReflTrainer,
  VideoGrpoTrainer,
  SelfForcingVideoTrainer,
  AudioLmGrpoTrainer,
  AudioLmDpoTrainer,
  AudioLmOpdTrainer,
  DmdTrainer,
  ScmTrainer,
  type RlStepSummary,
} from "./rl_trainers.js";
export {
  JacobianLens,
  GradientChecker,
  NormChecker,
  DiagnosticsSuite,
  diagJacobianExactMatrix,
  diagJacobianMatrixFree,
  diagJacobianDynamicalIsometry,
  diagJacobianSensitivity,
  diagGradCheckScalar,
  diagGradCheckAdjoint,
  diagGradCheckHessianSymmetry,
  diagTensorNorms,
  type FiniteDiffMethodName,
  type JacobianLensConfigInput,
  type JacobianSpectrumInfo,
  type DynamicalIsometryLayerSpec,
  type LayerIsometryRecordInfo,
  type DynamicalIsometryProfileInfo,
  type TopInfluentialInputInfo,
  type SensitivityMapInfo,
  type GradCheckConfigInput,
  type GradCheckReportInfo,
  type AdjointCheckReportInfo,
  type HessianSymmetryReportInfo,
  type DeterminismCheckReportInfo,
  type NormCheckerConfigInput,
  type TensorNormMetricsInfo,
  type DiagnosticFindingInfo,
  type LayerNormHealthInfo,
  type LayerFlowRatioInfo,
  type NormCheckReportInfo,
  type LayerNormSpec,
  type TensorNormOptions,
  type ObserveLayerOptions,
  type DiagnosticsSuiteOptions,
} from "./diagnostics.js";
export {
  SynopTranslateHub,
  type FrameworkDialectName,
  type RewriteRecord,
  type VerificationFinding,
  type VerificationSummary,
  type WeaveVerificationSummary,
  type TranslationReceipt,
  type WeaveAllReport,
  type WeightRemapPlanBundle,
  type EquivalenceReport,
  type HubDimL2,
  type HubCertificationReport,
  type TargetRewriteRule,
  type KwargProjection,
  type DialectPreamble,
  type EquivalenceOptions,
  type CertifyHubOptions,
} from "./translate.js";
export type { GrpoLossResult };
export {
  cuteSwizzleOffset,
  evtMatmul,
  subcubicSelectPlan,
  subcubicMatmul,
  subcubicMatmulSwigluFused,
  type EvtActivationName,
  type EvtMatmulOptions,
  type SubCubicRecursionName,
  type SubCubicPrecisionModeName,
  type SubCubicOptions,
  type SubCubicPlanOptions,
  type SubCubicPlanInfo,
  type Fp8QuantizedWeightOutput,
  type FusedResidualRmsnormOutput,
  type GatedDeltaProductOutput,
  type GroupInt4PackedOutput,
  type GgufQuantSchemeName,
  type SparseAttnOutput,
  type FastDctActionEncodeOutput,
  type TdtGreedyDecodeResult,
} from "./compute.js";
export type { DLoopConfidenceMetricName } from "./nn.js";
export {
  subcubicDyadicEvictionOrder,
  type DecisionScoreInfo,
  type CalibrationMetricsInfo,
  type EscalationGateResult,
  type RecurrentKvCacheModeName,
} from "./serve.js";
export type {
  DepthDistillationModeName,
  DepthDistillationDivergenceName,
  DepthDistillationOptions,
  DepthDistillationStepResult,
  MeanFlowOptions,
  MeanFlowStepResult,
  ShortcutScfmOptions,
  ShortcutScfmStepResult,
} from "./framework.js";
export type {
  ProperScoringRuleName,
  CalibratedLossResult,
  MaskedPolicyLossResult,
  GrpoGuardOptions,
  GrpoGuardRatioResult,
  ReinFlowOptions,
  ReinFlowStepResult,
  FqlStepInput,
  FqlOptions,
  FqlStepResult,
} from "./rl.js";

export { algebra, geometry, analysis } from "./math_engines.js";
export type { QuadraturePoint } from "./math_engines.js";

export function version(): string {
  return native.version();
}

export function abiVersion(): number {
  return native.abiVersion();
}

export function coreOpCount(): number {
  return native.coreOpCount();
}

export function targetBackends(): string[] {
  return native.targetBackends();
}
