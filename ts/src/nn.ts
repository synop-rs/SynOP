import {
  native,
  type CorruptTokensResult,
  type DraftProposalInfo,
  type IzhikevichStepResult,
  type NativeActionConditionedDynamicsHandle,
  type NativeConditionedDiTBlockHandle,
  type NativeDiscreteDiffusionSchedulerHandle,
  type NativeDrafterHandle,
  type NativeEmbeddingHandle,
  type NativeEngramMemoryBlockHandle,
  type NativeEpropLinearHandle,
  type NativeGcnConvHandle,
  type NativeGraphBatchHandle,
  type NativeGraphLayerHandle,
  type NativeIzhikevichNeuronHandle,
  type NativeKvCacheHandle,
  type NativeLinearAttentionHandle,
  type NativeLinearHandle,
  type NativeLlamaForCausalLmHandle,
  type NativeManifoldHyperConnectionHandle,
  type NativeMultiHeadAttentionHandle,
  type NativeNoiseFlowSchedulerHandle,
  type NativeRaonHelmertRadialProjectorHandle,
  type NativeSinkhornKnoppProjectorHandle,
  type NativeStdpSynapseHandle,
  type NativeThreeInputStepHandle,
  type NativeTwoInputStepHandle,
  type NativeUnaryLayerHandle,
  type NativeUniversalMoeBlockHandle,
  type RaonDetailedProjection,
} from "./native.js";
import type {
  DataLoaderBatchInfo,
  DatasetSample,
  DynamicChunkRouteResult,
  IzhikevichInitState,
  MaskedDiffusionElboResult,
  MoeRoutingPlanInfo,
  MtpTrainingLossResult,
  NativeAttentionResidualConnectionHandle,
  NativeAuxLossFreeBiasStateHandle,
  NativeBitPackedSpikeLinearHandle,
  NativeDataLoaderHandle,
  NativeDiffusionStepOptionsHandle,
  NativeDynamicChunkRouterHandle,
  NativeEquivariantTpLayerHandle,
  NativeFlowChurnConfigHandle,
  NativeGatedResidualConnectionHandle,
  NativeGruCellHandle,
  NativeHNetBlockHandle,
  NativeHNetRaggedBackboneHandle,
  NativeHardwareAwareConfidenceSchedulerHandle,
  NativeHybridSequenceBlockHandle,
  NativeHyperConnectionHandle,
  NativeKeyCompressorHandle,
  NativeLatentBottleneckProjectorHandle,
  NativeLlamaBlockHandle,
  NativeLlamaConfigHandle,
  NativeLlamaForCausalLmCtorExt,
  NativeLoopedTransformerBlockHandle,
  NativeLstmCellHandle,
  NativeLutTokenCanonicalizerHandle,
  NativeMoeLayerHandle,
  NativeMtpDepthHeadHandle,
  NativeMtpModuleChainHandle,
  NativeMultiHeadNgramHasherHandle,
  NativeNoiseInjectionConfigHandle,
  NativePlifNeuronHandle,
  NativePortCrossFusionBlockHandle,
  NativeQuantizedLlamaForCausalLmHandle,
  NativeRmsNormHandle,
  NativeRunningNormStatsHandle,
  NativeStandardResidualHandle,
  NativeSubmanifoldSparseConv3DHandle,
  NativeTensorDatasetHandle,
  NativeTttLinearBlockHandle,
  NativeUniversalMoeRouterHandle,
  NativeVoxelRulebookHandle,
  NnEnumCatalog,
} from "./native_wave_b.js";
import { Tape, TrackedTensor, unwrapTape, unwrapTracked } from "./autograd.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export type DLoopConfidenceMetricName = "sum_log_prob" | "mean_log_prob" | "product_prob";

export type {
  CorruptTokensResult,
  DataLoaderBatchInfo,
  DatasetSample,
  DraftProposalInfo,
  DynamicChunkRouteResult,
  IzhikevichInitState,
  IzhikevichStepResult,
  MaskedDiffusionElboResult,
  MoeRoutingPlanInfo,
  MtpTrainingLossResult,
  NnEnumCatalog,
  RaonDetailedProjection,
};

function toF32(v: Float32Array | readonly number[]): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

const KV_CACHE_HANDLE = Symbol("synop.nn.kvCache");
const GRAPH_BATCH_HANDLE = Symbol("synop.nn.graphBatch");
const LLAMA_CFG_HANDLE = Symbol("synop.nn.llamaConfig");
const VOXEL_RULEBOOK_HANDLE = Symbol("synop.nn.voxelRulebook");
const TENSOR_DATASET_HANDLE = Symbol("synop.nn.tensorDataset");

export function joinParamPath(prefix: string, name: string): string {
  return native.nnJoinParamPath(prefix, name);
}

export function nnEnumCatalog(): NnEnumCatalog {
  return native.nnEnumCatalog();
}

export class Linear {
  readonly #inner: NativeLinearHandle;
  private constructor(handle: NativeLinearHandle) {
    this.#inner = handle;
  }
  static create(
    inFeatures: number,
    outFeatures: number,
    opts?: { bias?: boolean; seed?: bigint | number },
  ): Linear {
    return new Linear(
      new native.NativeLinear(
        inFeatures,
        outFeatures,
        opts?.bias ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  get inFeatures(): number {
    return this.#inner.inFeatures;
  }
  get outFeatures(): number {
    return this.#inner.outFeatures;
  }
  weight(): Tensor {
    return wrapNativeTensor(this.#inner.weight());
  }
  bias(): Tensor | null {
    const b = this.#inner.bias();
    return b ? wrapNativeTensor(b) : null;
  }
  setWeight(weight: Tensor): void {
    this.#inner.setWeight(unwrapNativeTensor(weight));
  }
  setBias(bias?: Tensor | null): void {
    this.#inner.setBias(bias ? unwrapNativeTensor(bias) : null);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
  forwardTrain(
    tape: Tape,
    x: TrackedTensor,
  ): { output: TrackedTensor; leaves: TrackedTensor[] } {
    const res = this.#inner.forwardTrain(unwrapTape(tape), unwrapTracked(x));
    return {
      output: TrackedTensor._fromNative(res.output()),
      leaves: res.leaves().map((l) => TrackedTensor._fromNative(l)),
    };
  }
  quantizeBlock(scheme: string): Linear {
    return new Linear(this.#inner.quantizeBlock(scheme));
  }
}

export class Embedding {
  readonly #inner: NativeEmbeddingHandle;
  constructor(vocabSize: number, dModel: number, seed?: bigint | number) {
    this.#inner = new native.NativeEmbedding(
      vocabSize,
      dModel,
      seed === undefined ? null : BigInt(seed),
    );
  }
  weight(): Tensor {
    return wrapNativeTensor(this.#inner.weight());
  }
  forward(ids: readonly number[]): Tensor {
    return wrapNativeTensor(this.#inner.forward([...ids]));
  }
}

export class RmsNorm {
  readonly #inner: NativeRmsNormHandle;
  constructor(dModel: number, eps = 1e-5) {
    this.#inner = new native.NativeRmsNorm(dModel, eps) as NativeRmsNormHandle;
  }
  get eps(): number {
    return this.#inner.eps;
  }
  weight(): Tensor {
    return wrapNativeTensor(this.#inner.weight());
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
  forwardTrain(
    tape: Tape,
    x: TrackedTensor,
  ): { output: TrackedTensor; leaves: TrackedTensor[] } {
    const res = this.#inner.forwardTrain(unwrapTape(tape), unwrapTracked(x));
    return {
      output: TrackedTensor._fromNative(res.output()),
      leaves: res.leaves().map((l) => TrackedTensor._fromNative(l)),
    };
  }
}

export class LayerNorm {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(normalizedShape: number, eps = 1e-5) {
    this.#inner = new native.NativeLayerNorm(normalizedShape, eps);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class GroupNorm {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(numGroups: number, numChannels: number, eps = 1e-5) {
    this.#inner = new native.NativeGroupNorm(numGroups, numChannels, eps);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class BatchNorm1d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(numFeatures: number, opts?: { momentum?: number; eps?: number }) {
    this.#inner = new native.NativeBatchNorm1D(
      numFeatures,
      opts?.momentum ?? null,
      opts?.eps ?? null,
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class BatchNorm2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(numFeatures: number, opts?: { momentum?: number; eps?: number }) {
    this.#inner = new native.NativeBatchNorm2D(
      numFeatures,
      opts?.momentum ?? null,
      opts?.eps ?? null,
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class InstanceNorm2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(numFeatures: number, eps = 1e-5) {
    this.#inner = new native.NativeInstanceNorm2D(numFeatures, eps);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class RunningNormStats {
  readonly #inner: NativeRunningNormStatsHandle;
  constructor(numFeatures: number) {
    this.#inner = new native.NativeRunningNormStats(numFeatures);
  }
  runningMean(): Tensor {
    return wrapNativeTensor(this.#inner.runningMean());
  }
  runningVar(): Tensor {
    return wrapNativeTensor(this.#inner.runningVar());
  }
}

export class Conv1d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    inChannels: number,
    outChannels: number,
    kernelSize: number,
    opts?: {
      stride?: number;
      padding?: number;
      dilation?: number;
      groups?: number;
      bias?: boolean;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeConv1D(
      inChannels,
      outChannels,
      kernelSize,
      opts?.stride ?? null,
      opts?.padding ?? null,
      opts?.dilation ?? null,
      opts?.groups ?? null,
      opts?.bias ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class Conv2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    inChannels: number,
    outChannels: number,
    kernelSize: readonly [number, number],
    opts?: {
      stride?: readonly [number, number];
      padding?: readonly [number, number];
      dilation?: readonly [number, number];
      groups?: number;
      bias?: boolean;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeConv2D(
      inChannels,
      outChannels,
      [...kernelSize],
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
      opts?.dilation ? [...opts.dilation] : null,
      opts?.groups ?? null,
      opts?.bias ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class Conv3d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    inChannels: number,
    outChannels: number,
    kernelSize: readonly [number, number, number],
    opts?: {
      stride?: readonly [number, number, number];
      padding?: readonly [number, number, number];
      bias?: boolean;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeConv3D(
      inChannels,
      outChannels,
      [...kernelSize],
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
      opts?.bias ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class ConvTranspose2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    inChannels: number,
    outChannels: number,
    kernelSize: readonly [number, number],
    opts?: {
      stride?: readonly [number, number];
      padding?: readonly [number, number];
      bias?: boolean;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeConvTranspose2D(
      inChannels,
      outChannels,
      [...kernelSize],
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
      opts?.bias ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class MaxPool2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    kernel: readonly [number, number],
    opts?: { stride?: readonly [number, number]; padding?: readonly [number, number] },
  ) {
    this.#inner = new native.NativeMaxPool2D(
      [...kernel],
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class AvgPool2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    kernel: readonly [number, number],
    opts?: { stride?: readonly [number, number]; padding?: readonly [number, number] },
  ) {
    this.#inner = new native.NativeAvgPool2D(
      [...kernel],
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class AdaptiveAvgPool2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(outHw: readonly [number, number]) {
    this.#inner = new native.NativeAdaptiveAvgPool2D([...outHw]);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class Upsample2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    outHw: readonly [number, number],
    opts?: { mode?: "nearest" | "bilinear"; alignCorners?: boolean },
  ) {
    this.#inner = new native.NativeUpsample2D(
      [...outHw],
      opts?.mode ?? null,
      opts?.alignCorners ?? null,
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class PixelShuffle {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(upscaleFactor: number) {
    this.#inner = new native.NativePixelShuffle(upscaleFactor);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class PixelUnshuffle {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(downscaleFactor: number) {
    this.#inner = new native.NativePixelUnshuffle(downscaleFactor);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class Pad2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    pad: readonly [number, number, number, number],
    mode?: "constant" | "reflect" | "replicate" | "edge",
  ) {
    this.#inner = new native.NativePad2D([...pad], mode ?? null);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class Dropout {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(p?: number) {
    this.#inner = new native.NativeDropout(p ?? null);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class Dropout2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(p?: number) {
    this.#inner = new native.NativeDropout2D(p ?? null);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class DropPath {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(dropProb?: number) {
    this.#inner = new native.NativeDropPath(dropProb ?? null);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class PReLU {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(opts?: { numParameters?: number; init?: number }) {
    this.#inner = new native.NativePReLu(opts?.numParameters ?? null, opts?.init ?? null);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class Flatten {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(startDim?: number) {
    this.#inner = new native.NativeFlatten(startDim ?? null);
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export function buildHelmertBasis(n: number): Float32Array {
  return native.nnBuildHelmertBasis(n);
}

export class RaonHelmertRadialProjector {
  readonly #inner: NativeRaonHelmertRadialProjectorHandle;
  constructor(numBranches: number, eta = 0.0) {
    this.#inner = new native.NativeRaonHelmertRadialProjector(numBranches, eta);
  }
  get methodName(): string {
    return this.#inner.methodName;
  }
  get numBranches(): number {
    return this.#inner.numBranches;
  }
  get paramLen(): number {
    return this.#inner.paramLen;
  }
  get eta(): number {
    return this.#inner.eta;
  }
  helmertQ(): Float32Array {
    return this.#inner.helmertQ();
  }
  project(zParams: Float32Array | readonly number[]): Float32Array {
    return this.#inner.project(toF32(zParams));
  }
  projectDetailed(
    zParams: Float32Array | readonly number[],
    etaOverride?: number,
  ): RaonDetailedProjection {
    return this.#inner.projectDetailed(toF32(zParams), etaOverride ?? null);
  }
}

export class SinkhornKnoppProjector {
  readonly #inner: NativeSinkhornKnoppProjectorHandle;
  constructor(numBranches: number, iters = 20) {
    this.#inner = new native.NativeSinkhornKnoppProjector(numBranches, iters);
  }
  get methodName(): string {
    return this.#inner.methodName;
  }
  get numBranches(): number {
    return this.#inner.numBranches;
  }
  get paramLen(): number {
    return this.#inner.paramLen;
  }
  project(params: Float32Array | readonly number[]): Float32Array {
    return this.#inner.project(toF32(params));
  }
}

export class ManifoldHyperConnection {
  readonly #inner: NativeManifoldHyperConnectionHandle;
  private constructor(h: NativeManifoldHyperConnectionHandle) {
    this.#inner = h;
  }
  static raonHelmert(
    numBranches: number,
    eta = 0.0,
    seed?: bigint | number,
  ): ManifoldHyperConnection {
    return new ManifoldHyperConnection(
      native.NativeManifoldHyperConnection.raonHelmert(
        numBranches,
        eta,
        seed === undefined ? null : BigInt(seed),
      ),
    );
  }
  static sinkhorn(
    numBranches: number,
    iters = 20,
    seed?: bigint | number,
  ): ManifoldHyperConnection {
    return new ManifoldHyperConnection(
      native.NativeManifoldHyperConnection.sinkhorn(
        numBranches,
        iters,
        seed === undefined ? null : BigInt(seed),
      ),
    );
  }
  mixingMatrix(): Float32Array {
    return this.#inner.mixingMatrix();
  }
}

export class StandardResidual {
  readonly #inner: NativeStandardResidualHandle;
  constructor() {
    this.#inner = new native.NativeStandardResidual();
  }
  get connectionName(): string {
    return this.#inner.connectionName;
  }
  applyStep(x: Tensor, sublayerOut: Tensor): Tensor {
    return wrapNativeTensor(
      this.#inner.applyStep(unwrapNativeTensor(x), unwrapNativeTensor(sublayerOut)),
    );
  }
}

export class HyperConnection {
  readonly #inner: NativeHyperConnectionHandle;
  constructor(opts?: { numBranches?: number; seed?: bigint | number }) {
    this.#inner = new native.NativeHyperConnection(
      opts?.numBranches ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  get connectionName(): string {
    return this.#inner.connectionName;
  }
  get numBranches(): number {
    return this.#inner.numBranches;
  }
  applyStep(x: Tensor, sublayerOut: Tensor): Tensor {
    return wrapNativeTensor(
      this.#inner.applyStep(unwrapNativeTensor(x), unwrapNativeTensor(sublayerOut)),
    );
  }
}

export class GatedResidualConnection {
  readonly #inner: NativeGatedResidualConnectionHandle;
  constructor(dModel: number, opts?: { numBranches?: number; seed?: bigint | number }) {
    this.#inner = new native.NativeGatedResidualConnection(
      dModel,
      opts?.numBranches ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  get connectionName(): string {
    return this.#inner.connectionName;
  }
  get numBranches(): number {
    return this.#inner.numBranches;
  }
  applyStep(x: Tensor, sublayerOut: Tensor): Tensor {
    return wrapNativeTensor(
      this.#inner.applyStep(unwrapNativeTensor(x), unwrapNativeTensor(sublayerOut)),
    );
  }
}

export class AttentionResidualConnection {
  readonly #inner: NativeAttentionResidualConnectionHandle;
  private constructor(h: NativeAttentionResidualConnectionHandle) {
    this.#inner = h;
  }
  static fullAttnRes(dModel: number, seed?: bigint | number): AttentionResidualConnection {
    return new AttentionResidualConnection(
      native.NativeAttentionResidualConnection.fullAttnRes(
        dModel,
        seed === undefined ? null : BigInt(seed),
      ),
    );
  }
  static blockAttnRes(dModel: number, seed?: bigint | number): AttentionResidualConnection {
    return new AttentionResidualConnection(
      native.NativeAttentionResidualConnection.blockAttnRes(
        dModel,
        seed === undefined ? null : BigInt(seed),
      ),
    );
  }
  get connectionName(): string {
    return this.#inner.connectionName;
  }
  attendOverDepth(candidates: readonly Tensor[]): { output: Tensor; weights: Float32Array } {
    const res = this.#inner.attendOverDepth(candidates.map(unwrapNativeTensor));
    return { output: wrapNativeTensor(res.output()), weights: res.weights };
  }
}

export class ResidualBlock {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(dim: number, seed?: bigint | number) {
    this.#inner = new native.NativeResidualBlock(
      dim,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class UnaryPortAdapter {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(inFeatures: number, outFeatures: number, seed?: bigint | number) {
    this.#inner = new native.NativeUnaryPortAdapter(
      inFeatures,
      outFeatures,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class PortCrossFusionBlock {
  readonly #inner: NativePortCrossFusionBlockHandle;
  constructor(dHidden: number, dCond: number, dOut: number, seed?: bigint | number) {
    this.#inner = new native.NativePortCrossFusionBlock(
      dHidden,
      dCond,
      dOut,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(hidden: Tensor, cond: Tensor): Tensor {
    return wrapNativeTensor(
      this.#inner.forward(unwrapNativeTensor(hidden), unwrapNativeTensor(cond)),
    );
  }
}

export class MultiHeadAttention {
  readonly #inner: NativeMultiHeadAttentionHandle;
  constructor(dModel: number, nHeads: number, seed?: bigint | number) {
    this.#inner = new native.NativeMultiHeadAttention(
      dModel,
      nHeads,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(qIn: Tensor, kvIn: Tensor, isCausal = false): Tensor {
    return wrapNativeTensor(
      this.#inner.forward(unwrapNativeTensor(qIn), unwrapNativeTensor(kvIn), isCausal),
    );
  }
}

export class UniversalAttention {
  readonly #inner: NativeUnaryLayerHandle;
  private constructor(h: NativeUnaryLayerHandle) {
    this.#inner = h;
  }
  static causalGqa(
    dModel: number,
    nHeads: number,
    opts?: { nKvHeads?: number; ropeTheta?: number; seed?: bigint | number },
  ): UniversalAttention {
    return new UniversalAttention(
      native.NativeUniversalAttention.causalGqa(
        dModel,
        nHeads,
        opts?.nKvHeads ?? null,
        opts?.ropeTheta ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  static bidirectional(
    dModel: number,
    nHeads: number,
    opts?: { qkNorm?: boolean; seed?: bigint | number },
  ): UniversalAttention {
    return new UniversalAttention(
      native.NativeUniversalAttention.bidirectional(
        dModel,
        nHeads,
        opts?.qkNorm ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  static causalMla(
    dModel: number,
    nHeads: number,
    qLoraRank: number,
    kvLoraRank: number,
    qkHeadDim: number,
    vHeadDim: number,
    seed?: bigint | number,
  ): UniversalAttention {
    return new UniversalAttention(
      native.NativeUniversalAttention.causalMla(
        dModel,
        nHeads,
        qLoraRank,
        kvLoraRank,
        qkHeadDim,
        vHeadDim,
        seed === undefined ? null : BigInt(seed),
      ),
    );
  }
  forward(hidden: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(hidden)));
  }
}

export class SparseAttentionBlock {
  readonly #inner: NativeUnaryLayerHandle;
  private constructor(h: NativeUnaryLayerHandle) {
    this.#inner = h;
  }
  static gatedMla(
    dModel: number,
    numQHeads: number,
    headDim: number,
    rotaryDim: number,
    opts?: { blockTokens?: number; topKBlocks?: number; seed?: bigint | number },
  ): SparseAttentionBlock {
    return new SparseAttentionBlock(
      native.NativeSparseAttentionBlock.gatedMla(
        dModel,
        numQHeads,
        headDim,
        rotaryDim,
        opts?.blockTokens ?? null,
        opts?.topKBlocks ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class LinearAttention {
  readonly #inner: NativeLinearAttentionHandle;
  constructor(
    variant: "standard" | "retnet" | "gla" | "mamba2_ssd" | "deltanet" | "gdn" | "gdn2" | "kda",
    dModel: number,
    nHeads: number,
    seed?: bigint | number,
  ) {
    this.#inner = new native.NativeLinearAttention(
      variant,
      dModel,
      nHeads,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(hidden: Tensor, initState?: Tensor): { output: Tensor; state: Tensor } {
    const [y, st] = this.#inner.forward(
      unwrapNativeTensor(hidden),
      initState ? unwrapNativeTensor(initState) : null,
    );
    if (!y || !st) throw new Error("expected [output, state] from LinearAttention");
    return { output: wrapNativeTensor(y), state: wrapNativeTensor(st) };
  }
}

export class AvgPoolCompressor {
  readonly #inner: NativeKeyCompressorHandle;
  constructor(window: number) {
    this.#inner = new native.NativeAvgPoolCompressor(window);
  }
  get compressionRatio(): number {
    return this.#inner.compressionRatio;
  }
  compressKeys(keys: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.compressKeys(unwrapNativeTensor(keys)));
  }
}

export class SoftmaxPoolCompressor {
  readonly #inner: NativeKeyCompressorHandle;
  constructor(window: number, dIdx: number, seed?: bigint | number) {
    this.#inner = new native.NativeSoftmaxPoolCompressor(
      window,
      dIdx,
      seed === undefined ? null : BigInt(seed),
    );
  }
  get compressionRatio(): number {
    return this.#inner.compressionRatio;
  }
  compressKeys(keys: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.compressKeys(unwrapNativeTensor(keys)));
  }
}

export class FpsL2KMeansCompressor {
  readonly #inner: NativeKeyCompressorHandle;
  constructor(blockTokens: number, centroidsPerBlock: number, iters?: number) {
    this.#inner = new native.NativeFpsL2KMeansCompressor(
      blockTokens,
      centroidsPerBlock,
      iters ?? null,
    );
  }
  get compressionRatio(): number {
    return this.#inner.compressionRatio;
  }
  compressKeys(keys: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.compressKeys(unwrapNativeTensor(keys)));
  }
}

export class HeavyKvCompressor {
  readonly #inner: NativeKeyCompressorHandle;
  constructor(window: number, residualBlend?: number) {
    this.#inner = new native.NativeHeavyKvCompressor(window, residualBlend ?? null);
  }
  get compressionRatio(): number {
    return this.#inner.compressionRatio;
  }
  compressKeys(keys: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.compressKeys(unwrapNativeTensor(keys)));
  }
}

export class UniversalMoeBlock {
  readonly #inner: NativeUniversalMoeBlockHandle;
  constructor(
    dModel: number,
    numRoutedExperts: number,
    topK: number,
    dFfnRouted: number,
    opts?: {
      numSharedExperts?: number;
      dFfnShared?: number;
      latentDim?: number;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeUniversalMoeBlock(
      dModel,
      numRoutedExperts,
      topK,
      dFfnRouted,
      opts?.numSharedExperts ?? null,
      opts?.dFfnShared ?? null,
      opts?.latentDim ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): {
    output: Tensor;
    totalBalanceLoss: number;
    loadCv: number;
    droppedAssignments: number;
    expertLoads: number[];
  } {
    const res = this.#inner.forward(unwrapNativeTensor(x));
    return {
      output: wrapNativeTensor(res.output()),
      totalBalanceLoss: res.totalBalanceLoss,
      loadCv: res.loadCv,
      droppedAssignments: res.droppedAssignments,
      expertLoads: res.expertLoads,
    };
  }
}

export class MoeLayer {
  readonly #inner: NativeMoeLayerHandle;
  constructor(dModel: number, dFf: number, numExperts: number, seed?: bigint | number) {
    this.#inner = new native.NativeMoeLayer(
      dModel,
      dFf,
      numExperts,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forwardTrain(
    tape: Tape,
    x: TrackedTensor,
  ): { output: TrackedTensor; probs: TrackedTensor; leaves: TrackedTensor[] } {
    const res = this.#inner.forwardTrain(unwrapTape(tape), unwrapTracked(x));
    return {
      output: TrackedTensor._fromNative(res.output()),
      probs: TrackedTensor._fromNative(res.probs()),
      leaves: res.leaves().map((l) => TrackedTensor._fromNative(l)),
    };
  }
}

export class SwiGluExpert {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(dIo: number, dFfn: number, seed?: bigint | number) {
    this.#inner = new native.NativeSwiGluExpert(
      dIo,
      dFfn,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class SharedExpertBranch {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    numShared: number,
    dModel: number,
    dFfnShared: number,
    opts?: { withSigmoidGate?: boolean; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeSharedExpertBranch(
      numShared,
      dModel,
      dFfnShared,
      opts?.withSigmoidGate ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class LatentBottleneckProjector {
  readonly #inner: NativeLatentBottleneckProjectorHandle;
  constructor(
    dModel: number,
    dLatent: number,
    opts?: { useLatentNorm?: boolean; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeLatentBottleneckProjector(
      dModel,
      dLatent,
      opts?.useLatentNorm ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  get compressionRatio(): number {
    return this.#inner.compressionRatio;
  }
  compress(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.compress(unwrapNativeTensor(x)));
  }
  expand(z: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.expand(unwrapNativeTensor(z)));
  }
}

export class AuxLossFreeBiasState {
  readonly #inner: NativeAuxLossFreeBiasStateHandle;
  constructor(
    numExperts: number,
    opts?: { updateRateGamma?: number; biasClamp?: number },
  ) {
    this.#inner = new native.NativeAuxLossFreeBiasState(
      numExperts,
      opts?.updateRateGamma ?? null,
      opts?.biasClamp ?? null,
    );
  }
  get biases(): Float32Array {
    return this.#inner.biases;
  }
  updateFromLoads(expertLoads: readonly number[]): void {
    this.#inner.updateFromLoads([...expertLoads]);
  }
}

export class UniversalMoeRouter {
  readonly #inner: NativeUniversalMoeRouterHandle;
  constructor(
    dModel: number,
    numExperts: number,
    opts?: {
      topK?: number;
      affinity?: "softmax" | "sigmoid";
      normTopkProb?: boolean;
      routedScalingFactor?: number;
      biasGamma?: number;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeUniversalMoeRouter(
      dModel,
      numExperts,
      opts?.topK ?? null,
      opts?.affinity ?? null,
      opts?.normTopkProb ?? null,
      opts?.routedScalingFactor ?? null,
      opts?.biasGamma ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  route(x: Tensor, batchSize?: number): MoeRoutingPlanInfo {
    return this.#inner.route(unwrapNativeTensor(x), batchSize ?? null);
  }
}

export class KvCache {
  readonly [KV_CACHE_HANDLE]: NativeKvCacheHandle;
  constructor(
    nLayers: number,
    batchSize: number,
    nKvHeads: number,
    maxSeqLen: number,
    headDim: number,
  ) {
    this[KV_CACHE_HANDLE] = new native.NativeKvCache(
      nLayers,
      batchSize,
      nKvHeads,
      maxSeqLen,
      headDim,
    );
  }
}

export class LlamaConfig {
  readonly [LLAMA_CFG_HANDLE]: NativeLlamaConfigHandle;
  constructor(opts: {
    vocabSize: number;
    dModel: number;
    nLayers: number;
    nHeads: number;
    nKvHeads?: number;
    dFf?: number;
    ropeTheta?: number;
    rmsEps?: number;
  }) {
    this[LLAMA_CFG_HANDLE] = new native.NativeLlamaConfig(
      opts.vocabSize,
      opts.dModel,
      opts.nLayers,
      opts.nHeads,
      opts.nKvHeads ?? null,
      opts.dFf ?? null,
      opts.ropeTheta ?? null,
      opts.rmsEps ?? null,
    );
  }
  get vocabSize(): number {
    return this[LLAMA_CFG_HANDLE].vocabSize;
  }
  get dModel(): number {
    return this[LLAMA_CFG_HANDLE].dModel;
  }
  get nLayers(): number {
    return this[LLAMA_CFG_HANDLE].nLayers;
  }
  get nHeads(): number {
    return this[LLAMA_CFG_HANDLE].nHeads;
  }
  get nKvHeads(): number {
    return this[LLAMA_CFG_HANDLE].nKvHeads;
  }
  get dFf(): number {
    return this[LLAMA_CFG_HANDLE].dFf;
  }
  get ropeTheta(): number {
    return this[LLAMA_CFG_HANDLE].ropeTheta;
  }
  get rmsEps(): number {
    return this[LLAMA_CFG_HANDLE].rmsEps;
  }
}

export class LlamaBlock {
  readonly #inner: NativeLlamaBlockHandle;
  constructor(cfg: LlamaConfig, seed?: bigint | number) {
    this.#inner = new native.NativeLlamaBlock(
      cfg[LLAMA_CFG_HANDLE],
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
  numParams(): number {
    return this.#inner.numParams();
  }
}

export class LlamaForCausalLM {
  readonly #inner: NativeLlamaForCausalLmHandle;
  private static _fromNative(handle: NativeLlamaForCausalLmHandle): LlamaForCausalLM {
    return new LlamaForCausalLM(handle as never);
  }
  constructor(
    opts: {
      vocabSize: number;
      dModel: number;
      nLayers: number;
      nHeads: number;
      nKvHeads?: number;
      dFf?: number;
      ropeTheta?: number;
      rmsEps?: number;
      seed?: bigint | number;
    },
  ) {
    if (
      typeof (opts as unknown as NativeLlamaForCausalLmHandle).forward === "function" &&
      !("vocabSize" in opts)
    ) {
      this.#inner = opts as unknown as NativeLlamaForCausalLmHandle;
    } else {
      this.#inner = new native.NativeLlamaForCausalLm(
        opts.vocabSize,
        opts.dModel,
        opts.nLayers,
        opts.nHeads,
        opts.nKvHeads ?? null,
        opts.dFf ?? null,
        opts.ropeTheta ?? null,
        opts.rmsEps ?? null,
        opts.seed === undefined ? null : BigInt(opts.seed),
      );
    }
  }
  static fromConfig(cfg: LlamaConfig, seed?: bigint | number): LlamaForCausalLM {
    const ctor = native.NativeLlamaForCausalLm as unknown as NativeLlamaForCausalLmCtorExt;
    return LlamaForCausalLM._fromNative(
      ctor.fromConfig(cfg[LLAMA_CFG_HANDLE], seed === undefined ? null : BigInt(seed)),
    );
  }
  forward(tokenIds: readonly number[], batch: number, seqLen: number): Tensor {
    return wrapNativeTensor(this.#inner.forward([...tokenIds], batch, seqLen));
  }
  decodeStep(nextTokenIds: readonly number[], batch: number, cache: KvCache): Tensor {
    return wrapNativeTensor(this.#inner.decodeStep([...nextTokenIds], batch, cache[KV_CACHE_HANDLE]));
  }
  forwardBackwardLoss(
    tokenIds: readonly number[],
    targets: readonly number[],
    batch: number,
    seqLen: number,
  ): number {
    return this.#inner.forwardBackwardLoss([...tokenIds], [...targets], batch, seqLen);
  }
}

export class QuantizedLinearQ40 {
  readonly #inner: NativeUnaryLayerHandle;
  private constructor(h: NativeUnaryLayerHandle) {
    this.#inner = h;
  }
  static fromF32Weights(
    weights: Float32Array | readonly number[],
    outFeatures: number,
    inFeatures: number,
  ): QuantizedLinearQ40 {
    return new QuantizedLinearQ40(
      native.NativeQuantizedLinearQ40.fromF32Weights(toF32(weights), outFeatures, inFeatures),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class QuantizedLlamaForCausalLM {
  readonly #inner: NativeQuantizedLlamaForCausalLmHandle;
  private constructor(h: NativeQuantizedLlamaForCausalLmHandle) {
    this.#inner = h;
  }
  static loadGgufMmap(path: string): QuantizedLlamaForCausalLM {
    return new QuantizedLlamaForCausalLM(native.NativeQuantizedLlamaForCausalLm.loadGgufMmap(path));
  }
  forward(tokens: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(tokens)));
  }
  prefill(prompt: Tensor, cache: KvCache): Tensor {
    return wrapNativeTensor(this.#inner.prefill(unwrapNativeTensor(prompt), cache[KV_CACHE_HANDLE]));
  }
  decodeStep(nextTokenIds: Tensor, cache: KvCache): Tensor {
    return wrapNativeTensor(
      this.#inner.decodeStep(unwrapNativeTensor(nextTokenIds), cache[KV_CACHE_HANDLE]),
    );
  }
}

export class HNetBlock {
  readonly #inner: NativeHNetBlockHandle;
  constructor(
    dByte: number,
    dMain: number,
    nMainHeads: number,
    opts?: {
      nMainKvHeads?: number;
      dFfByte?: number;
      dFfMain?: number;
      boundaryThreshold?: number;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeHNetBlock(
      dByte,
      dMain,
      nMainHeads,
      opts?.nMainKvHeads ?? null,
      opts?.dFfByte ?? null,
      opts?.dFfMain ?? null,
      opts?.boundaryThreshold ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(hidden: Tensor): { output: Tensor; boundaryProbs: Float32Array } {
    const res = this.#inner.forward(unwrapNativeTensor(hidden));
    return { output: wrapNativeTensor(res.output()), boundaryProbs: res.boundaryProbs };
  }
}

export class HNetRaggedBackbone {
  readonly #inner: NativeHNetRaggedBackboneHandle;
  constructor(
    dMain: number,
    opts?: {
      nHeads?: number;
      nKvHeads?: number;
      dFf?: number;
      normEps?: number;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeHNetRaggedBackbone(
      dMain,
      opts?.nHeads ?? null,
      opts?.nKvHeads ?? null,
      opts?.dFf ?? null,
      opts?.normEps ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forwardRagged(packed: Tensor, cuSeqlens: readonly number[]): Tensor {
    return wrapNativeTensor(this.#inner.forwardRagged(unwrapNativeTensor(packed), [...cuSeqlens]));
  }
}

export class DynamicChunkRouter {
  readonly #inner: NativeDynamicChunkRouterHandle;
  constructor(dByte: number, opts?: { threshold?: number; seed?: bigint | number }) {
    this.#inner = new native.NativeDynamicChunkRouter(
      dByte,
      opts?.threshold ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  route(h: Tensor): DynamicChunkRouteResult {
    return this.#inner.route(unwrapNativeTensor(h));
  }
}

export class Fno2dBlock {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    channels: number,
    gridH: number,
    gridW: number,
    modesH: number,
    modesW: number,
    seed?: bigint | number,
  ) {
    this.#inner = new native.NativeFno2DBlock(
      channels,
      gridH,
      gridW,
      modesH,
      modesW,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class TttLinearBlock {
  readonly #inner: NativeTttLinearBlockHandle;
  constructor(
    hiddenSize: number,
    opts?: { miniBatchSize?: number; baseLr?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeTttLinearBlock(
      hiddenSize,
      opts?.miniBatchSize ?? null,
      opts?.baseLr ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): { output: Tensor; adaptedWeight: Tensor; adaptedBias: Tensor } {
    const [y, w, b] = this.#inner.forward(unwrapNativeTensor(x));
    if (!y || !w || !b) throw new Error("expected [output, weight, bias] from TttLinearBlock");
    return {
      output: wrapNativeTensor(y),
      adaptedWeight: wrapNativeTensor(w),
      adaptedBias: wrapNativeTensor(b),
    };
  }
}

export class DeformConv2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    inChannels: number,
    outChannels: number,
    opts?: {
      kernelSize?: readonly [number, number];
      stride?: readonly [number, number];
      padding?: readonly [number, number];
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeDeformConv2D(
      inChannels,
      outChannels,
      opts?.kernelSize ? [...opts.kernelSize] : null,
      opts?.stride ? [...opts.stride] : null,
      opts?.padding ? [...opts.padding] : null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class SpectralConv1d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(inChannels: number, outChannels: number, modes: number, seed?: bigint | number) {
    this.#inner = new native.NativeSpectralConv1D(
      inChannels,
      outChannels,
      modes,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class SpectralConv2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    cIn: number,
    cOut: number,
    modesH: number,
    modesW: number,
    seed?: bigint | number,
  ) {
    this.#inner = new native.NativeSpectralConv2D(
      cIn,
      cOut,
      modesH,
      modesW,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class EquivariantTpLayer {
  readonly #inner: NativeEquivariantTpLayerHandle;
  constructor(inChannels: number, outChannels: number, seed?: bigint | number) {
    this.#inner = new native.NativeEquivariantTpLayer(
      inChannels,
      outChannels,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor, coords: Tensor): Tensor {
    return wrapNativeTensor(
      this.#inner.forward(unwrapNativeTensor(x), unwrapNativeTensor(coords)),
    );
  }
}

export class VoxelRulebook {
  readonly [VOXEL_RULEBOOK_HANDLE]: NativeVoxelRulebookHandle;
  private constructor(h: NativeVoxelRulebookHandle) {
    this[VOXEL_RULEBOOK_HANDLE] = h;
  }
  static build(
    coords: readonly (readonly number[])[],
    kernelSize: readonly [number, number, number],
  ): VoxelRulebook {
    return new VoxelRulebook(
      native.NativeVoxelRulebook.build(
        coords.map((c) => [...c]),
        [...kernelSize],
      ),
    );
  }
  get nActive(): number {
    return this[VOXEL_RULEBOOK_HANDLE].nActive;
  }
  get totalRules(): number {
    return this[VOXEL_RULEBOOK_HANDLE].totalRules;
  }
}

export class SubmanifoldSparseConv3d {
  readonly #inner: NativeSubmanifoldSparseConv3DHandle;
  constructor(
    inChannels: number,
    outChannels: number,
    opts?: {
      kernelSize?: readonly [number, number, number];
      withBias?: boolean;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeSubmanifoldSparseConv3D(
      inChannels,
      outChannels,
      opts?.kernelSize ? [...opts.kernelSize] : null,
      opts?.withBias ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(feats: Tensor, rulebook: VoxelRulebook): Tensor {
    return wrapNativeTensor(
      this.#inner.forward(unwrapNativeTensor(feats), rulebook[VOXEL_RULEBOOK_HANDLE]),
    );
  }
}

export class GruCell {
  readonly #inner: NativeGruCellHandle;
  constructor(inputSize: number, hiddenSize: number, seed?: bigint | number) {
    this.#inner = new native.NativeGruCell(
      inputSize,
      hiddenSize,
      seed === undefined ? null : BigInt(seed),
    );
  }
  get hiddenSize(): number {
    return this.#inner.hiddenSize;
  }
  unrollTrain(
    tape: Tape,
    xs: readonly TrackedTensor[],
    h0: TrackedTensor,
  ): { output: TrackedTensor; leaves: TrackedTensor[] } {
    const res = this.#inner.unrollTrain(
      unwrapTape(tape),
      xs.map(unwrapTracked),
      unwrapTracked(h0),
    );
    return {
      output: TrackedTensor._fromNative(res.output()),
      leaves: res.leaves().map((l) => TrackedTensor._fromNative(l)),
    };
  }
}

export class LstmCell {
  readonly #inner: NativeLstmCellHandle;
  constructor(inputSize: number, hiddenSize: number, seed?: bigint | number) {
    this.#inner = new native.NativeLstmCell(
      inputSize,
      hiddenSize,
      seed === undefined ? null : BigInt(seed),
    );
  }
  get hiddenSize(): number {
    return this.#inner.hiddenSize;
  }
  unrollTrain(
    tape: Tape,
    xs: readonly TrackedTensor[],
    h0: TrackedTensor,
    c0: TrackedTensor,
  ): { hn: TrackedTensor; cn: TrackedTensor; leaves: TrackedTensor[] } {
    const res = this.#inner.unrollTrain(
      unwrapTape(tape),
      xs.map(unwrapTracked),
      unwrapTracked(h0),
      unwrapTracked(c0),
    );
    return {
      hn: TrackedTensor._fromNative(res.hn()),
      cn: TrackedTensor._fromNative(res.cn()),
      leaves: res.leaves().map((l) => TrackedTensor._fromNative(l)),
    };
  }
}

export class LoopedTransformerBlock {
  readonly #inner: NativeLoopedTransformerBlockHandle;
  constructor(
    dModel: number,
    dFf: number,
    opts?: {
      numHeads?: number;
      maxLoops?: number;
      minLoops?: number;
      haltingThreshold?: number;
      injectionMode?: string;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeLoopedTransformerBlock(
      dModel,
      dFf,
      opts?.numHeads ?? null,
      opts?.maxLoops ?? null,
      opts?.minLoops ?? null,
      opts?.haltingThreshold ?? null,
      opts?.injectionMode ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor, overrideMaxLoops?: number): { output: Tensor; loopsExecuted: number } {
    const res = this.#inner.forward(unwrapNativeTensor(x), overrideMaxLoops ?? null);
    return { output: wrapNativeTensor(res.output()), loopsExecuted: res.loopsExecuted };
  }
}

export class HybridSequenceBlock {
  readonly #inner: NativeHybridSequenceBlockHandle;
  constructor(
    dModel: number,
    opts?: {
      nHeads?: number;
      dFf?: number;
      variant?: string;
      normEps?: number;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeHybridSequenceBlock(
      dModel,
      opts?.nHeads ?? null,
      opts?.dFf ?? null,
      opts?.variant ?? null,
      opts?.normEps ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  get mixerKind(): string {
    return this.#inner.mixerKind;
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class SsmBlock {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(dModel: number, dState = 16, seed?: bigint | number) {
    this.#inner = new native.NativeSsmBlock(
      dModel,
      dState,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class LutTokenCanonicalizer {
  readonly #inner: NativeLutTokenCanonicalizerHandle;
  private constructor(h: NativeLutTokenCanonicalizerHandle) {
    this.#inner = h;
  }
  static fromVocabSurfaces(surfaces: readonly string[]): LutTokenCanonicalizer {
    return new LutTokenCanonicalizer(
      native.NativeLutTokenCanonicalizer.fromVocabSurfaces([...surfaces]),
    );
  }
  static identity(vocabSize: number): LutTokenCanonicalizer {
    return new LutTokenCanonicalizer(native.NativeLutTokenCanonicalizer.identity(vocabSize));
  }
  get uniqueCanonicalCount(): number {
    return this.#inner.uniqueCanonicalCount;
  }
  canonicalizeIds(rawIds: readonly number[]): number[] {
    return this.#inner.canonicalizeIds([...rawIds]);
  }
}

export class MultiHeadNgramHasher {
  readonly #inner: NativeMultiHeadNgramHasherHandle;
  constructor(opts?: {
    ngramOrders?: readonly number[];
    headsPerOrder?: number;
    baseBuckets?: number;
  }) {
    this.#inner = new native.NativeMultiHeadNgramHasher(
      opts?.ngramOrders ? [...opts.ngramOrders] : null,
      opts?.headsPerOrder ?? null,
      opts?.baseBuckets ?? null,
    );
  }
  get numTotalHeads(): number {
    return this.#inner.numTotalHeads;
  }
  get totalEntries(): number {
    return this.#inner.totalEntries;
  }
  hashSequence(canonicalIds: readonly number[]): number[] {
    return this.#inner.hashSequence([...canonicalIds]);
  }
}

export class EngramMemoryBlock {
  readonly #inner: NativeEngramMemoryBlockHandle;
  constructor(
    dModel: number,
    dMem: number,
    vocabSize: number,
    opts?: {
      ngramOrders?: readonly number[];
      headsPerOrder?: number;
      baseBucketsPerHead?: number;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeEngramMemoryBlock(
      dModel,
      dMem,
      vocabSize,
      opts?.ngramOrders ? [...opts.ngramOrders] : null,
      opts?.headsPerOrder ?? null,
      opts?.baseBucketsPerHead ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(hidden: Tensor, tokenIds: readonly number[]): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(hidden), [...tokenIds]));
  }
}

export class NoiseFlowScheduler {
  readonly #inner: NativeNoiseFlowSchedulerHandle;
  private constructor(h: NativeNoiseFlowSchedulerHandle) {
    this.#inner = h;
  }
  static rectifiedFlow(shift = 1.0): NoiseFlowScheduler {
    return new NoiseFlowScheduler(native.NativeNoiseFlowScheduler.rectifiedFlow(shift));
  }
  static ddimDefault(numTrainSteps = 1000, eta = 0.0): NoiseFlowScheduler {
    return new NoiseFlowScheduler(native.NativeNoiseFlowScheduler.ddimDefault(numTrainSteps, eta));
  }
  timesteps(numInferenceSteps: number): Float32Array {
    return this.#inner.timesteps(numInferenceSteps);
  }
  addNoise(cleanX0: Tensor, noise: Tensor, tNorm: number): Tensor {
    return wrapNativeTensor(
      this.#inner.addNoise(unwrapNativeTensor(cleanX0), unwrapNativeTensor(noise), tNorm),
    );
  }
  step(modelOutput: Tensor, tCurr: number, tNext: number, xT: Tensor): Tensor {
    return wrapNativeTensor(
      this.#inner.step(unwrapNativeTensor(modelOutput), tCurr, tNext, unwrapNativeTensor(xT)),
    );
  }
  sampleLogitNormalTimesteps(
    batch: number,
    opts?: { mean?: number; std?: number; seed?: bigint | number; stepIdx?: bigint | number },
  ): Float32Array {
    return this.#inner.sampleLogitNormalTimesteps(
      batch,
      opts?.mean ?? null,
      opts?.std ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
      opts?.stepIdx === undefined ? null : BigInt(opts.stepIdx),
    );
  }
  sinusoidalTimestepEmbedding(
    timesteps: Float32Array | readonly number[],
    dim: number,
    maxPeriod?: number,
  ): Tensor {
    return wrapNativeTensor(
      this.#inner.sinusoidalTimestepEmbedding(toF32(timesteps), dim, maxPeriod ?? null),
    );
  }
}

export class NoiseInjectionConfig {
  readonly #inner: NativeNoiseInjectionConfigHandle;
  constructor(opts?: { noiseOffset?: number; inputPerturbation?: number }) {
    this.#inner = new native.NativeNoiseInjectionConfig(
      opts?.noiseOffset ?? null,
      opts?.inputPerturbation ?? null,
    );
  }
  get noiseOffset(): number {
    return this.#inner.noiseOffset;
  }
  get inputPerturbation(): number {
    return this.#inner.inputPerturbation;
  }
}

export class FlowChurnConfig {
  readonly #inner: NativeFlowChurnConfigHandle;
  constructor(opts?: { sChurn?: number; sTmin?: number; sTmax?: number; sNoise?: number }) {
    this.#inner = new native.NativeFlowChurnConfig(
      opts?.sChurn ?? null,
      opts?.sTmin ?? null,
      opts?.sTmax ?? null,
      opts?.sNoise ?? null,
    );
  }
  get sChurn(): number {
    return this.#inner.sChurn;
  }
  get sTmin(): number {
    return this.#inner.sTmin;
  }
  get sTmax(): number {
    return this.#inner.sTmax;
  }
  get sNoise(): number {
    return this.#inner.sNoise;
  }
}

export class DiffusionStepOptions {
  readonly #inner: NativeDiffusionStepOptionsHandle;
  constructor(opts?: {
    predictionType?: string;
    varianceType?: string;
    clipSample?: number;
    dynamicThresholdingRatio?: number;
    numInferenceSteps?: number;
  }) {
    this.#inner = new native.NativeDiffusionStepOptions(
      opts?.predictionType ?? null,
      opts?.varianceType ?? null,
      opts?.clipSample ?? null,
      opts?.dynamicThresholdingRatio ?? null,
      opts?.numInferenceSteps ?? null,
    );
  }
  get predictionType(): string {
    return this.#inner.predictionType;
  }
  get varianceType(): string {
    return this.#inner.varianceType;
  }
  get numInferenceSteps(): number {
    return this.#inner.numInferenceSteps;
  }
}

export class ConditionedDiTBlock {
  readonly #inner: NativeConditionedDiTBlockHandle;
  constructor(
    dModel: number,
    dCond: number,
    nHeads: number,
    opts?: { dFf?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeConditionedDiTBlock(
      dModel,
      dCond,
      nHeads,
      opts?.dFf ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(hidden: Tensor, cond: Tensor): Tensor {
    return wrapNativeTensor(
      this.#inner.forward(unwrapNativeTensor(hidden), unwrapNativeTensor(cond)),
    );
  }
}

export class DiscreteDiffusionScheduler {
  readonly #inner: NativeDiscreteDiffusionSchedulerHandle;
  private constructor(h: NativeDiscreteDiffusionSchedulerHandle) {
    this.#inner = h;
  }
  static lladaDefault(vocabSize: number, maskTokenId: number): DiscreteDiffusionScheduler {
    return new DiscreteDiffusionScheduler(
      native.NativeDiscreteDiffusionScheduler.lladaDefault(vocabSize, maskTokenId),
    );
  }
  static diffusionGemmaDefault(
    vocabSize: number,
    maskTokenId: number,
    blockSize: number,
  ): DiscreteDiffusionScheduler {
    return new DiscreteDiffusionScheduler(
      native.NativeDiscreteDiffusionScheduler.diffusionGemmaDefault(
        vocabSize,
        maskTokenId,
        blockSize,
      ),
    );
  }
  static tidarDefault(vocabSize: number, maskTokenId: number): DiscreteDiffusionScheduler {
    return new DiscreteDiffusionScheduler(
      native.NativeDiscreteDiffusionScheduler.tidarDefault(vocabSize, maskTokenId),
    );
  }
  forwardCorruptTokens(
    cleanIds: readonly number[],
    promptLen: number,
    t: number,
    seed?: bigint | number,
  ): CorruptTokensResult {
    return this.#inner.forwardCorruptTokens(
      [...cleanIds],
      promptLen,
      t,
      seed === undefined ? null : BigInt(seed),
    );
  }
  computeMaskedDiffusionElboLoss(
    logits: Tensor,
    cleanIds: readonly (readonly number[])[],
    maskFlags: readonly (readonly boolean[])[],
    t: number,
  ): MaskedDiffusionElboResult {
    return this.#inner.computeMaskedDiffusionElboLoss(
      unwrapNativeTensor(logits),
      cleanIds.map((r) => [...r]),
      maskFlags.map((r) => [...r]),
      t,
    );
  }
}

export class MtpDepthHead {
  readonly #inner: NativeMtpDepthHeadHandle;
  constructor(dModel: number, seed?: bigint | number) {
    this.#inner = new native.NativeMtpDepthHead(
      dModel,
      seed === undefined ? null : BigInt(seed),
    );
  }
  step(hPrev: Tensor, tokEmb: Tensor): Tensor {
    return wrapNativeTensor(
      this.#inner.step(unwrapNativeTensor(hPrev), unwrapNativeTensor(tokEmb)),
    );
  }
}

export class MtpModuleChain {
  readonly #inner: NativeMtpModuleChainHandle;
  constructor(
    vocabSize: number,
    dModel: number,
    opts?: { depth?: number; lossWeight?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeMtpModuleChain(
      vocabSize,
      dModel,
      opts?.depth ?? null,
      opts?.lossWeight ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    ) as NativeMtpModuleChainHandle;
  }
  proposeDraft(
    lastHidden: Tensor,
    anchorTokens: readonly number[],
    draftLen = 3,
  ): DraftProposalInfo {
    return this.#inner.proposeDraft(unwrapNativeTensor(lastHidden), [...anchorTokens], draftLen);
  }
  computeMtpTrainingLoss(
    hSeq: Tensor,
    tokenIds: readonly (readonly number[])[],
  ): MtpTrainingLossResult {
    return this.#inner.computeMtpTrainingLoss(
      unwrapNativeTensor(hSeq),
      tokenIds.map((r) => [...r]),
    );
  }
}

export class DFlashBlockDiffusionDrafter {
  readonly #inner: NativeDrafterHandle;
  constructor(
    vocabSize: number,
    dModel: number,
    opts?: { blockLen?: number; numInjectedLayers?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeDFlashBlockDiffusionDrafter(
      vocabSize,
      dModel,
      opts?.blockLen ?? null,
      opts?.numInjectedLayers ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  proposeDraft(
    lastHidden: Tensor,
    anchorTokens: readonly number[],
    draftLen = 4,
  ): DraftProposalInfo {
    return this.#inner.proposeDraft(unwrapNativeTensor(lastHidden), [...anchorTokens], draftLen);
  }
}

export class DSparkConfidenceDrafter {
  readonly #inner: NativeDrafterHandle;
  constructor(
    vocabSize: number,
    dModel: number,
    opts?: { lowRank?: number; maxSteps?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeDSparkConfidenceDrafter(
      vocabSize,
      dModel,
      opts?.lowRank ?? null,
      opts?.maxSteps ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  proposeDraft(
    lastHidden: Tensor,
    anchorTokens: readonly number[],
    draftLen = 4,
  ): DraftProposalInfo {
    return this.#inner.proposeDraft(unwrapNativeTensor(lastHidden), [...anchorTokens], draftLen);
  }
}

export class HardwareAwareConfidenceScheduler {
  readonly #inner: NativeHardwareAwareConfidenceSchedulerHandle;
  constructor(opts?: {
    minLen?: number;
    maxLen?: number;
    survivalStopThreshold?: number;
  }) {
    this.#inner = new native.NativeHardwareAwareConfidenceScheduler(
      opts?.minLen ?? null,
      opts?.maxLen ?? null,
      opts?.survivalStopThreshold ?? null,
    );
  }
  shouldStopDrafting(stepConfidences: Float32Array | readonly number[]): boolean {
    return this.#inner.shouldStopDrafting(toF32(stepConfidences));
  }
  chooseVerifyLength(stepConfidences: Float32Array | readonly number[]): number {
    return this.#inner.chooseVerifyLength(toF32(stepConfidences));
  }
}

export class GraphBatch {
  readonly [GRAPH_BATCH_HANDLE]: NativeGraphBatchHandle;
  constructor(
    numNodes: number,
    edgeSrc: readonly number[],
    edgeDst: readonly number[],
    opts?: { nodeGraphId?: readonly number[]; numGraphs?: number },
  ) {
    this[GRAPH_BATCH_HANDLE] = new native.NativeGraphBatch(
      numNodes,
      [...edgeSrc],
      [...edgeDst],
      opts?.nodeGraphId ? [...opts.nodeGraphId] : null,
      opts?.numGraphs ?? null,
    );
  }
  get numNodes(): number {
    return this[GRAPH_BATCH_HANDLE].numNodes;
  }
  get numEdges(): number {
    return this[GRAPH_BATCH_HANDLE].numEdges;
  }
  setEdgeAttr(edgeAttr: Tensor): void {
    this[GRAPH_BATCH_HANDLE].setEdgeAttr(unwrapNativeTensor(edgeAttr));
  }
  setEdgeType(edgeType: readonly number[]): void {
    this[GRAPH_BATCH_HANDLE].setEdgeType([...edgeType]);
  }
}

export class GcnConv {
  readonly #inner: NativeGcnConvHandle;
  constructor(inFeatures: number, outFeatures: number, seed?: bigint | number) {
    this.#inner = new native.NativeGcnConv(
      inFeatures,
      outFeatures,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor, edgeSrc: Tensor, edgeDst: Tensor, edgeWeight: Tensor): Tensor {
    return wrapNativeTensor(
      this.#inner.forward(
        unwrapNativeTensor(x),
        unwrapNativeTensor(edgeSrc),
        unwrapNativeTensor(edgeDst),
        unwrapNativeTensor(edgeWeight),
      ),
    );
  }
}

export class GatV2Conv {
  readonly #inner: NativeGraphLayerHandle;
  constructor(
    inDim: number,
    outHeadDim: number,
    numHeads: number,
    opts?: { negSlope?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeGatV2Conv(
      inDim,
      outHeadDim,
      numHeads,
      opts?.negSlope ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor, graph: GraphBatch): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x), graph[GRAPH_BATCH_HANDLE]));
  }
}

export class GraphSageConv {
  readonly #inner: NativeGraphLayerHandle;
  constructor(
    inDim: number,
    outDim: number,
    opts?: { agg?: "sum" | "mean" | "max"; l2Normalize?: boolean; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeGraphSageConv(
      inDim,
      outDim,
      opts?.agg ?? null,
      opts?.l2Normalize ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor, graph: GraphBatch): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x), graph[GRAPH_BATCH_HANDLE]));
  }
}

export class GinConv {
  readonly #inner: NativeGraphLayerHandle;
  constructor(
    inDim: number,
    hiddenDim: number,
    outDim: number,
    opts?: { initEps?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeGinConv(
      inDim,
      hiddenDim,
      outDim,
      opts?.initEps ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor, graph: GraphBatch): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x), graph[GRAPH_BATCH_HANDLE]));
  }
}

export class MpnnEdgeConv {
  readonly #inner: NativeGraphLayerHandle;
  constructor(nodeDim: number, edgeDim: number, outDim: number, seed?: bigint | number) {
    this.#inner = new native.NativeMpnnEdgeConv(
      nodeDim,
      edgeDim,
      outDim,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor, graph: GraphBatch): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x), graph[GRAPH_BATCH_HANDLE]));
  }
}

export class RGcnConv {
  readonly #inner: NativeGraphLayerHandle;
  constructor(
    inDim: number,
    outDim: number,
    numRelations: number,
    opts?: { numBases?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeRGcnConv(
      inDim,
      outDim,
      numRelations,
      opts?.numBases ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor, graph: GraphBatch): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x), graph[GRAPH_BATCH_HANDLE]));
  }
}

export class GlobalGraphPool {
  readonly #inner: NativeGraphLayerHandle;
  constructor(op?: "sum" | "mean" | "max") {
    this.#inner = new native.NativeGlobalGraphPool(op ?? null);
  }
  forward(nodeFeatures: Tensor, graph: GraphBatch): Tensor {
    return wrapNativeTensor(
      this.#inner.forward(unwrapNativeTensor(nodeFeatures), graph[GRAPH_BATCH_HANDLE]),
    );
  }
}

export class GraphTransformerGpsBlock {
  readonly #inner: NativeGraphLayerHandle;
  constructor(
    hiddenSize: number,
    numHeads: number,
    opts?: { ffnHidden?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeGraphTransformerGpsBlock(
      hiddenSize,
      numHeads,
      opts?.ffnHidden ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor, graph: GraphBatch): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x), graph[GRAPH_BATCH_HANDLE]));
  }
}

export class LifNeuron {
  readonly #inner: NativeTwoInputStepHandle;
  constructor(opts?: { beta?: number; threshold?: number; surrogateAlpha?: number }) {
    this.#inner = new native.NativeLifNeuron(
      opts?.beta ?? null,
      opts?.threshold ?? null,
      opts?.surrogateAlpha ?? null,
    );
  }
  step(x: Tensor, vPrev: Tensor): { spikes: Tensor; vNext: Tensor } {
    const [sp, vn] = this.#inner.step(unwrapNativeTensor(x), unwrapNativeTensor(vPrev));
    if (!sp || !vn) throw new Error("expected 2 tensors from LifNeuron.step");
    return { spikes: wrapNativeTensor(sp), vNext: wrapNativeTensor(vn) };
  }
}

export class PlifNeuron {
  readonly #inner: NativePlifNeuronHandle;
  constructor(
    numNeurons: number,
    opts?: {
      initBeta?: number;
      threshold?: number;
      surrogate?: "fast_sigmoid" | "atan" | "superspike" | "triangular";
      surrogateAlpha?: number;
      resetMode?: "soft" | "hard";
    },
  ) {
    this.#inner = new native.NativePlifNeuron(
      numNeurons,
      opts?.initBeta ?? null,
      opts?.threshold ?? null,
      opts?.surrogate ?? null,
      opts?.surrogateAlpha ?? null,
      opts?.resetMode ?? null,
    ) as NativePlifNeuronHandle;
  }
  step(x: Tensor, vPrev: Tensor): { spikes: Tensor; vNext: Tensor } {
    const [sp, vn] = this.#inner.step(unwrapNativeTensor(x), unwrapNativeTensor(vPrev));
    if (!sp || !vn) throw new Error("expected 2 tensors from PlifNeuron.step");
    return { spikes: wrapNativeTensor(sp), vNext: wrapNativeTensor(vn) };
  }
  effectiveBetas(): Float32Array {
    return this.#inner.effectiveBetas();
  }
  forwardSequence(inputs: readonly Tensor[]): { spikes: Tensor[]; finalV: Tensor } {
    const res = this.#inner.forwardSequence(inputs.map(unwrapNativeTensor));
    return {
      spikes: res.spikes().map(wrapNativeTensor),
      finalV: wrapNativeTensor(res.finalV()),
    };
  }
}

export class AlifNeuron {
  readonly #inner: NativeThreeInputStepHandle;
  constructor(opts?: {
    betaMem?: number;
    rhoAdapt?: number;
    baseThreshold?: number;
    betaAdapt?: number;
    resetMode?: "soft" | "hard";
  }) {
    this.#inner = new native.NativeAlifNeuron(
      opts?.betaMem ?? null,
      opts?.rhoAdapt ?? null,
      opts?.baseThreshold ?? null,
      opts?.betaAdapt ?? null,
      opts?.resetMode ?? null,
    );
  }
  step(
    x: Tensor,
    vPrev: Tensor,
    aPrev: Tensor,
  ): { spikes: Tensor; vNext: Tensor; aNext: Tensor; threshold: Tensor } {
    const [s, vn, an, th] = this.#inner.step(
      unwrapNativeTensor(x),
      unwrapNativeTensor(vPrev),
      unwrapNativeTensor(aPrev),
    );
    if (!s || !vn || !an || !th) throw new Error("expected 4 tensors from AlifNeuron.step");
    return {
      spikes: wrapNativeTensor(s),
      vNext: wrapNativeTensor(vn),
      aNext: wrapNativeTensor(an),
      threshold: wrapNativeTensor(th),
    };
  }
}

export class AelifNeuron {
  readonly #inner: NativeThreeInputStepHandle;
  constructor(
    numNeurons: number,
    opts?: {
      preset?: "adapting" | "bursting" | "tonic";
      surrogate?: "fast_sigmoid" | "atan" | "superspike" | "triangular";
      surrogateAlpha?: number;
    },
  ) {
    this.#inner = new native.NativeAelifNeuron(
      numNeurons,
      opts?.preset ?? null,
      opts?.surrogate ?? null,
      opts?.surrogateAlpha ?? null,
    );
  }
  step(
    current: Tensor,
    vPrev: Tensor,
    wPrev: Tensor,
  ): { spikes: Tensor; vNext: Tensor; wNext: Tensor; vPre: Tensor } {
    const [s, vn, wn, vp] = this.#inner.step(
      unwrapNativeTensor(current),
      unwrapNativeTensor(vPrev),
      unwrapNativeTensor(wPrev),
    );
    if (!s || !vn || !wn || !vp) throw new Error("expected 4 tensors from AelifNeuron.step");
    return {
      spikes: wrapNativeTensor(s),
      vNext: wrapNativeTensor(vn),
      wNext: wrapNativeTensor(wn),
      vPre: wrapNativeTensor(vp),
    };
  }
}

export class AelifSpikingBlock {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    hiddenDim: number,
    opts?: {
      timeSteps?: number;
      preset?: "adapting" | "bursting" | "tonic";
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeAelifSpikingBlock(
      hiddenDim,
      opts?.timeSteps ?? null,
      opts?.preset ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class IzhikevichNeuron {
  readonly #inner: NativeIzhikevichNeuronHandle;
  private constructor(h: NativeIzhikevichNeuronHandle) {
    this.#inner = h;
  }
  static regularSpiking(): IzhikevichNeuron {
    return new IzhikevichNeuron(native.NativeIzhikevichNeuron.regularSpiking());
  }
  static fastSpiking(): IzhikevichNeuron {
    return new IzhikevichNeuron(native.NativeIzhikevichNeuron.fastSpiking());
  }
  static chattering(): IzhikevichNeuron {
    return new IzhikevichNeuron(native.NativeIzhikevichNeuron.chattering());
  }
  initState(n: number): IzhikevichInitState {
    return this.#inner.initState(n);
  }
  step(
    iExt: Float32Array | readonly number[],
    v: Float32Array | readonly number[],
    u: Float32Array | readonly number[],
  ): IzhikevichStepResult {
    return this.#inner.step(toF32(iExt), toF32(v), toF32(u));
  }
}

export class SpikformerBlock {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    hiddenSize: number,
    numHeads: number,
    opts?: {
      ffnHidden?: number;
      numTimesteps?: number;
      beta?: number;
      threshold?: number;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeSpikformerBlock(
      hiddenSize,
      numHeads,
      opts?.ffnHidden ?? null,
      opts?.numTimesteps ?? null,
      opts?.beta ?? null,
      opts?.threshold ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class BitPackedSpikeLinear {
  readonly #inner: NativeBitPackedSpikeLinearHandle;
  constructor(
    inFeatures: number,
    outFeatures: number,
    opts?: { bias?: boolean; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeBitPackedSpikeLinear(
      inFeatures,
      outFeatures,
      opts?.bias ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    ) as NativeBitPackedSpikeLinearHandle;
  }
  forward(spikes: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(spikes)));
  }
  forwardEvents(spikes: Tensor): { output: Tensor; activeEvents: number; density: number } {
    const res = this.#inner.forwardEvents(unwrapNativeTensor(spikes));
    return {
      output: wrapNativeTensor(res.output()),
      activeEvents: res.activeEvents,
      density: res.density,
    };
  }
}

export class EpropLinear {
  readonly #inner: NativeEpropLinearHandle;
  constructor(
    inFeatures: number,
    outFeatures: number,
    opts?: { betaMem?: number; threshold?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeEpropLinear(
      inFeatures,
      outFeatures,
      opts?.betaMem ?? null,
      opts?.threshold ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  stepAndAccumulate(
    xPre: Float32Array | readonly number[],
    learningSignal?: Float32Array | readonly number[],
  ): Float32Array {
    return this.#inner.stepAndAccumulate(
      toF32(xPre),
      learningSignal ? toF32(learningSignal) : null,
    );
  }
}

export class StdpSynapse {
  readonly #inner: NativeStdpSynapseHandle;
  constructor(
    inFeatures: number,
    outFeatures: number,
    opts?: {
      initWeight?: number;
      decayPre?: number;
      decayPost?: number;
      aPlus?: number;
      aMinus?: number;
    },
  ) {
    this.#inner = new native.NativeStdpSynapse(
      inFeatures,
      outFeatures,
      opts?.initWeight ?? null,
      opts?.decayPre ?? null,
      opts?.decayPost ?? null,
      opts?.aPlus ?? null,
      opts?.aMinus ?? null,
    );
  }
  update(sPre: Float32Array | readonly number[], sPost: Float32Array | readonly number[]): void {
    this.#inner.update(toF32(sPre), toF32(sPost));
  }
  weight(): Float32Array {
    return this.#inner.weight();
  }
}

export class ActionConditionedDynamics {
  readonly #inner: NativeActionConditionedDynamicsHandle;
  constructor(
    dLatent: number,
    dAction: number,
    dCond: number,
    nHeads: number,
    opts?: { dFf?: number; withRewardHead?: boolean; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeActionConditionedDynamics(
      dLatent,
      dAction,
      dCond,
      nHeads,
      opts?.dFf ?? null,
      opts?.withRewardHead ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  stepDynamics(latent: Tensor, action: Tensor): { nextLatent: Tensor; reward: Tensor | null } {
    const out = this.#inner.stepDynamics(unwrapNativeTensor(latent), unwrapNativeTensor(action));
    const [nz, r] = out;
    if (!nz) throw new Error("expected nextLatent from stepDynamics");
    return { nextLatent: wrapNativeTensor(nz), reward: r ? wrapNativeTensor(r) : null };
  }
}

export class ContinuousActionHead {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    dCond: number,
    dHidden: number,
    horizon: number,
    actionDim: number,
    opts?: { mode?: "direct" | "flow"; limit?: number; maxDelta?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeContinuousActionHead(
      dCond,
      dHidden,
      horizon,
      actionDim,
      opts?.mode ?? null,
      opts?.limit ?? null,
      opts?.maxDelta ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(cond: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(cond)));
  }
}

export class TensorDataset {
  readonly [TENSOR_DATASET_HANDLE]: NativeTensorDatasetHandle;
  constructor(
    features: Float32Array | readonly number[],
    targets: Float32Array | readonly number[],
    featDim: number,
    tgtDim: number,
  ) {
    this[TENSOR_DATASET_HANDLE] = new native.NativeTensorDataset(
      toF32(features),
      toF32(targets),
      featDim,
      tgtDim,
    );
  }
  get len(): number {
    return this[TENSOR_DATASET_HANDLE].len;
  }
  get isEmpty(): boolean {
    return this[TENSOR_DATASET_HANDLE].isEmpty;
  }
  get(index: number): DatasetSample {
    return this[TENSOR_DATASET_HANDLE].get(index);
  }
}

export class DataLoader {
  readonly #inner: NativeDataLoaderHandle;
  constructor(
    dataset: TensorDataset,
    batchSize: number,
    opts?: {
      sampler?: "sequential" | "random" | "weighted";
      seed?: bigint | number;
      weights?: readonly number[];
      numSamples?: number;
      dropLast?: boolean;
      prefetchFactor?: number;
    },
  ) {
    this.#inner = new native.NativeDataLoader(
      dataset[TENSOR_DATASET_HANDLE],
      batchSize,
      opts?.sampler ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
      opts?.weights ? [...opts.weights] : null,
      opts?.numSamples ?? null,
      opts?.dropLast ?? null,
      opts?.prefetchFactor ?? null,
    );
  }
  collectEpoch(opts?: { epoch?: number; startBatchIdx?: number }): DataLoaderBatchInfo[] {
    return this.#inner.collectEpoch(opts?.epoch ?? null, opts?.startBatchIdx ?? null);
  }
}

export function dloopStageConfidence(
  probs: readonly number[] | Float32Array,
  metric: DLoopConfidenceMetricName = "sum_log_prob",
): number {
  return native.nnDloopStageConfidence(Array.from(probs), metric);
}

// ============================================================================
// Looped Diffusion & Real-Time Chunking (RTC) Robotics Stitching
// ============================================================================

export function rtcBlendPrefixInpaint(
  prevChunk: Float32Array | readonly number[],
  proposedChunk: Float32Array | readonly number[],
  horizon: number,
  actionDim: number,
  committedPrefixLen: number,
  delaySteps: number,
  softMaskDecay = 3.0,
): Float32Array {
  return native.nnRtcBlendPrefixInpaint(
    toF32(prevChunk),
    toF32(proposedChunk),
    horizon,
    actionDim,
    committedPrefixLen,
    delaySteps,
    softMaskDecay,
  );
}

export function latentCycleShiftFrames(
  videoLatent: Tensor,
  shiftOffset: number,
  inverse = false,
): Tensor {
  return wrapNativeTensor(
    native.nnLatentCycleShiftFrames(unwrapNativeTensor(videoLatent), shiftOffset, inverse),
  );
}
