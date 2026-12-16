import {
  native,
  type ModelCardInfo,
  type NativeActionSafetyBoundsHandle,
  type NativeAdapterBankHandle,
  type NativeAdapterLayerWeightsHandle,
  type NativeArchitectureRegistryHandle,
  type NativeBoundModelRuntimeHandle,
  type NativeBuiltArchitectureHandle,
  type NativeHfConfigHandle,
  type NativeModelStateContainerHandle,
  type NativeParamTransformHandle,
  type NativePathGlobMatcherHandle,
  type NativePrecisionMapManagerHandle,
  type NativeTokenizerHandle,
  type NativeWeightBankHandle,
  type PrecisionPathInfo,
  type PrecisionScopeInfo,
} from "./native.js";
import type {
  ModelArchitectureCatalog,
  ModelArchitectureTopologyInfo,
  ModelBpeMergePair,
  ModelGraphBuildSummary,
  ModelRecipeSpecInfo,
  ModelUnigramPiece,
  ModelWeightSourceInfo,
  NativeByteLevelBpeTokenizerHandle,
  NativeEncoderProjectorBridgeHandle,
  NativeKvCachePrecisionSpecHandle,
  NativeModalityCodecRegistryHandle,
  NativeModalityPayloadHandle,
  NativeModalitySpanHeaderHandle,
  NativeModelGraphBuilderHandle,
  NativeQatStePolicyHandle,
  NativeShardedWeightManifestHandle,
  NativeTokenizerRegistryHandle,
  NativeUnigramTokenizerHandle,
  NativeWeightKeyMapperHandle,
  NativeWordPieceTokenizerHandle,
} from "./native_wave_c.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export type {
  ModelArchitectureCatalog,
  ModelArchitectureTopologyInfo,
  ModelBpeMergePair,
  ModelCardInfo,
  ModelGraphBuildSummary,
  ModelRecipeSpecInfo,
  ModelUnigramPiece,
  ModelWeightSourceInfo,
  PrecisionPathInfo,
  PrecisionScopeInfo,
};

const HF_CFG_HANDLE = Symbol("synop.model.hfCfg");
const WEIGHT_BANK_HANDLE = Symbol("synop.model.weightBank");
const ADAPTER_BANK_HANDLE = Symbol("synop.model.adapterBank");
const BOUND_RUNTIME_HANDLE = Symbol("synop.model.boundRuntime");
const STATE_CONTAINER_HANDLE = Symbol("synop.model.stateContainer");
const BUILT_ARCH_HANDLE = Symbol("synop.model.builtArch");
const ADAPTER_LAYER_WEIGHTS_HANDLE = Symbol("synop.model.adapterLayerWeights");

function toF32(v: Float32Array | readonly number[]): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

function toBuf(v: Buffer | Uint8Array): Buffer {
  return Buffer.isBuffer(v) ? v : Buffer.from(v);
}

export class HfConfig {
  readonly [HF_CFG_HANDLE]: NativeHfConfigHandle;
  private constructor(h: NativeHfConfigHandle) {
    this[HF_CFG_HANDLE] = h;
  }
  static fromJsonStr(json: string): HfConfig {
    return new HfConfig(native.NativeHfConfig.fromJsonStr(json));
  }
  get modelType(): string {
    return this[HF_CFG_HANDLE].modelType;
  }
  get architectures(): string[] {
    return this[HF_CFG_HANDLE].architectures;
  }
  get vocabSize(): number {
    return this[HF_CFG_HANDLE].vocabSize;
  }
  get hiddenSize(): number {
    return this[HF_CFG_HANDLE].hiddenSize;
  }
  get intermediateSize(): number {
    return this[HF_CFG_HANDLE].intermediateSize;
  }
  get numHiddenLayers(): number {
    return this[HF_CFG_HANDLE].numHiddenLayers;
  }
  get numAttentionHeads(): number {
    return this[HF_CFG_HANDLE].numAttentionHeads;
  }
  get numKeyValueHeads(): number {
    return this[HF_CFG_HANDLE].numKeyValueHeads;
  }
  get ropeTheta(): number {
    return this[HF_CFG_HANDLE].ropeTheta;
  }
  get rmsNormEps(): number {
    return this[HF_CFG_HANDLE].rmsNormEps;
  }
}

export class WeightBank {
  readonly [WEIGHT_BANK_HANDLE]: NativeWeightBankHandle;
  /** @internal */
  static _fromNative(h: NativeWeightBankHandle): WeightBank {
    return new WeightBank(h);
  }
  private constructor(h: NativeWeightBankHandle) {
    this[WEIGHT_BANK_HANDLE] = h;
  }
  get epoch(): bigint {
    return this[WEIGHT_BANK_HANDLE].epoch;
  }
  get totalPhysicalBytes(): bigint {
    return this[WEIGHT_BANK_HANDLE].totalPhysicalBytes;
  }
  verifyComplete(): boolean {
    return this[WEIGHT_BANK_HANDLE].verifyComplete();
  }
}

export class AdapterBank {
  readonly [ADAPTER_BANK_HANDLE]: NativeAdapterBankHandle;
  /** @internal */
  static _fromNative(h: NativeAdapterBankHandle): AdapterBank {
    return new AdapterBank(h);
  }
  private constructor(h: NativeAdapterBankHandle) {
    this[ADAPTER_BANK_HANDLE] = h;
  }
  get adapterCount(): number {
    return this[ADAPTER_BANK_HANDLE].adapterCount;
  }
  registerAdapter(
    adapterId: number,
    name: string,
    role: string,
    layers: readonly AdapterLayerWeights[],
    kind?: "lora" | "dora" | "steering" | string,
  ): bigint {
    return this[ADAPTER_BANK_HANDLE].registerAdapter(
      adapterId,
      name,
      role,
      layers.map((l) => l[ADAPTER_LAYER_WEIGHTS_HANDLE]),
      kind ?? null,
    );
  }
  swapActiveAdapter(adapterId?: number | null): bigint {
    return this[ADAPTER_BANK_HANDLE].swapActiveAdapter(adapterId ?? null);
  }
  unloadAdapter(adapterId: number): bigint {
    return this[ADAPTER_BANK_HANDLE].unloadAdapter(adapterId);
  }
}

export class BoundModelRuntime {
  readonly [BOUND_RUNTIME_HANDLE]: NativeBoundModelRuntimeHandle;
  /** @internal */
  static _fromNative(h: NativeBoundModelRuntimeHandle): BoundModelRuntime {
    return new BoundModelRuntime(h);
  }
  private constructor(h: NativeBoundModelRuntimeHandle) {
    this[BOUND_RUNTIME_HANDLE] = h;
  }
  get modelId(): string {
    return this[BOUND_RUNTIME_HANDLE].modelId;
  }
  get adapterCount(): number {
    return this[BOUND_RUNTIME_HANDLE].adapterCount;
  }
}

export class PrecisionMapManager {
  readonly #inner: NativePrecisionMapManagerHandle;
  /** @internal */
  static _fromNative(h: NativePrecisionMapManagerHandle): PrecisionMapManager {
    return new PrecisionMapManager(h);
  }
  private constructor(h: NativePrecisionMapManagerHandle) {
    this.#inner = h;
  }
  get guardEpoch(): bigint {
    return this.#inner.guardEpoch;
  }
  resolvePath(pathIndex: number, role = "backbone"): PrecisionPathInfo {
    return this.#inner.resolvePath(pathIndex, role);
  }
}

export class ModelStateContainer {
  readonly [STATE_CONTAINER_HANDLE]: NativeModelStateContainerHandle;
  /** @internal */
  static _fromNative(h: NativeModelStateContainerHandle): ModelStateContainer {
    return new ModelStateContainer(h);
  }
  private constructor(h: NativeModelStateContainerHandle) {
    this[STATE_CONTAINER_HANDLE] = h;
  }
  get slotCount(): number {
    return this[STATE_CONTAINER_HANDLE].slotCount;
  }
  get epoch(): bigint {
    return this[STATE_CONTAINER_HANDLE].epoch;
  }
  get generation(): bigint {
    return this[STATE_CONTAINER_HANDLE].generation;
  }
  advanceEpoch(expectedEpoch: bigint | number): bigint {
    return this[STATE_CONTAINER_HANDLE].advanceEpoch(BigInt(expectedEpoch));
  }
  insertSpiking(role: string, slotId: number, membranePotential: Tensor): void {
    this[STATE_CONTAINER_HANDLE].insertSpiking(role, slotId, unwrapNativeTensor(membranePotential));
  }
  insertWorldLatent(
    role: string,
    slotId: number,
    latentZ: Tensor,
    worldStep: bigint | number = 0n,
  ): void {
    this[STATE_CONTAINER_HANDLE].insertWorldLatent(
      role,
      slotId,
      unwrapNativeTensor(latentZ),
      BigInt(worldStep),
    );
  }
  insertControlWindow(
    role: string,
    slotId: number,
    obsWindow: Tensor,
    actionChunk: Tensor,
    controlHz = 50,
    tick: bigint | number = 0n,
  ): void {
    this[STATE_CONTAINER_HANDLE].insertControlWindow(
      role,
      slotId,
      unwrapNativeTensor(obsWindow),
      unwrapNativeTensor(actionChunk),
      controlHz,
      BigInt(tick),
    );
  }
  insertDenoisingTrajectory(
    role: string,
    slotId: number,
    noisyLatent: Tensor,
    totalSteps = 10,
  ): void {
    this[STATE_CONTAINER_HANDLE].insertDenoisingTrajectory(
      role,
      slotId,
      unwrapNativeTensor(noisyLatent),
      totalSteps,
    );
  }
  insertDiscreteDiffusion(
    role: string,
    slotId: number,
    promptTokens: readonly number[],
    opts?: { genLen?: number; maskTokenId?: number; totalSteps?: number },
  ): number {
    return this[STATE_CONTAINER_HANDLE].insertDiscreteDiffusion(
      role,
      slotId,
      [...promptTokens],
      opts?.genLen ?? null,
      opts?.maskTokenId ?? null,
      opts?.totalSteps ?? null,
    );
  }
  insertCalibrationStats(role: string, slotId: number, amaxTensor: Tensor): void {
    this[STATE_CONTAINER_HANDLE].insertCalibrationStats(
      role,
      slotId,
      unwrapNativeTensor(amaxTensor),
    );
  }
  forkBranch(deep = false): ModelStateContainer {
    return new ModelStateContainer(this[STATE_CONTAINER_HANDLE].forkBranch(deep));
  }
}

export class BuiltArchitecture {
  readonly [BUILT_ARCH_HANDLE]: NativeBuiltArchitectureHandle;
  /** @internal */
  static _fromNative(h: NativeBuiltArchitectureHandle): BuiltArchitecture {
    return new BuiltArchitecture(h);
  }
  private constructor(h: NativeBuiltArchitectureHandle) {
    this[BUILT_ARCH_HANDLE] = h;
  }
  get familyName(): string {
    return this[BUILT_ARCH_HANDLE].familyName;
  }
  get modelType(): string {
    return this[BUILT_ARCH_HANDLE].modelType;
  }
  get paramCount(): number {
    return this[BUILT_ARCH_HANDLE].paramCount;
  }
  get subnetCount(): number {
    return this[BUILT_ARCH_HANDLE].subnetCount;
  }
  mapHfKey(hfKey: string): string | null {
    return this[BUILT_ARCH_HANDLE].mapHfKey(hfKey);
  }
  paramPaths(): string[] {
    return this[BUILT_ARCH_HANDLE].paramPaths();
  }
  forward(x: Tensor, entryRole = "backbone"): Tensor {
    return wrapNativeTensor(this[BUILT_ARCH_HANDLE].forward(unwrapNativeTensor(x), entryRole));
  }
  precisionManager(preset = "mixed_bf16"): PrecisionMapManager {
    return PrecisionMapManager._fromNative(this[BUILT_ARCH_HANDLE].precisionManager(preset));
  }
  card(): ModelCardInfo {
    return this[BUILT_ARCH_HANDLE].card();
  }
  createWeightBank(): WeightBank {
    return WeightBank._fromNative(this[BUILT_ARCH_HANDLE].createWeightBank());
  }
  createAdapterBank(weightBank: WeightBank, maxResident = 64): AdapterBank {
    return AdapterBank._fromNative(
      this[BUILT_ARCH_HANDLE].createAdapterBank(weightBank[WEIGHT_BANK_HANDLE], maxResident),
    );
  }
  createBoundRuntime(adapterBank: AdapterBank): BoundModelRuntime {
    return BoundModelRuntime._fromNative(
      this[BUILT_ARCH_HANDLE].createBoundRuntime(adapterBank[ADAPTER_BANK_HANDLE]),
    );
  }
  stateContainer(): ModelStateContainer {
    return ModelStateContainer._fromNative(this[BUILT_ARCH_HANDLE].stateContainer());
  }
}

export class ArchitectureRegistry {
  readonly #inner: NativeArchitectureRegistryHandle;
  private constructor(h: NativeArchitectureRegistryHandle) {
    this.#inner = h;
  }
  static withBuiltins(): ArchitectureRegistry {
    return new ArchitectureRegistry(native.NativeArchitectureRegistry.withBuiltins());
  }
  get recipeCount(): number {
    return this.#inner.recipeCount;
  }
  supportsModelType(modelType: string): boolean {
    return this.#inner.supportsModelType(modelType);
  }
  buildFromJson(configJson: string, seed?: bigint | number): BuiltArchitecture {
    return BuiltArchitecture._fromNative(
      this.#inner.buildFromJson(configJson, seed === undefined ? null : BigInt(seed)),
    );
  }
  buildFromConfig(cfg: HfConfig, seed?: bigint | number): BuiltArchitecture {
    return BuiltArchitecture._fromNative(
      this.#inner.buildFromConfig(cfg[HF_CFG_HANDLE], seed === undefined ? null : BigInt(seed)),
    );
  }
}

export class Tokenizer {
  readonly #inner: NativeTokenizerHandle;
  /** @internal */
  static _fromNative(h: NativeTokenizerHandle): Tokenizer {
    return new Tokenizer(h);
  }
  private constructor(h: NativeTokenizerHandle) {
    this.#inner = h;
  }
  static fromHfTokenizerJson(jsonStr: string): Tokenizer {
    return new Tokenizer(native.NativeTokenizer.fromHfTokenizerJson(jsonStr));
  }
  get algorithmName(): string {
    return this.#inner.algorithmName;
  }
  get vocabSize(): number {
    return this.#inner.vocabSize;
  }
  tokenToId(token: string): number | null {
    return this.#inner.tokenToId(token);
  }
  idToToken(id: number): string | null {
    return this.#inner.idToToken(id);
  }
  isSpecialToken(id: number): boolean {
    return this.#inner.isSpecialToken(id);
  }
  encode(text: string, addSpecialTokens = true): number[] {
    return this.#inner.encode(text, addSpecialTokens);
  }
  decode(ids: readonly number[], skipSpecialTokens = true): string {
    return this.#inner.decode([...ids], skipSpecialTokens);
  }
}

export function modalityRequiresFp32Coords(kind: string): boolean {
  return native.modelModalityRequiresFp32Coords(kind);
}

export function modalityHash(
  kind: string,
  codecId: number,
  shape: readonly number[],
  dtypeName: string,
  rawBytes: Buffer | Uint8Array,
): Buffer {
  return native.modelModalityHash(kind, codecId, [...shape], dtypeName, toBuf(rawBytes));
}

export function blake2b256(
  data: Buffer | Uint8Array,
  personalization?: Buffer | Uint8Array,
): Buffer {
  const pers = personalization === undefined ? null : toBuf(personalization);
  return native.modelBlake2B256(toBuf(data), pers);
}

export function precisionScopeFromDtype(forwardDtype: string): PrecisionScopeInfo {
  return native.modelPrecisionScopeFromDtype(forwardDtype);
}

export function allQuantRecipePresets(): string[] {
  return native.modelAllQuantRecipePresets();
}

export class ActionSafetyBounds {
  readonly #inner: NativeActionSafetyBoundsHandle;
  constructor(
    lower: Float32Array | readonly number[],
    upper: Float32Array | readonly number[],
    maxAbsDelta?: number,
  ) {
    this.#inner = new native.NativeActionSafetyBounds(
      toF32(lower),
      toF32(upper),
      maxAbsDelta ?? null,
    );
  }
  clampActionChunk(chunk: Tensor, prevAction?: Float32Array | readonly number[]): Tensor {
    return wrapNativeTensor(
      this.#inner.clampActionChunk(
        unwrapNativeTensor(chunk),
        prevAction ? toF32(prevAction) : null,
      ),
    );
  }
}

export class AdapterLayerWeights {
  readonly [ADAPTER_LAYER_WEIGHTS_HANDLE]: NativeAdapterLayerWeightsHandle;
  private constructor(h: NativeAdapterLayerWeightsHandle) {
    this[ADAPTER_LAYER_WEIGHTS_HANDLE] = h;
  }
  static lora(
    pathIndex: number,
    loraA: Tensor,
    loraB: Tensor,
    rank: number,
    alpha = 16.0,
  ): AdapterLayerWeights {
    return new AdapterLayerWeights(
      native.NativeAdapterLayerWeights.lora(
        pathIndex,
        unwrapNativeTensor(loraA),
        unwrapNativeTensor(loraB),
        rank,
        alpha,
      ),
    );
  }
  static steering(pathIndex: number, vector: Tensor, alpha = 1.0): AdapterLayerWeights {
    return new AdapterLayerWeights(
      native.NativeAdapterLayerWeights.steering(pathIndex, unwrapNativeTensor(vector), alpha),
    );
  }
  apply(baseWeight: Tensor): Tensor {
    return wrapNativeTensor(
      this[ADAPTER_LAYER_WEIGHTS_HANDLE].apply(unwrapNativeTensor(baseWeight)),
    );
  }
}

export class PathGlobMatcher {
  readonly #inner: NativePathGlobMatcherHandle;
  constructor(pattern: string) {
    this.#inner = new native.NativePathGlobMatcher(pattern);
  }
  get pattern(): string {
    return this.#inner.pattern;
  }
  matches(path: string): boolean {
    return this.#inner.matches(path);
  }
}

export class ParamTransform {
  readonly #inner: NativeParamTransformHandle;
  private constructor(h: NativeParamTransformHandle) {
    this.#inner = h;
  }
  static weightNorm(magnitudeG: Tensor, dim = 0, eps = 1e-12): ParamTransform {
    return new ParamTransform(
      native.NativeParamTransform.weightNorm(unwrapNativeTensor(magnitudeG), dim, eps),
    );
  }
  static spectralNorm(uVec: Tensor, powerIterations = 1, eps = 1e-12): ParamTransform {
    return new ParamTransform(
      native.NativeParamTransform.spectralNorm(unwrapNativeTensor(uVec), powerIterations, eps),
    );
  }
  static semiStructured2To4(mask24: Tensor, innerAxis = 1): ParamTransform {
    return new ParamTransform(
      native.NativeParamTransform.semiStructured2To4(unwrapNativeTensor(mask24), innerAxis),
    );
  }
  static scaleShift(scale: Tensor, shift?: Tensor, axis = 0): ParamTransform {
    return new ParamTransform(
      native.NativeParamTransform.scaleShift(
        unwrapNativeTensor(scale),
        shift ? unwrapNativeTensor(shift) : null,
        axis,
      ),
    );
  }
  apply(weight: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.apply(unwrapNativeTensor(weight)));
  }
}

// ============================================================================
// Pure-Rust Tokenizers (ByteLevelBPE, WordPiece, Unigram, TokenizerRegistry)
// ============================================================================

export function gpt2ByteToUnicode(): string[] {
  return native.modelGpt2ByteToUnicode();
}

export class ByteLevelBpeTokenizer {
  readonly #inner: NativeByteLevelBpeTokenizerHandle;
  constructor(
    vocab: Record<string, number>,
    opts?: { merges?: readonly ModelBpeMergePair[]; specialTokens?: readonly number[] },
  ) {
    this.#inner = new native.NativeByteLevelBpeTokenizer(
      vocab,
      opts?.merges ? [...opts.merges] : null,
      opts?.specialTokens ? [...opts.specialTokens] : null,
    );
  }
  get vocabSize(): number {
    return this.#inner.vocabSize;
  }
  encode(text: string, addSpecialTokens = false): number[] {
    return this.#inner.encode(text, addSpecialTokens);
  }
  decode(ids: readonly number[], skipSpecialTokens = true): string {
    return this.#inner.decode([...ids], skipSpecialTokens);
  }
}

export class WordPieceTokenizer {
  readonly #inner: NativeWordPieceTokenizerHandle;
  constructor(
    vocab: Record<string, number>,
    opts?: {
      continuingPrefix?: string;
      specialTokens?: readonly number[];
      lowercase?: boolean;
    },
  ) {
    this.#inner = new native.NativeWordPieceTokenizer(
      vocab,
      opts?.continuingPrefix ?? null,
      opts?.specialTokens ? [...opts.specialTokens] : null,
      opts?.lowercase ?? null,
    );
  }
  get vocabSize(): number {
    return this.#inner.vocabSize;
  }
  encode(text: string, addSpecialTokens = false): number[] {
    return this.#inner.encode(text, addSpecialTokens);
  }
  decode(ids: readonly number[], skipSpecialTokens = true): string {
    return this.#inner.decode([...ids], skipSpecialTokens);
  }
}

export class UnigramTokenizer {
  readonly #inner: NativeUnigramTokenizerHandle;
  constructor(
    pieces: readonly ModelUnigramPiece[],
    opts?: { specialTokens?: readonly number[]; addDummyPrefix?: boolean },
  ) {
    this.#inner = new native.NativeUnigramTokenizer(
      [...pieces],
      opts?.specialTokens ? [...opts.specialTokens] : null,
      opts?.addDummyPrefix ?? null,
    );
  }
  get vocabSize(): number {
    return this.#inner.vocabSize;
  }
  encode(text: string, addSpecialTokens = false): number[] {
    return this.#inner.encode(text, addSpecialTokens);
  }
  decode(ids: readonly number[], skipSpecialTokens = true): string {
    return this.#inner.decode([...ids], skipSpecialTokens);
  }
}

export class TokenizerRegistry {
  readonly #inner: NativeTokenizerRegistryHandle;
  constructor() {
    this.#inner = new native.NativeTokenizerRegistry();
  }
  loadHfTokenizerJson(jsonStr: string): Tokenizer {
    return Tokenizer._fromNative(this.#inner.loadHfTokenizerJson(jsonStr));
  }
}

// ============================================================================
// Weight Key Mapper, Sharded Manifest, QAT STE Policy & Modality Codecs
// ============================================================================

export class WeightKeyMapper {
  readonly #inner: NativeWeightKeyMapperHandle;
  constructor() {
    this.#inner = new native.NativeWeightKeyMapper();
  }
  addExact(hfKey: string, synopKey: string): void {
    this.#inner.addExact(hfKey, synopKey);
  }
  addPrefix(hfPrefix: string, synopPrefix: string): void {
    this.#inner.addPrefix(hfPrefix, synopPrefix);
  }
  get ruleCount(): number {
    return this.#inner.ruleCount;
  }
  mapHfToSynop(hfKey: string): string | null {
    return this.#inner.mapHfToSynop(hfKey);
  }
  mapSynopToHf(synopKey: string): string | null {
    return this.#inner.mapSynopToHf(synopKey);
  }
  remapHfKeys(hfKeys: readonly string[]): Record<string, string> {
    return this.#inner.remapHfKeys([...hfKeys]);
  }
}

export class ShardedWeightManifest {
  readonly #inner: NativeShardedWeightManifestHandle;
  constructor(
    formatFamily: string,
    shardPaths: readonly string[],
    shardByteSizes: readonly (bigint | number)[],
    shardDigests: readonly (Buffer | Uint8Array)[],
  ) {
    this.#inner = new native.NativeShardedWeightManifest(
      formatFamily,
      [...shardPaths],
      shardByteSizes.map((s) => BigInt(s)),
      shardDigests.map(toBuf),
    );
  }
  get shardCount(): number {
    return this.#inner.shardCount;
  }
  get manifestFingerprint(): bigint {
    return this.#inner.manifestFingerprint;
  }
}

export class QatStePolicy {
  readonly #inner: NativeQatStePolicyHandle;
  constructor(opts?: {
    dualAxis?: boolean;
    stochasticBwdRounding?: boolean;
    clampGradOutsideRange?: boolean;
  }) {
    this.#inner = new native.NativeQatStePolicy(
      opts?.dualAxis ?? null,
      opts?.stochasticBwdRounding ?? null,
      opts?.clampGradOutsideRange ?? null,
    );
  }
  get isDualAxis(): boolean {
    return this.#inner.isDualAxis;
  }
  get stochasticBwdRounding(): boolean {
    return this.#inner.stochasticBwdRounding;
  }
  get clampGradOutsideRange(): boolean {
    return this.#inner.clampGradOutsideRange;
  }
}

export class ModalityPayload {
  readonly #inner: NativeModalityPayloadHandle;
  constructor(kind: string, primary: Tensor) {
    this.#inner = new native.NativeModalityPayload(kind, unwrapNativeTensor(primary));
  }
  validate(): boolean {
    return this.#inner.validate();
  }
  get kind(): string {
    return this.#inner.kind;
  }
}

export class ModalityCodecRegistry {
  readonly #inner: NativeModalityCodecRegistryHandle;
  constructor() {
    this.#inner = new native.NativeModalityCodecRegistry();
  }
  registerDenseF32Input(id: number, kind: string, featureDim: number): void {
    this.#inner.registerDenseF32Input(id, kind, featureDim);
  }
  hasInputCodec(kind: string): boolean {
    return this.#inner.hasInputCodec(kind);
  }
}

// ============================================================================
// Weight Source Inspection, JSON Kind, Builtin Recipes & Topology Builders
// ============================================================================

export function inspectWeightSourceBytes(
  arch: BuiltArchitecture,
  format: "safetensors" | "gguf" | string,
  raw: Buffer | Uint8Array,
): ModelWeightSourceInfo {
  return native.modelInspectWeightSourceBytes(arch[BUILT_ARCH_HANDLE], format, toBuf(raw));
}

export function parseJsonKind(jsonStr: string): string {
  return native.modelParseJsonKind(jsonStr);
}

export function listBuiltinRecipeSpecs(): ModelRecipeSpecInfo[] {
  return native.modelListBuiltinRecipeSpecs();
}

export class ModelGraphBuilder {
  readonly #inner: NativeModelGraphBuilderHandle;
  constructor(opts?: { modelId?: string; hiddenSize?: number }) {
    this.#inner = new native.NativeModelGraphBuilder(
      opts?.modelId ?? null,
      opts?.hiddenSize ?? null,
    );
  }
  addLinearSubnet(
    role: string,
    inFeatures: number,
    outFeatures: number,
    seed?: bigint | number,
  ): void {
    this.#inner.addLinearSubnet(
      role,
      inFeatures,
      outFeatures,
      seed === undefined ? null : BigInt(seed),
    );
  }
  connectPorts(srcRole: string, srcPort: string, dstRole: string, dstPort: string): void {
    this.#inner.connectPorts(srcRole, srcPort, dstRole, dstPort);
  }
  pinFp32CoordPath(canonicalPath: string): void {
    this.#inner.pinFp32CoordPath(canonicalPath);
  }
  buildSummary(): ModelGraphBuildSummary {
    return this.#inner.buildSummary();
  }
}

export class KvCachePrecisionSpec {
  readonly #inner: NativeKvCachePrecisionSpecHandle;
  constructor(
    kDtype: string,
    vDtype: string,
    opts?: {
      scaleDtype?: string;
      descaleGranularity?: string;
      kScaling?: string;
      vScaling?: string;
      allowFp8QkGemm?: boolean;
      forceFp32SoftmaxLse?: boolean;
      quantGroupSize?: number;
    },
  ) {
    this.#inner = new native.NativeKvCachePrecisionSpec(
      kDtype,
      vDtype,
      opts?.scaleDtype ?? null,
      opts?.descaleGranularity ?? null,
      opts?.kScaling ?? null,
      opts?.vScaling ?? null,
      opts?.allowFp8QkGemm ?? null,
      opts?.forceFp32SoftmaxLse ?? null,
      opts?.quantGroupSize ?? null,
    );
  }
  validate(): boolean {
    return this.#inner.validate();
  }
  get kDtype(): string {
    return this.#inner.kDtype;
  }
  get vDtype(): string {
    return this.#inner.vDtype;
  }
  get quantGroupSize(): number {
    return this.#inner.quantGroupSize;
  }
}

export class ModalitySpanHeader {
  readonly #inner: NativeModalitySpanHeaderHandle;
  constructor(
    tokenOffset: number,
    tokenLen: number,
    opts?: { encoderRole?: string; kind?: string; flags?: number },
  ) {
    this.#inner = new native.NativeModalitySpanHeader(
      tokenOffset,
      tokenLen,
      opts?.encoderRole ?? null,
      opts?.kind ?? null,
      opts?.flags ?? null,
    );
  }
  get tokenOffset(): number {
    return this.#inner.tokenOffset;
  }
  get tokenLen(): number {
    return this.#inner.tokenLen;
  }
  get kind(): string {
    return this.#inner.kind;
  }
}

export class EncoderProjectorBridge {
  readonly #inner: NativeEncoderProjectorBridgeHandle;
  constructor(
    kind: string,
    encoderRole: string,
    targetRole: string,
    outputDim: number,
    opts?: { projectorRole?: string; requiresFp32Coords?: boolean },
  ) {
    this.#inner = new native.NativeEncoderProjectorBridge(
      kind,
      encoderRole,
      targetRole,
      outputDim,
      opts?.projectorRole ?? null,
      opts?.requiresFp32Coords ?? null,
    );
  }
  get outputDim(): number {
    return this.#inner.outputDim;
  }
  get requiresFp32Coords(): boolean {
    return this.#inner.requiresFp32Coords;
  }
  get kind(): string {
    return this.#inner.kind;
  }
}

export function inspectArchitectureTopology(
  arch: BuiltArchitecture,
): ModelArchitectureTopologyInfo {
  return native.modelInspectArchitectureTopology(arch[BUILT_ARCH_HANDLE]);
}

export function modelArchitectureCatalog(): ModelArchitectureCatalog {
  return native.modelArchitectureCatalog();
}

// ============================================================================
// Internal Handle Unwrappers (used by Layer 5 synop-serve bindings)
// ============================================================================

/** @internal */
export function unwrapNativeWeightBank(bank: WeightBank): NativeWeightBankHandle {
  return bank[WEIGHT_BANK_HANDLE];
}

/** @internal */
export function unwrapNativeAdapterBank(bank: AdapterBank): NativeAdapterBankHandle {
  return bank[ADAPTER_BANK_HANDLE];
}

/** @internal */
export function unwrapNativeBoundModelRuntime(rt: BoundModelRuntime): NativeBoundModelRuntimeHandle {
  return rt[BOUND_RUNTIME_HANDLE];
}

/** @internal */
export function unwrapNativeModelStateContainer(
  container: ModelStateContainer,
): NativeModelStateContainerHandle {
  return container[STATE_CONTAINER_HANDLE];
}
