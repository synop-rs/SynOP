import {
  native,
  type NativeCameraIntrinsicsHandle,
  type NativeGaussianSplat3DSceneHandle,
  type NativeHashGridConfigHandle,
  type NativeInstantNgpNerfModelHandle,
  type NativePointNet2SetAbstractionHandle,
} from "./native.js";
import type {
  GaussianSplatBwdFlatResult,
  NativeProjectedSplatSetHandle,
  NerfQueryPointsResult,
  NerfVolumeRenderBwdResult,
  NerfVolumeRenderFwdFlatResult,
} from "./native_wave_b.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export type {
  GaussianSplatBwdFlatResult,
  NerfQueryPointsResult,
  NerfVolumeRenderBwdResult,
  NerfVolumeRenderFwdFlatResult,
};

const CAM_HANDLE = Symbol("synop.three_d.cam");
const HASH_CFG_HANDLE = Symbol("synop.three_d.hashCfg");

function toF32(v: Float32Array | readonly number[]): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

export class CameraIntrinsics {
  readonly [CAM_HANDLE]: NativeCameraIntrinsicsHandle;
  private constructor(h: NativeCameraIntrinsicsHandle) {
    this[CAM_HANDLE] = h;
  }
  static identity(width: number, height: number, focal: number): CameraIntrinsics {
    return new CameraIntrinsics(native.NativeCameraIntrinsics.identity(width, height, focal));
  }
  get width(): number {
    return this[CAM_HANDLE].width;
  }
  get height(): number {
    return this[CAM_HANDLE].height;
  }
  get fx(): number {
    return this[CAM_HANDLE].fx;
  }
  get fy(): number {
    return this[CAM_HANDLE].fy;
  }
}

export class ProjectedSplatSet {
  readonly #inner: NativeProjectedSplatSetHandle;
  /** @internal */
  static _fromNative(h: NativeProjectedSplatSetHandle): ProjectedSplatSet {
    return new ProjectedSplatSet(h);
  }
  private constructor(h: NativeProjectedSplatSetHandle) {
    this.#inner = h;
  }
  get count(): number {
    return this.#inner.count;
  }
  get indices(): number[] {
    return this.#inner.indices;
  }
  get means2d(): Float32Array {
    return this.#inner.means2D;
  }
  get means2D(): Float32Array {
    return this.#inner.means2D;
  }
  get conics(): Float32Array {
    return this.#inner.conics;
  }
  get colors(): Float32Array {
    return this.#inner.colors;
  }
  get opacities(): Float32Array {
    return this.#inner.opacities;
  }
  get depths(): Float32Array {
    return this.#inner.depths;
  }
}

export function gaussian3dProjectSplats(
  means3d: Float32Array | readonly number[],
  logScales: Float32Array | readonly number[],
  quatsWxyz: Float32Array | readonly number[],
  shDc: Float32Array | readonly number[],
  opacityLogits: Float32Array | readonly number[],
  cam: CameraIntrinsics,
): ProjectedSplatSet {
  return ProjectedSplatSet._fromNative(
    native.threeDGaussian3DProjectSplats(
      toF32(means3d),
      toF32(logScales),
      toF32(quatsWxyz),
      toF32(shDc),
      toF32(opacityLogits),
      cam[CAM_HANDLE],
    ),
  );
}

export function gaussianSplatRasterizeFwd(
  means2d: Tensor,
  conics: Tensor,
  colors: Tensor,
  opacities: Tensor,
  height: number,
  width: number,
  bgRgb?: readonly [number, number, number],
): { image: Tensor; transmittance: Tensor } {
  const [img, tr] = native.threeDGaussianSplatRasterizeFwd(
    unwrapNativeTensor(means2d),
    unwrapNativeTensor(conics),
    unwrapNativeTensor(colors),
    unwrapNativeTensor(opacities),
    height,
    width,
    bgRgb ? [...bgRgb] : null,
  );
  if (!img || !tr) throw new Error("expected 2 tensors from gaussianSplatRasterizeFwd");
  return { image: wrapNativeTensor(img), transmittance: wrapNativeTensor(tr) };
}

export function gaussianSplatRasterizeBwd(
  dImg: Tensor,
  means2d: Tensor,
  conics: Tensor,
  colors: Tensor,
  opacities: Tensor,
  height: number,
  width: number,
  bgRgb?: readonly [number, number, number],
): { dMeans2d: Tensor; dConics: Tensor; dColors: Tensor; dOpacities: Tensor } {
  const [dm, dc, dcol, dop] = native.threeDGaussianSplatRasterizeBwd(
    unwrapNativeTensor(dImg),
    unwrapNativeTensor(means2d),
    unwrapNativeTensor(conics),
    unwrapNativeTensor(colors),
    unwrapNativeTensor(opacities),
    height,
    width,
    bgRgb ? [...bgRgb] : null,
  );
  if (!dm || !dc || !dcol || !dop) {
    throw new Error("expected 4 tensors from gaussianSplatRasterizeBwd");
  }
  return {
    dMeans2d: wrapNativeTensor(dm),
    dConics: wrapNativeTensor(dc),
    dColors: wrapNativeTensor(dcol),
    dOpacities: wrapNativeTensor(dop),
  };
}

export function gaussianSplatRasterizeBwdFlat(
  dImg: Float32Array | readonly number[],
  means2d: Float32Array | readonly number[],
  conics: Float32Array | readonly number[],
  colors: Float32Array | readonly number[],
  opacities: Float32Array | readonly number[],
  height: number,
  width: number,
  bgRgb?: readonly [number, number, number],
): GaussianSplatBwdFlatResult {
  return native.threeDGaussianSplatRasterizeBwdFlat(
    toF32(dImg),
    toF32(means2d),
    toF32(conics),
    toF32(colors),
    toF32(opacities),
    height,
    width,
    bgRgb ? [...bgRgb] : null,
  );
}

export class GaussianSplat3dScene {
  readonly #inner: NativeGaussianSplat3DSceneHandle;
  constructor(numGaussians: number, seed?: bigint | number) {
    this.#inner = new native.NativeGaussianSplat3DScene(
      numGaussians,
      seed === undefined ? null : BigInt(seed),
    );
  }
  get numGaussians(): number {
    return this.#inner.numGaussians;
  }
  renderCamera(
    cam: CameraIntrinsics,
    bgRgb?: readonly [number, number, number],
  ): {
    image: Tensor;
    transmittance: Tensor;
    projectedCount: number;
    projectedSplats: ProjectedSplatSet;
  } {
    const res = this.#inner.renderCamera(cam[CAM_HANDLE], bgRgb ? [...bgRgb] : null);
    return {
      image: wrapNativeTensor(res.image()),
      transmittance: wrapNativeTensor(res.transmittance()),
      projectedCount: res.projectedCount,
      projectedSplats: ProjectedSplatSet._fromNative(res.projectedSplats()),
    };
  }
  densifyAndPrune(
    gradNorms: Float32Array | readonly number[],
    opts?: { gradThreshold?: number; minOpacity?: number },
  ): [number, number] {
    const [added, pruned] = this.#inner.densifyAndPrune(
      toF32(gradNorms),
      opts?.gradThreshold ?? null,
      opts?.minOpacity ?? null,
    );
    return [added ?? 0, pruned ?? 0];
  }
}

export class HashGridConfig {
  readonly [HASH_CFG_HANDLE]: NativeHashGridConfigHandle;
  constructor(opts?: {
    numLevels?: number;
    tableSize?: number;
    featDim?: number;
    baseResolution?: number;
    perLevelScale?: number;
  }) {
    this[HASH_CFG_HANDLE] = new native.NativeHashGridConfig(
      opts?.numLevels ?? null,
      opts?.tableSize ?? null,
      opts?.featDim ?? null,
      opts?.baseResolution ?? null,
      opts?.perLevelScale ?? null,
    );
  }
  get numLevels(): number {
    return this[HASH_CFG_HANDLE].numLevels;
  }
  get tableSize(): number {
    return this[HASH_CFG_HANDLE].tableSize;
  }
  get featDim(): number {
    return this[HASH_CFG_HANDLE].featDim;
  }
  get outDim(): number {
    return this[HASH_CFG_HANDLE].outDim;
  }
  levelResolutions(): number[] {
    return this[HASH_CFG_HANDLE].levelResolutions();
  }
}

export function hashGridEncodeFwd(coords: Tensor, table: Tensor, cfg: HashGridConfig): Tensor {
  return wrapNativeTensor(
    native.threeDHashGridEncodeFwd(
      unwrapNativeTensor(coords),
      unwrapNativeTensor(table),
      cfg[HASH_CFG_HANDLE],
    ),
  );
}

export function hashGridEncodeBwd(coords: Tensor, dOut: Tensor, cfg: HashGridConfig): Tensor {
  return wrapNativeTensor(
    native.threeDHashGridEncodeBwd(
      unwrapNativeTensor(coords),
      unwrapNativeTensor(dOut),
      cfg[HASH_CFG_HANDLE],
    ),
  );
}

export function nerfVolumeRenderFwd(
  sigmas: Tensor,
  rgbs: Tensor,
  deltas: Tensor,
  zVals: Tensor,
  nRays: number,
  nSamples: number,
  bgRgb?: readonly [number, number, number],
): { rgb: Tensor; depth: Tensor; acc: Tensor; weights: Tensor } {
  const [rgb, depth, acc, weights] = native.threeDNerfVolumeRenderFwd(
    unwrapNativeTensor(sigmas),
    unwrapNativeTensor(rgbs),
    unwrapNativeTensor(deltas),
    unwrapNativeTensor(zVals),
    nRays,
    nSamples,
    bgRgb ? [...bgRgb] : null,
  );
  if (!rgb || !depth || !acc || !weights) {
    throw new Error("expected 4 tensors from nerfVolumeRenderFwd");
  }
  return {
    rgb: wrapNativeTensor(rgb),
    depth: wrapNativeTensor(depth),
    acc: wrapNativeTensor(acc),
    weights: wrapNativeTensor(weights),
  };
}

export function nerfVolumeRenderFwdFlat(
  sigmas: Float32Array | readonly number[],
  rgbs: Float32Array | readonly number[],
  deltas: Float32Array | readonly number[],
  zVals: Float32Array | readonly number[],
  nRays: number,
  nSamples: number,
  bgRgb?: readonly [number, number, number],
): NerfVolumeRenderFwdFlatResult {
  return native.threeDNerfVolumeRenderFwdFlat(
    toF32(sigmas),
    toF32(rgbs),
    toF32(deltas),
    toF32(zVals),
    nRays,
    nSamples,
    bgRgb ? [...bgRgb] : null,
  );
}

export function nerfVolumeRenderBwd(
  dRgb: Float32Array | readonly number[],
  sigmas: Float32Array | readonly number[],
  rgbs: Float32Array | readonly number[],
  deltas: Float32Array | readonly number[],
  nRays: number,
  nSamples: number,
  bgRgb?: readonly [number, number, number],
): NerfVolumeRenderBwdResult {
  return native.threeDNerfVolumeRenderBwd(
    toF32(dRgb),
    toF32(sigmas),
    toF32(rgbs),
    toF32(deltas),
    nRays,
    nSamples,
    bgRgb ? [...bgRgb] : null,
  );
}

export function nerfVolumeRenderBwdTensor(
  dRgb: Tensor,
  sigmas: Tensor,
  rgbs: Tensor,
  deltas: Tensor,
  nRays: number,
  nSamples: number,
  bgRgb?: readonly [number, number, number],
): { dSigmas: Tensor; dRgbs: Tensor } {
  const [dSigmas, dRgbs] = native.threeDNerfVolumeRenderBwdTensor(
    unwrapNativeTensor(dRgb),
    unwrapNativeTensor(sigmas),
    unwrapNativeTensor(rgbs),
    unwrapNativeTensor(deltas),
    nRays,
    nSamples,
    bgRgb ? [...bgRgb] : null,
  );
  if (!dSigmas || !dRgbs) {
    throw new Error("expected 2 tensors from nerfVolumeRenderBwdTensor");
  }
  return { dSigmas: wrapNativeTensor(dSigmas), dRgbs: wrapNativeTensor(dRgbs) };
}

export class InstantNgpNerfModel {
  readonly #inner: NativeInstantNgpNerfModelHandle;
  constructor(cfg: HashGridConfig, opts?: { hiddenDim?: number; seed?: bigint | number }) {
    this.#inner = new native.NativeInstantNgpNerfModel(
      cfg[HASH_CFG_HANDLE],
      opts?.hiddenDim ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  queryPoints(coords: Tensor): NerfQueryPointsResult {
    return this.#inner.queryPoints(unwrapNativeTensor(coords));
  }
  renderRays(
    coords: Tensor,
    deltas: Float32Array | readonly number[],
    zVals: Float32Array | readonly number[],
    nRays: number,
    nSamples: number,
    bgRgb?: readonly [number, number, number],
  ): { rgb: Tensor; depth: Tensor; acc: Tensor } {
    const [rgb, depth, acc] = this.#inner.renderRays(
      unwrapNativeTensor(coords),
      toF32(deltas),
      toF32(zVals),
      nRays,
      nSamples,
      bgRgb ? [...bgRgb] : null,
    );
    if (!rgb || !depth || !acc) throw new Error("expected 3 tensors from renderRays");
    return {
      rgb: wrapNativeTensor(rgb),
      depth: wrapNativeTensor(depth),
      acc: wrapNativeTensor(acc),
    };
  }
}

export class PointNet2SetAbstraction {
  readonly #inner: NativePointNet2SetAbstractionHandle;
  constructor(
    numCentroids: number,
    radius: number,
    maxSamples: number,
    coordDim: number,
    inFeatDim: number,
    hiddenDim: number,
    outDim: number,
    seed?: bigint | number,
  ) {
    this.#inner = new native.NativePointNet2SetAbstraction(
      numCentroids,
      radius,
      maxSamples,
      coordDim,
      inFeatDim,
      hiddenDim,
      outDim,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(
    coords: Tensor,
    features?: Tensor,
  ): { centroidCoords: Tensor; pooledFeatures: Tensor; centroidIndices: number[] } {
    const res = this.#inner.forward(
      unwrapNativeTensor(coords),
      features ? unwrapNativeTensor(features) : null,
    );
    return {
      centroidCoords: wrapNativeTensor(res.centroidCoords()),
      pooledFeatures: wrapNativeTensor(res.pooledFeatures()),
      centroidIndices: res.centroidIndices,
    };
  }
}
