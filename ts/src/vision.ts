import {
  native,
  type NativeFeaturePyramidNetworkHandle,
  type NativeSwinTransformerBlockHandle,
  type NativeUnaryLayerHandle,
  type NativeVisionPipelineHandle,
} from "./native.js";
import type { NativeLayerScale2DHandle, VisionLayerCatalog } from "./native_wave_b.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export {
  AdaptiveAvgPool2d,
  AvgPool2d,
  BatchNorm1d,
  BatchNorm2d,
  Conv1d,
  Conv2d,
  DropPath,
  Dropout2d,
  GroupNorm,
  InstanceNorm2d,
  LayerNorm,
  MaxPool2d,
  Pad2d,
  PixelShuffle,
  PixelUnshuffle,
  Upsample2d,
} from "./nn.js";

export type { VisionLayerCatalog };

function toF32(v: Float32Array | readonly number[]): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

export function roiAlign2d(
  feat: Tensor,
  rois: Tensor,
  pooledH: number,
  pooledW: number,
  opts?: { spatialScale?: number; samplingRatio?: number; aligned?: boolean },
): Tensor {
  return wrapNativeTensor(
    native.visionRoiAlign2D(
      unwrapNativeTensor(feat),
      unwrapNativeTensor(rois),
      pooledH,
      pooledW,
      opts?.spatialScale ?? null,
      opts?.samplingRatio ?? null,
      opts?.aligned ?? null,
    ),
  );
}

export function gridSample2d(
  input: Tensor,
  grid: Tensor,
  opts?: { nearest?: boolean; paddingMode?: "zeros" | "border" | "reflection"; alignCorners?: boolean },
): Tensor {
  return wrapNativeTensor(
    native.visionGridSample2D(
      unwrapNativeTensor(input),
      unwrapNativeTensor(grid),
      opts?.nearest ?? null,
      opts?.paddingMode ?? null,
      opts?.alignCorners ?? null,
    ),
  );
}

export function boxIouMatrix(
  boxes1: readonly (readonly [number, number, number, number])[],
  boxes2: readonly (readonly [number, number, number, number])[],
): number[][] {
  return native.visionBoxIouMatrix(
    boxes1.map((b) => [...b]),
    boxes2.map((b) => [...b]),
  );
}

export function boxIouMatrixTensor(boxes1: Tensor, boxes2: Tensor): Tensor {
  return wrapNativeTensor(
    native.visionBoxIouMatrixTensor(unwrapNativeTensor(boxes1), unwrapNativeTensor(boxes2)),
  );
}

export function nms2d(
  boxes: readonly (readonly [number, number, number, number])[],
  scores: Float32Array | readonly number[],
  iouThreshold: number,
): number[] {
  return native.visionNms2D(
    boxes.map((b) => [...b]),
    toF32(scores),
    iouThreshold,
  );
}

export function giouLossBoxes(
  pred: readonly (readonly [number, number, number, number])[],
  target: readonly (readonly [number, number, number, number])[],
): number {
  return native.visionGiouLossBoxes(
    pred.map((b) => [...b]),
    target.map((b) => [...b]),
  );
}

export function windowPartition2d(x: Tensor, windowSize: number): Tensor {
  return wrapNativeTensor(native.visionWindowPartition2D(unwrapNativeTensor(x), windowSize));
}

export function windowPartition2dTensor(x: Tensor, windowSize: number): Tensor {
  return wrapNativeTensor(native.visionWindowPartition2DTensor(unwrapNativeTensor(x), windowSize));
}

export function windowPartition2dFlat(
  x: Float32Array | readonly number[],
  batch: number,
  height: number,
  width: number,
  channels: number,
  windowSize: number,
): Float32Array {
  return native.visionWindowPartition2DFlat(
    toF32(x),
    batch,
    height,
    width,
    channels,
    windowSize,
  );
}

export function windowReverse2d(
  windows: Tensor,
  batch: number,
  height: number,
  width: number,
  channels: number,
  windowSize: number,
): Tensor {
  return wrapNativeTensor(
    native.visionWindowReverse2D(
      unwrapNativeTensor(windows),
      batch,
      height,
      width,
      channels,
      windowSize,
    ),
  );
}

export function windowReverse2dTensor(
  windows: Tensor,
  batch: number,
  height: number,
  width: number,
  channels: number,
  windowSize: number,
): Tensor {
  return wrapNativeTensor(
    native.visionWindowReverse2DTensor(
      unwrapNativeTensor(windows),
      batch,
      height,
      width,
      channels,
      windowSize,
    ),
  );
}

export function windowReverse2dFlat(
  windows: Float32Array | readonly number[],
  batch: number,
  height: number,
  width: number,
  channels: number,
  windowSize: number,
): Float32Array {
  return native.visionWindowReverse2DFlat(
    toF32(windows),
    batch,
    height,
    width,
    channels,
    windowSize,
  );
}

export function cyclicShift2d(x: Tensor, shiftH: number, shiftW: number): Tensor {
  return wrapNativeTensor(native.visionCyclicShift2D(unwrapNativeTensor(x), shiftH, shiftW));
}

export function cyclicShift2dTensor(x: Tensor, shiftH: number, shiftW: number): Tensor {
  return wrapNativeTensor(native.visionCyclicShift2DTensor(unwrapNativeTensor(x), shiftH, shiftW));
}

export function cyclicShift2dFlat(
  x: Float32Array | readonly number[],
  batch: number,
  height: number,
  width: number,
  channels: number,
  shiftH: number,
  shiftW: number,
): Float32Array {
  return native.visionCyclicShift2DFlat(
    toF32(x),
    batch,
    height,
    width,
    channels,
    shiftH,
    shiftW,
  );
}

export function flipNchw(x: Tensor, vertical = false): Tensor {
  return wrapNativeTensor(native.visionFlipNchw(unwrapNativeTensor(x), vertical));
}

export function flipNchwTensor(x: Tensor, vertical = false): Tensor {
  return wrapNativeTensor(native.visionFlipNchwTensor(unwrapNativeTensor(x), vertical));
}

export function normalizeNchw(
  x: Tensor,
  mean: Float32Array | readonly number[],
  std: Float32Array | readonly number[],
): Tensor {
  return wrapNativeTensor(
    native.visionNormalizeNchw(unwrapNativeTensor(x), toF32(mean), toF32(std)),
  );
}

export function normalizeNchwTensor(
  x: Tensor,
  mean: Float32Array | readonly number[],
  std: Float32Array | readonly number[],
): Tensor {
  return wrapNativeTensor(
    native.visionNormalizeNchwTensor(unwrapNativeTensor(x), toF32(mean), toF32(std)),
  );
}

export function centerCropNchw(x: Tensor, outH: number, outW: number): Tensor {
  return wrapNativeTensor(native.visionCenterCropNchw(unwrapNativeTensor(x), outH, outW));
}

export function visionLayerCatalog(): VisionLayerCatalog {
  return native.visionLayerCatalog();
}

export class VisionTransforms {
  static horizontalFlipNchw(x: Tensor): Tensor {
    return wrapNativeTensor(native.NativeVisionTransforms.horizontalFlipNchw(unwrapNativeTensor(x)));
  }
  static verticalFlipNchw(x: Tensor): Tensor {
    return wrapNativeTensor(native.NativeVisionTransforms.verticalFlipNchw(unwrapNativeTensor(x)));
  }
  static randomHorizontalFlipNchw(
    x: Tensor,
    opts?: { p?: number; seed?: bigint | number },
  ): Tensor {
    return wrapNativeTensor(
      native.NativeVisionTransforms.randomHorizontalFlipNchw(
        unwrapNativeTensor(x),
        opts?.p ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  static randomHorizontalFlip(
    x: Tensor,
    opts?: { p?: number; seed?: bigint | number },
  ): Tensor {
    return wrapNativeTensor(
      native.NativeVisionTransforms.randomHorizontalFlip(
        unwrapNativeTensor(x),
        opts?.p ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  static randomVerticalFlipNchw(
    x: Tensor,
    opts?: { p?: number; seed?: bigint | number },
  ): Tensor {
    return wrapNativeTensor(
      native.NativeVisionTransforms.randomVerticalFlipNchw(
        unwrapNativeTensor(x),
        opts?.p ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  static randomVerticalFlip(
    x: Tensor,
    opts?: { p?: number; seed?: bigint | number },
  ): Tensor {
    return wrapNativeTensor(
      native.NativeVisionTransforms.randomVerticalFlip(
        unwrapNativeTensor(x),
        opts?.p ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  static padNchw(
    x: Tensor,
    padTop: number,
    padBottom: number,
    padLeft: number,
    padRight: number,
    opts?: { mode?: "constant" | "reflect" | "edge"; fill?: number },
  ): Tensor {
    return wrapNativeTensor(
      native.NativeVisionTransforms.padNchw(
        unwrapNativeTensor(x),
        padTop,
        padBottom,
        padLeft,
        padRight,
        opts?.mode ?? null,
        opts?.fill ?? null,
      ),
    );
  }
  static centerCropNchw(x: Tensor, outH: number, outW: number): Tensor {
    return wrapNativeTensor(
      native.NativeVisionTransforms.centerCropNchw(unwrapNativeTensor(x), outH, outW),
    );
  }
  static randomCropNchw(x: Tensor, outH: number, outW: number, seed?: bigint | number): Tensor {
    return wrapNativeTensor(
      native.NativeVisionTransforms.randomCropNchw(
        unwrapNativeTensor(x),
        outH,
        outW,
        seed === undefined ? null : BigInt(seed),
      ),
    );
  }
  static randomResizedCropNchw(
    x: Tensor,
    outH: number,
    outW: number,
    opts?: { scaleMin?: number; scaleMax?: number; seed?: bigint | number },
  ): Tensor {
    return wrapNativeTensor(
      native.NativeVisionTransforms.randomResizedCropNchw(
        unwrapNativeTensor(x),
        outH,
        outW,
        opts?.scaleMin ?? null,
        opts?.scaleMax ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  static colorJitterNchw(
    x: Tensor,
    opts?: {
      brightness?: number;
      contrast?: number;
      saturation?: number;
      hue?: number;
      seed?: bigint | number;
    },
  ): Tensor {
    return wrapNativeTensor(
      native.NativeVisionTransforms.colorJitterNchw(
        unwrapNativeTensor(x),
        opts?.brightness ?? null,
        opts?.contrast ?? null,
        opts?.saturation ?? null,
        opts?.hue ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  static randomErasingNchw(
    x: Tensor,
    opts?: {
      p?: number;
      scaleMin?: number;
      scaleMax?: number;
      value?: number;
      seed?: bigint | number;
    },
  ): Tensor {
    return wrapNativeTensor(
      native.NativeVisionTransforms.randomErasingNchw(
        unwrapNativeTensor(x),
        opts?.p ?? null,
        opts?.scaleMin ?? null,
        opts?.scaleMax ?? null,
        opts?.value ?? null,
        opts?.seed === undefined ? null : BigInt(opts.seed),
      ),
    );
  }
  static normalizeImageNchw(
    x: Tensor,
    mean: Float32Array | readonly number[],
    std: Float32Array | readonly number[],
  ): Tensor {
    return wrapNativeTensor(
      native.NativeVisionTransforms.normalizeImageNchw(
        unwrapNativeTensor(x),
        toF32(mean),
        toF32(std),
      ),
    );
  }
  static mixupCutmixBatch(
    images: Tensor,
    labels: readonly number[],
    numClasses: number,
    opts?: { useCutmix?: boolean; seed?: bigint | number },
  ): { images: Tensor; labels: Tensor; lam: number } {
    const res = native.NativeVisionTransforms.mixupCutmixBatch(
      unwrapNativeTensor(images),
      [...labels],
      numClasses,
      opts?.useCutmix ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
    return {
      images: wrapNativeTensor(res.images()),
      labels: wrapNativeTensor(res.labels()),
      lam: res.lam,
    };
  }
  static mixupNchw(
    images: Tensor,
    labels: readonly number[],
    numClasses: number,
    seed?: bigint | number,
  ): { images: Tensor; labels: Tensor; lam: number } {
    const res = native.NativeVisionTransforms.mixupNchw(
      unwrapNativeTensor(images),
      [...labels],
      numClasses,
      seed === undefined ? null : BigInt(seed),
    );
    return {
      images: wrapNativeTensor(res.images()),
      labels: wrapNativeTensor(res.labels()),
      lam: res.lam,
    };
  }
  static cutmixNchw(
    images: Tensor,
    labels: readonly number[],
    numClasses: number,
    seed?: bigint | number,
  ): { images: Tensor; labels: Tensor; lam: number } {
    const res = native.NativeVisionTransforms.cutmixNchw(
      unwrapNativeTensor(images),
      [...labels],
      numClasses,
      seed === undefined ? null : BigInt(seed),
    );
    return {
      images: wrapNativeTensor(res.images()),
      labels: wrapNativeTensor(res.labels()),
      lam: res.lam,
    };
  }
}

export class VisionPipeline {
  readonly #inner: NativeVisionPipelineHandle;
  constructor() {
    this.#inner = new native.NativeVisionPipeline();
  }
  addHorizontalFlip(): this {
    this.#inner.addHorizontalFlip();
    return this;
  }
  addVerticalFlip(): this {
    this.#inner.addVerticalFlip();
    return this;
  }
  addRandomHorizontalFlip(p?: number): this {
    this.#inner.addRandomHorizontalFlip(p ?? null);
    return this;
  }
  addRandomVerticalFlip(p?: number): this {
    this.#inner.addRandomVerticalFlip(p ?? null);
    return this;
  }
  addCenterCrop(outH: number, outW: number): this {
    this.#inner.addCenterCrop(outH, outW);
    return this;
  }
  addRandomCrop(outH: number, outW: number): this {
    this.#inner.addRandomCrop(outH, outW);
    return this;
  }
  addRandomResizedCrop(
    outH: number,
    outW: number,
    opts?: { scaleMin?: number; scaleMax?: number },
  ): this {
    this.#inner.addRandomResizedCrop(outH, outW, opts?.scaleMin ?? null, opts?.scaleMax ?? null);
    return this;
  }
  addColorJitter(opts?: {
    brightness?: number;
    contrast?: number;
    saturation?: number;
    hue?: number;
  }): this {
    this.#inner.addColorJitter(
      opts?.brightness ?? null,
      opts?.contrast ?? null,
      opts?.saturation ?? null,
      opts?.hue ?? null,
    );
    return this;
  }
  addRandomErasing(opts?: {
    p?: number;
    scaleMin?: number;
    scaleMax?: number;
    value?: number;
  }): this {
    this.#inner.addRandomErasing(
      opts?.p ?? null,
      opts?.scaleMin ?? null,
      opts?.scaleMax ?? null,
      opts?.value ?? null,
    );
    return this;
  }
  addPad(
    padTop: number,
    padBottom: number,
    padLeft: number,
    padRight: number,
    mode: "constant" | "reflect" | "edge" = "constant",
    fill = 0.0,
  ): this {
    this.#inner.addPad(padTop, padBottom, padLeft, padRight, mode, fill);
    return this;
  }
  addNormalize(
    mean: Float32Array | readonly number[],
    std: Float32Array | readonly number[],
  ): this {
    this.#inner.addNormalize(toF32(mean), toF32(std));
    return this;
  }
  get numOps(): number {
    return this.#inner.numOps;
  }
  apply(x: Tensor, seed?: bigint | number): Tensor {
    return wrapNativeTensor(
      this.#inner.apply(unwrapNativeTensor(x), seed === undefined ? null : BigInt(seed)),
    );
  }
}

export class LayerScale2d {
  readonly #inner: NativeLayerScale2DHandle;
  constructor(channels: number, initValue?: number) {
    this.#inner = new native.NativeLayerScale2D(channels, initValue ?? null);
  }
  forwardNchw(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forwardNchw(unwrapNativeTensor(x)));
  }
  forwardLastDim(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forwardLastDim(unwrapNativeTensor(x)));
  }
}

export class SqueezeExcite2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(channels: number, opts?: { rdRatio?: number; seed?: bigint | number }) {
    this.#inner = new native.NativeSqueezeExcite2D(
      channels,
      opts?.rdRatio ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class MbConvBlock {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    inChannels: number,
    outChannels: number,
    opts?: {
      expandRatio?: number;
      kernelSize?: number;
      stride?: number;
      seRatio?: number;
      seed?: bigint | number;
    },
  ) {
    this.#inner = new native.NativeMbConvBlock(
      inChannels,
      outChannels,
      opts?.expandRatio ?? null,
      opts?.kernelSize ?? null,
      opts?.stride ?? null,
      opts?.seRatio ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class ConvNeXtBlock {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    channels: number,
    gridH: number,
    gridW: number,
    opts?: { kernelSize?: number; mlpRatio?: number; layerScaleInit?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeConvNeXtBlock(
      channels,
      gridH,
      gridW,
      opts?.kernelSize ?? null,
      opts?.mlpRatio ?? null,
      opts?.layerScaleInit ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class SwinTransformerBlock {
  readonly #inner: NativeSwinTransformerBlockHandle;
  constructor(
    dim: number,
    numHeads: number,
    windowSize: number,
    opts?: { shiftSize?: number; mlpRatio?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeSwinTransformerBlock(
      dim,
      numHeads,
      windowSize,
      opts?.shiftSize ?? null,
      opts?.mlpRatio ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forwardNhwc(x: Tensor, b: number, h: number, w: number): Tensor {
    return wrapNativeTensor(this.#inner.forwardNhwc(unwrapNativeTensor(x), b, h, w));
  }
}

export class PatchEmbed2d {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(inChans: number, embedDim: number, patchSize: number, seed?: bigint | number) {
    this.#inner = new native.NativePatchEmbed2D(
      inChans,
      embedDim,
      patchSize,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class VitVisionBlock {
  readonly #inner: NativeUnaryLayerHandle;
  constructor(
    dim: number,
    numHeads: number,
    opts?: { mlpRatio?: number; layerScaleInit?: number; seed?: bigint | number },
  ) {
    this.#inner = new native.NativeVitVisionBlock(
      dim,
      numHeads,
      opts?.mlpRatio ?? null,
      opts?.layerScaleInit ?? null,
      opts?.seed === undefined ? null : BigInt(opts.seed),
    );
  }
  forward(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.forward(unwrapNativeTensor(x)));
  }
}

export class FeaturePyramidNetwork {
  readonly #inner: NativeFeaturePyramidNetworkHandle;
  constructor(inChannelsList: readonly number[], outChannels: number, seed?: bigint | number) {
    this.#inner = new native.NativeFeaturePyramidNetwork(
      [...inChannelsList],
      outChannels,
      seed === undefined ? null : BigInt(seed),
    );
  }
  forwardPyramid(features: readonly Tensor[]): Tensor[] {
    return this.#inner
      .forwardPyramid(features.map(unwrapNativeTensor))
      .map(wrapNativeTensor);
  }
}
