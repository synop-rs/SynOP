import {
  native,
  type EinsumSpecInfo,
  type KnnSearchResult,
  type LinalgTelemetryInfo,
  type NativeBsrMatrixHandle,
  type NativeCooMatrixHandle,
  type NativeCscMatrixHandle,
  type NativeCsrMatrixHandle,
  type RadiusNeighbor,
  type ShapeStridesInfo,
  type SlogdetResult,
  type TensorMetaInfo,
} from "./native.js";
import type { TensorBackendCatalog } from "./native_wave_a.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export type {
  EinsumSpecInfo,
  KnnSearchResult,
  LinalgTelemetryInfo,
  RadiusNeighbor,
  ShapeStridesInfo,
  SlogdetResult,
  TensorBackendCatalog,
  TensorMetaInfo,
};

export interface LuResult {
  p: number[];
  l: Tensor;
  u: Tensor;
  sign: number;
}

export interface QrResult {
  q: Tensor;
  r: Tensor;
}

export interface EighResult {
  eigenvalues: Tensor;
  eigenvectors: Tensor;
}

export interface SvdResult {
  u: Tensor;
  s: Tensor;
  vt: Tensor;
}

export interface MatrixSqrtResult {
  sqrt: Tensor;
  invSqrt: Tensor;
}

export interface KrylovResult {
  solution: Tensor;
  iterations: number;
  relResidual: number;
}

export function einsum(equation: string, operands: readonly Tensor[]): Tensor {
  return wrapNativeTensor(native.tensorEinsum(equation, operands.map(unwrapNativeTensor)));
}

export function parseEinsumSpec(
  equation: string,
  operandRanks: readonly number[],
): EinsumSpecInfo {
  return native.tensorParseEinsumSpec(equation, [...operandRanks]);
}

export function contiguousShapeStrides(shape: readonly number[]): ShapeStridesInfo {
  return native.tensorContiguousShapeStrides([...shape]);
}

export function tensorMeta(x: Tensor): TensorMetaInfo {
  return native.tensorMeta(unwrapNativeTensor(x));
}

export function linalgTelemetryCounters(): LinalgTelemetryInfo {
  return native.tensorLinalgTelemetryCounters();
}

export function cholesky(a: Tensor, upper = false): Tensor {
  return wrapNativeTensor(native.tensorCholesky(unwrapNativeTensor(a), upper));
}

export function lu(a: Tensor): LuResult {
  const res = native.tensorLu(unwrapNativeTensor(a));
  return {
    p: res.p,
    l: wrapNativeTensor(res.l()),
    u: wrapNativeTensor(res.u()),
    sign: res.sign,
  };
}

export function qr(a: Tensor, fullMatrices = false): QrResult {
  const res = native.tensorQr(unwrapNativeTensor(a), fullMatrices);
  return { q: wrapNativeTensor(res.q()), r: wrapNativeTensor(res.r()) };
}

export function eigh(a: Tensor): EighResult {
  const res = native.tensorEigh(unwrapNativeTensor(a));
  return {
    eigenvalues: wrapNativeTensor(res.eigenvalues()),
    eigenvectors: wrapNativeTensor(res.eigenvectors()),
  };
}

export function svd(a: Tensor, fullMatrices = false): SvdResult {
  const res = native.tensorSvd(unwrapNativeTensor(a), fullMatrices);
  return {
    u: wrapNativeTensor(res.u()),
    s: wrapNativeTensor(res.s()),
    vt: wrapNativeTensor(res.vt()),
  };
}

export function solve(a: Tensor, b: Tensor): Tensor {
  return wrapNativeTensor(native.tensorSolve(unwrapNativeTensor(a), unwrapNativeTensor(b)));
}

export function triangularSolve(
  a: Tensor,
  b: Tensor,
  upper = false,
  unitDiagonal = false,
): Tensor {
  return wrapNativeTensor(
    native.tensorTriangularSolve(unwrapNativeTensor(a), unwrapNativeTensor(b), upper, unitDiagonal),
  );
}

export function inv(a: Tensor): Tensor {
  return wrapNativeTensor(native.tensorInv(unwrapNativeTensor(a)));
}

export function pinv(a: Tensor, rcond = 1e-6): Tensor {
  return wrapNativeTensor(native.tensorPinv(unwrapNativeTensor(a), rcond));
}

export function det(a: Tensor): number {
  return native.tensorDet(unwrapNativeTensor(a));
}

export function slogdet(a: Tensor): SlogdetResult {
  return native.tensorSlogdet(unwrapNativeTensor(a));
}

export function matrixNorm(a: Tensor, ord?: number): number {
  return native.tensorMatrixNorm(unwrapNativeTensor(a), ord ?? null);
}

export function nuclearNorm(a: Tensor): number {
  return native.tensorNuclearNorm(unwrapNativeTensor(a));
}

export function cond(a: Tensor): number {
  return native.tensorCond(unwrapNativeTensor(a));
}

export function matrixExp(a: Tensor): Tensor {
  return wrapNativeTensor(native.tensorMatrixExp(unwrapNativeTensor(a)));
}

export function matrixSqrtSpd(a: Tensor, eps = 1e-12): MatrixSqrtResult {
  const res = native.tensorMatrixSqrtSpd(unwrapNativeTensor(a), eps);
  return { sqrt: wrapNativeTensor(res.sqrt()), invSqrt: wrapNativeTensor(res.invSqrt()) };
}

export function newtonSchulzOrthogonalize(g: Tensor, steps = 5, eps = 1e-7): Tensor {
  return wrapNativeTensor(
    native.tensorNewtonSchulzOrthogonalize(unwrapNativeTensor(g), steps, eps),
  );
}

export function solveCg(
  a: Tensor,
  b: Tensor,
  opts?: { maxIters?: number; rtol?: number; atol?: number },
): KrylovResult {
  const res = native.tensorSolveCg(
    unwrapNativeTensor(a),
    unwrapNativeTensor(b),
    opts?.maxIters ?? null,
    opts?.rtol ?? null,
    opts?.atol ?? null,
  );
  return {
    solution: wrapNativeTensor(res.solution()),
    iterations: res.iterations,
    relResidual: res.relResidual,
  };
}

export function solveGmres(
  a: Tensor,
  b: Tensor,
  opts?: { restartM?: number; maxIters?: number; rtol?: number },
): KrylovResult {
  const res = native.tensorSolveGmres(
    unwrapNativeTensor(a),
    unwrapNativeTensor(b),
    opts?.restartM ?? null,
    opts?.maxIters ?? null,
    opts?.rtol ?? null,
  );
  return {
    solution: wrapNativeTensor(res.solution()),
    iterations: res.iterations,
    relResidual: res.relResidual,
  };
}

export function randomizedSvd(
  a: Tensor,
  targetRank: number,
  opts?: { oversampling?: number; powerIterations?: number; seed?: bigint | number },
): SvdResult {
  const res = native.tensorRandomizedSvd(
    unwrapNativeTensor(a),
    targetRank,
    opts?.oversampling ?? null,
    opts?.powerIterations ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
  );
  return {
    u: wrapNativeTensor(res.u()),
    s: wrapNativeTensor(res.s()),
    vt: wrapNativeTensor(res.vt()),
  };
}

export function hutchinsonTrace(
  a: Tensor,
  opts?: { numSamples?: number; seed?: bigint | number },
): number {
  return native.tensorHutchinsonTrace(
    unwrapNativeTensor(a),
    opts?.numSamples ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
  );
}

export function scaledMm(
  a: Tensor,
  b: Tensor,
  opts?: { scaleA?: number; scaleB?: number; outDtype?: string },
): Tensor {
  return wrapNativeTensor(
    native.tensorScaledMm(
      unwrapNativeTensor(a),
      unwrapNativeTensor(b),
      opts?.scaleA ?? null,
      opts?.scaleB ?? null,
      opts?.outDtype ?? null,
    ),
  );
}

export function groupedMm(
  xPacked: Tensor,
  expertWeights: readonly Tensor[],
  groupEnds: readonly number[],
  transposeW = false,
): Tensor {
  return wrapNativeTensor(
    native.tensorGroupedMm(
      unwrapNativeTensor(xPacked),
      expertWeights.map(unwrapNativeTensor),
      [...groupEnds],
      transposeW,
    ),
  );
}

const CSR_HANDLE = Symbol("synop.tensor.csrHandle");

export class CsrMatrix {
  readonly [CSR_HANDLE]: NativeCsrMatrixHandle;

  /** @internal */
  static _fromNative(handle: NativeCsrMatrixHandle): CsrMatrix {
    return new CsrMatrix(handle);
  }

  private constructor(handle: NativeCsrMatrixHandle) {
    this[CSR_HANDLE] = handle;
  }

  static fromDense(dense: Tensor, eps = 0.0): CsrMatrix {
    return new CsrMatrix(native.NativeCsrMatrix.fromDense(unwrapNativeTensor(dense), eps));
  }

  get rows(): number {
    return this[CSR_HANDLE].rows;
  }

  get cols(): number {
    return this[CSR_HANDLE].cols;
  }

  get shape(): [number, number] {
    return [this[CSR_HANDLE].rows, this[CSR_HANDLE].cols];
  }

  get nnz(): number {
    return this[CSR_HANDLE].nnz;
  }

  get crowIndices(): number[] {
    return this[CSR_HANDLE].crowIndices;
  }

  get colIndices(): number[] {
    return this[CSR_HANDLE].colIndices;
  }

  get values(): number[] {
    return this[CSR_HANDLE].values;
  }

  transpose(): CsrMatrix {
    return new CsrMatrix(this[CSR_HANDLE].transpose());
  }

  toCsc(): CscMatrix {
    return CscMatrix._fromNative(this[CSR_HANDLE].toCsc());
  }

  spmm(rhs: Tensor): Tensor {
    return wrapNativeTensor(this[CSR_HANDLE].spmm(unwrapNativeTensor(rhs)));
  }

  spmv(x: Tensor): Tensor {
    return wrapNativeTensor(this[CSR_HANDLE].spmv(unwrapNativeTensor(x)));
  }

  sddmm(lhs: Tensor, rhs: Tensor): CsrMatrix {
    return new CsrMatrix(
      this[CSR_HANDLE].sddmm(unwrapNativeTensor(lhs), unwrapNativeTensor(rhs)),
    );
  }
}

export class CooMatrix {
  readonly #inner: NativeCooMatrixHandle;

  constructor(
    rows: number,
    cols: number,
    rowIndices: readonly number[],
    colIndices: readonly number[],
    values: readonly number[],
  ) {
    this.#inner = new native.NativeCooMatrix(
      rows,
      cols,
      [...rowIndices],
      [...colIndices],
      [...values],
    );
  }

  get shape(): number[] {
    return this.#inner.shape;
  }

  get nnz(): number {
    return this.#inner.nnz;
  }

  toCsr(): CsrMatrix {
    return CsrMatrix._fromNative(this.#inner.toCsr());
  }
}

export class CscMatrix {
  readonly #inner: NativeCscMatrixHandle;

  /** @internal */
  static _fromNative(handle: NativeCscMatrixHandle): CscMatrix {
    return new CscMatrix(handle);
  }

  private constructor(handle: NativeCscMatrixHandle) {
    this.#inner = handle;
  }

  static fromCsr(csr: CsrMatrix): CscMatrix {
    return new CscMatrix(native.NativeCscMatrix.fromCsr(csr[CSR_HANDLE]));
  }

  get shape(): number[] {
    return this.#inner.shape;
  }

  get nnz(): number {
    return this.#inner.nnz;
  }

  spmm(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.spmm(unwrapNativeTensor(x)));
  }
}

export class BsrMatrix {
  readonly #inner: NativeBsrMatrixHandle;

  constructor(
    blockRows: number,
    blockCols: number,
    blockR: number,
    blockC: number,
    rowPtr: readonly number[],
    colIdx: readonly number[],
    blocks: readonly number[],
  ) {
    this.#inner = new native.NativeBsrMatrix(
      blockRows,
      blockCols,
      blockR,
      blockC,
      [...rowPtr],
      [...colIdx],
      [...blocks],
    );
  }

  get shape(): number[] {
    return this.#inner.shape;
  }

  spmm(x: Tensor): Tensor {
    return wrapNativeTensor(this.#inner.spmm(unwrapNativeTensor(x)));
  }
}

export function knnSearch(points: Tensor, queries: Tensor, k: number): KnnSearchResult {
  return native.tensorKnnSearch(unwrapNativeTensor(points), unwrapNativeTensor(queries), k);
}

export function radiusSearch(
  points: Tensor,
  queries: Tensor,
  radius: number,
): RadiusNeighbor[] {
  return native.tensorRadiusSearch(unwrapNativeTensor(points), unwrapNativeTensor(queries), radius);
}

export function ballQuery(
  points: Tensor,
  queries: Tensor,
  radius: number,
  maxSamples: number,
): number[][] {
  return native.tensorBallQuery(
    unwrapNativeTensor(points),
    unwrapNativeTensor(queries),
    radius,
    maxSamples,
  );
}

export function farthestPointSampling(
  points: Tensor,
  numSamples: number,
  startIdx = 0,
): number[] {
  return native.tensorFarthestPointSampling(unwrapNativeTensor(points), numSamples, startIdx);
}

export function scatterReduce(
  src: Tensor,
  dstIndices: readonly number[],
  numDst: number,
  reduce: "sum" | "mean" | "max" | "min" = "sum",
): Tensor {
  return wrapNativeTensor(
    native.tensorScatterReduce(unwrapNativeTensor(src), [...dstIndices], numDst, reduce),
  );
}

export function scatterSoftmax(
  edgeLogits: Tensor,
  dstIndices: readonly number[],
  numDst: number,
): Tensor {
  return wrapNativeTensor(
    native.tensorScatterSoftmax(unwrapNativeTensor(edgeLogits), [...dstIndices], numDst),
  );
}

export function tensorBackendCatalog(): TensorBackendCatalog {
  return native.tensorBackendCatalog();
}
