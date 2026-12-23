/**
 * SynOP TypeScript wrappers for Layer 1 Algebra (`PrimeField`, `SO3`, `SE3`),
 * Layer 2 Geometry (`MetricTensor`, `wedgeProduct`), and Layer 3 Analysis (`Manifold`, `quadrature`).
 */

import { native } from "./native.js";

type NativeFn = (...args: unknown[]) => unknown;
const n = native as unknown as Record<string, NativeFn | undefined>;

function callNative<T>(name: string, ...args: unknown[]): T {
  const fn = n[name];
  if (typeof fn !== "function") {
    throw new Error(`SynOP native addon missing symbol '${name}'`);
  }
  return fn(...args) as T;
}

export interface QuadraturePoint {
  node: number;
  weight: number;
}

export const algebra = {
  primeFieldMul(p: bigint, a: bigint, b: bigint): bigint {
    return callNative<bigint>("algebraPrimeFieldMul", p, a, b);
  },
  primeFieldInv(p: bigint, a: bigint): bigint {
    return callNative<bigint>("algebraPrimeFieldInv", p, a);
  },
  so3ExpMap(omega: readonly [number, number, number]): number[] {
    return callNative<number[]>("algebraSo3ExpMap", [...omega]);
  },
  so3LogMap(r9: readonly number[]): number[] {
    return callNative<number[]>("algebraSo3LogMap", [...r9]);
  },
  so3FoldChain(matrices: readonly (readonly number[])[]): number[] {
    return callNative<number[]>("algebraSo3FoldChain", matrices.map((m) => [...m]));
  },
  se3Act(r9: readonly number[], t3: readonly [number, number, number], p3: readonly [number, number, number]): number[] {
    return callNative<number[]>("algebraSe3Act", [...r9], [...t3], [...p3]);
  },
};

export const geometry = {
  metricLowerIndex(dim: number, g: readonly number[], vContra: readonly number[]): number[] {
    return callNative<number[]>("geometryMetricLowerIndex", dim, [...g], [...vContra]);
  },
  metricRaiseIndex(dim: number, g: readonly number[], vCov: readonly number[]): number[] {
    return callNative<number[]>("geometryMetricRaiseIndex", dim, [...g], [...vCov]);
  },
  wedgeProduct(u: readonly number[], v: readonly number[]): number[] {
    return callNative<number[]>("geometryWedgeProduct", [...u], [...v]);
  },
};

export const analysis = {
  simplexProject(x: readonly number[]): number[] {
    return callNative<number[]>("analysisSimplexProject", [...x]);
  },
  sphereRiemannianStep(x: readonly number[], grad: readonly number[], lr: number): number[] {
    return callNative<number[]>("analysisSphereRiemannianStep", [...x], [...grad], lr);
  },
  birkhoffProject(dim: number, sinkhornIters: number, x: readonly number[]): number[] {
    return callNative<number[]>("analysisBirkhoffProject", dim, sinkhornIters, [...x]);
  },
  birkhoffRiemannianStep(
    dim: number,
    sinkhornIters: number,
    x: readonly number[],
    grad: readonly number[],
    lr: number,
  ): number[] {
    return callNative<number[]>("analysisBirkhoffRiemannianStep", dim, sinkhornIters, [...x], [...grad], lr);
  },
  vectorNorm(x: readonly number[], kind: "l1" | "l2" | "linf" = "l2"): number {
    return callNative<number>("analysisVectorNorm", [...x], kind);
  },
  quadratureNodesWeights(
    a: number,
    b: number,
    nPanels = 8,
    rule: "trapezoid" | "simpson" | "gauss_legendre4" = "gauss_legendre4",
  ): QuadraturePoint[] {
    return callNative<QuadraturePoint[]>("analysisQuadratureNodesWeights", a, b, nPanels, rule);
  },
};
