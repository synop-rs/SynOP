/**
 * SynOP TypeScript wrappers for Layer 1 Algebra (`PrimeField`, `SO3`, `SE3`),
 * Layer 2 Geometry (`MetricTensor`, `wedgeProduct`), and Layer 3 Analysis (`Manifold`, `quadrature`).
 */

import { native } from "./native.js";

const n = native as Record<string, (...args: unknown[]) => unknown>;

export interface QuadraturePoint {
  node: number;
  weight: number;
}

export const algebra = {
  primeFieldMul(p: bigint, a: bigint, b: bigint): bigint {
    return n.algebraPrimeFieldMul(p, a, b) as bigint;
  },
  primeFieldInv(p: bigint, a: bigint): bigint {
    return n.algebraPrimeFieldInv(p, a) as bigint;
  },
  so3ExpMap(omega: readonly [number, number, number]): number[] {
    return n.algebraSo3ExpMap([...omega]) as number[];
  },
  so3LogMap(r9: readonly number[]): number[] {
    return n.algebraSo3LogMap([...r9]) as number[];
  },
  so3FoldChain(matrices: readonly (readonly number[])[]): number[] {
    return n.algebraSo3FoldChain(matrices.map((m) => [...m])) as number[];
  },
  se3Act(r9: readonly number[], t3: readonly [number, number, number], p3: readonly [number, number, number]): number[] {
    return n.algebraSe3Act([...r9], [...t3], [...p3]) as number[];
  },
};

export const geometry = {
  metricLowerIndex(dim: number, g: readonly number[], vContra: readonly number[]): number[] {
    return n.geometryMetricLowerIndex(dim, [...g], [...vContra]) as number[];
  },
  metricRaiseIndex(dim: number, g: readonly number[], vCov: readonly number[]): number[] {
    return n.geometryMetricRaiseIndex(dim, [...g], [...vCov]) as number[];
  },
  wedgeProduct(u: readonly number[], v: readonly number[]): number[] {
    return n.geometryWedgeProduct([...u], [...v]) as number[];
  },
};

export const analysis = {
  simplexProject(x: readonly number[]): number[] {
    return n.analysisSimplexProject([...x]) as number[];
  },
  sphereRiemannianStep(x: readonly number[], grad: readonly number[], lr: number): number[] {
    return n.analysisSphereRiemannianStep([...x], [...grad], lr) as number[];
  },
  birkhoffProject(dim: number, sinkhornIters: number, x: readonly number[]): number[] {
    return n.analysisBirkhoffProject(dim, sinkhornIters, [...x]) as number[];
  },
  birkhoffRiemannianStep(
    dim: number,
    sinkhornIters: number,
    x: readonly number[],
    grad: readonly number[],
    lr: number,
  ): number[] {
    return n.analysisBirkhoffRiemannianStep(dim, sinkhornIters, [...x], [...grad], lr) as number[];
  },
  vectorNorm(x: readonly number[], kind: "l1" | "l2" | "linf" = "l2"): number {
    return n.analysisVectorNorm([...x], kind) as number;
  },
  quadratureNodesWeights(
    a: number,
    b: number,
    nPanels = 8,
    rule: "trapezoid" | "simpson" | "gauss_legendre4" = "gauss_legendre4",
  ): QuadraturePoint[] {
    return n.analysisQuadratureNodesWeights(a, b, nPanels, rule) as QuadraturePoint[];
  },
};
