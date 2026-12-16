import {
  native,
  type CpuIsaInfo,
  type DeviceInfo,
  type ForkEpochInfo,
  type GpuArchProfileInfo,
  type HalAbiCatalog,
  type LaunchGridInfo,
  type NativeNumaSlabAllocatorHandle,
  type NativeWorkStealingDequeHandle,
  type NvrtcTargetInfo,
  type SlabProbeInfo,
  type WxCodeBufferInfo,
} from "./native.js";
import type { PjrtBufferTypes } from "./native_wave_a.js";

export type {
  CpuIsaInfo,
  DeviceInfo,
  ForkEpochInfo,
  GpuArchProfileInfo,
  HalAbiCatalog,
  LaunchGridInfo,
  NvrtcTargetInfo,
  PjrtBufferTypes,
  SlabProbeInfo,
  WxCodeBufferInfo,
};

const toF32 = (v: Float32Array | readonly number[]): Float32Array =>
  v instanceof Float32Array ? v : Float32Array.from(v);

export const THP_THRESHOLD_BYTES: number = native.halThpThresholdBytes();

export function gpuProfileFromSm(major: number, minor: number): GpuArchProfileInfo {
  return native.halGpuProfileFromSm(major, minor);
}

export function gpuProfileCpuDefault(): GpuArchProfileInfo {
  return native.halGpuProfileCpuDefault();
}

export function gpuProfileSupportsFa(major: number, minor: number, version: string): boolean {
  return native.halGpuProfileSupportsFa(major, minor, version);
}

export function resolveNvrtcTarget(
  smArch: number,
  nvrtcMajor: number,
  nvrtcMinor: number,
): NvrtcTargetInfo {
  return native.halResolveNvrtcTarget(smArch, nvrtcMajor, nvrtcMinor);
}

export function probeCpuIsa(): CpuIsaInfo {
  return native.halProbeCpuIsa();
}

export function osPageSize(): number {
  return native.halOsPageSize();
}

export function csprngU64(): bigint {
  return native.halCsprngU64();
}

export function csprngBytes(length: number): Buffer {
  return native.halCsprngBytes(length);
}

export function joinConfinedPath(baseDir: string, archiveEntry: string): string {
  return native.halJoinConfinedPath(baseDir, archiveEntry);
}

export function forkEpochStamp(): ForkEpochInfo {
  return native.halForkEpochStamp();
}

export function validateLaunchGrid(
  grid: readonly [number, number, number],
  block: readonly [number, number, number],
  opts?: { sharedMemBytes?: number; cluster?: readonly [number, number, number] },
): LaunchGridInfo {
  return native.halValidateLaunchGrid(
    [...grid],
    [...block],
    opts?.sharedMemBytes ?? null,
    opts?.cluster ? [...opts.cluster] : null,
  );
}

export function cpuDeviceInfo(ordinal = 0): DeviceInfo {
  return native.halCpuDeviceInfo(ordinal);
}

export function cpuSupportsNativeDtype(dtypeName: string): boolean {
  return native.halCpuSupportsNativeDtype(dtypeName);
}

export function cpuSupportsTensorCore(dtypeName: string): boolean {
  return native.halCpuSupportsTensorCore(dtypeName);
}

export function enumerateDevices(): DeviceInfo[] {
  return native.halEnumerateDevices();
}

export function registryDeviceCount(): number {
  return native.halRegistryDeviceCount();
}

export function blisGemmF32(
  m: number,
  n: number,
  k: number,
  a: Float32Array | readonly number[],
  b: Float32Array | readonly number[],
  opts?: { alpha?: number; beta?: number; c?: Float32Array | readonly number[] },
): Float32Array {
  return native.halBlisGemmF32(
    m,
    n,
    k,
    toF32(a),
    toF32(b),
    opts?.alpha ?? null,
    opts?.beta ?? null,
    opts?.c ? toF32(opts.c) : null,
  );
}

export function verifyDenormalGuard(flushToZero: boolean): string {
  return native.halVerifyDenormalGuard(flushToZero);
}

export class WorkStealingDeque {
  readonly #handle: NativeWorkStealingDequeHandle;

  constructor(capacity = 64) {
    this.#handle = new native.NativeWorkStealingDeque(capacity);
  }

  pushLocal(item: bigint): void {
    this.#handle.pushLocal(item);
  }

  popLocal(): bigint | null {
    return this.#handle.popLocal();
  }

  steal(): bigint | null {
    return this.#handle.steal();
  }

  get length(): number {
    return this.#handle.length;
  }

  get isEmpty(): boolean {
    return this.#handle.isEmpty;
  }
}

export class NumaSlabAllocator {
  readonly #handle: NativeNumaSlabAllocatorHandle;

  constructor(numaNode = 0) {
    this.#handle = new native.NativeNumaSlabAllocator(numaNode);
  }

  get numaNode(): number {
    return this.#handle.numaNode;
  }

  get cacheHits(): number {
    return this.#handle.cacheHits;
  }

  get osMmaps(): number {
    return this.#handle.osMmaps;
  }

  probeAllocate(
    bytes: number,
    opts?: { hugePolicy?: string; zeroInit?: boolean },
  ): SlabProbeInfo {
    return this.#handle.probeAllocate(bytes, opts?.hugePolicy ?? null, opts?.zeroInit ?? null);
  }
}

export function probeWxCodeBuffer(machineCode: Buffer | Uint8Array): WxCodeBufferInfo {
  const buf = Buffer.isBuffer(machineCode) ? machineCode : Buffer.from(machineCode);
  return native.halProbeWxCodeBuffer(buf);
}

export function halPjrtBufferTypes(): PjrtBufferTypes {
  return native.halPjrtBufferTypes();
}

export function isValidDeviceAddr(addr: bigint | number): boolean {
  return native.halIsValidDeviceAddr(BigInt(addr));
}

export function halAbiCatalog(): HalAbiCatalog {
  return native.halAbiCatalog();
}
