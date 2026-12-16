import {
  native,
  type GgmlConstants,
  type GgufMetaEntry,
  type GgufTensorInfoObj,
  type NativeGgufFileHandle,
  type NativeGgufWriterHandle,
  type NativeMmapFileHandle,
  type NativeSafetensorsBundleHandle,
} from "./native.js";
import type { IoFormatCatalog } from "./native_wave_a.js";
import { Tensor, unwrapNativeTensor, wrapNativeTensor } from "./tensor_core.js";

export type { GgmlConstants, GgufMetaEntry, GgufTensorInfoObj, IoFormatCatalog };

function unpackBundle(bundle: NativeSafetensorsBundleHandle): Record<string, Tensor> {
  const out: Record<string, Tensor> = {};
  for (const k of bundle.keys()) {
    const t = bundle.get(k);
    if (t !== null) {
      out[k] = wrapNativeTensor(t);
    }
  }
  return out;
}

export function serializeSafetensors(
  tensors: Record<string, Tensor>,
  metadata?: Record<string, string>,
): Buffer {
  const entries = Object.entries(tensors);
  const names = entries.map(([k]) => k);
  const handles = entries.map(([, t]) => unwrapNativeTensor(t));
  const metaEntries = metadata ? Object.entries(metadata) : [];
  return native.ioSerializeSafetensors(
    names,
    handles,
    metaEntries.length > 0 ? metaEntries.map(([k]) => k) : null,
    metaEntries.length > 0 ? metaEntries.map(([, v]) => v) : null,
  );
}

export function deserializeSafetensors(data: Buffer | Uint8Array): Record<string, Tensor> {
  const buf = Buffer.isBuffer(data) ? data : Buffer.from(data);
  return unpackBundle(native.ioDeserializeSafetensors(buf));
}

export function saveSafetensors(
  path: string,
  tensors: Record<string, Tensor>,
  metadata?: Record<string, string>,
): void {
  const entries = Object.entries(tensors);
  const names = entries.map(([k]) => k);
  const handles = entries.map(([, t]) => unwrapNativeTensor(t));
  const metaEntries = metadata ? Object.entries(metadata) : [];
  native.ioSaveSafetensors(
    path,
    names,
    handles,
    metaEntries.length > 0 ? metaEntries.map(([k]) => k) : null,
    metaEntries.length > 0 ? metaEntries.map(([, v]) => v) : null,
  );
}

export function loadSafetensors(path: string): Record<string, Tensor> {
  return unpackBundle(native.ioLoadSafetensors(path));
}

export const GGML_TYPES: Readonly<GgmlConstants> = Object.freeze(native.ioGgmlConstants());

export function ggmlTypeToStorageFormat(ggmlType: number): string | null {
  return native.ioGgmlTypeToStorageFormat(ggmlType);
}

export function ggmlTensorByteLen(ggmlType: number, numel: bigint | number): number | null {
  return native.ioGgmlTensorByteLen(ggmlType, BigInt(numel));
}

export class GgufWriter {
  readonly #inner: NativeGgufWriterHandle;

  constructor() {
    this.#inner = new native.NativeGgufWriter();
  }

  addMetaStr(key: string, val: string): void {
    this.#inner.addMetaStr(key, val);
  }

  addMetaU32(key: string, val: number): void {
    this.#inner.addMetaU32(key, val);
  }

  addMetaF32(key: string, val: number): void {
    this.#inner.addMetaF32(key, val);
  }

  addMetaBool(key: string, val: boolean): void {
    this.#inner.addMetaBool(key, val);
  }

  addTensor(
    name: string,
    dims: readonly number[],
    ggmlType: number,
    data: Buffer | Uint8Array,
  ): void {
    const buf = Buffer.isBuffer(data) ? data : Buffer.from(data);
    this.#inner.addTensor(name, [...dims], ggmlType, buf);
  }

  addDenseTensor(name: string, tensor: Tensor): void {
    this.#inner.addDenseTensor(name, unwrapNativeTensor(tensor));
  }

  finishBytes(): Buffer {
    return this.#inner.finishBytes();
  }

  save(path: string): void {
    this.#inner.save(path);
  }
}

export class GgufFile {
  readonly #inner: NativeGgufFileHandle;

  private constructor(handle: NativeGgufFileHandle) {
    this.#inner = handle;
  }

  static parse(raw: Buffer | Uint8Array): GgufFile {
    const buf = Buffer.isBuffer(raw) ? raw : Buffer.from(raw);
    return new GgufFile(native.NativeGgufFile.parse(buf));
  }

  static load(path: string): GgufFile {
    return new GgufFile(native.NativeGgufFile.load(path));
  }

  get version(): number {
    return this.#inner.version;
  }

  get dataSectionOffset(): number {
    return this.#inner.dataSectionOffset;
  }

  tensorNames(): string[] {
    return this.#inner.tensorNames();
  }

  tensors(): GgufTensorInfoObj[] {
    return this.#inner.tensors();
  }

  tensorInfo(name: string): GgufTensorInfoObj | null {
    return this.#inner.tensorInfo(name);
  }

  tensorBytes(name: string): Buffer | null {
    return this.#inner.tensorBytes(name);
  }

  metadataEntries(): GgufMetaEntry[] {
    return this.#inner.metadataEntries();
  }

  metadataRecord(): Record<string, string | number | boolean | null> {
    const rec: Record<string, string | number | boolean | null> = {};
    for (const e of this.#inner.metadataEntries()) {
      switch (e.kind) {
        case "u32":
        case "i32":
        case "u64":
        case "f32":
          rec[e.key] = Number(e.value);
          break;
        case "bool":
          rec[e.key] = e.value === "true";
          break;
        case "string":
          rec[e.key] = e.value;
          break;
        default:
          rec[e.key] = null;
          break;
      }
    }
    return rec;
  }
}

export class MmapFile {
  readonly #inner: NativeMmapFileHandle;

  private constructor(handle: NativeMmapFileHandle) {
    this.#inner = handle;
  }

  static open(path: string): MmapFile {
    return new MmapFile(native.NativeMmapFile.open(path));
  }

  get length(): number {
    return this.#inner.length;
  }

  get isEmpty(): boolean {
    return this.#inner.isEmpty;
  }

  readBytes(offset = 0, length?: number): Buffer {
    return this.#inner.readBytes(offset, length ?? null);
  }
}

export function buildSampleIndices(
  datasetLen: number,
  opts?: {
    sampler?: "sequential" | "philox_shuffle" | "distributed_shard";
    seed?: bigint | number;
    epoch?: bigint | number;
    worldSize?: number;
    rank?: number;
    shuffle?: boolean;
    dropLast?: boolean;
  },
): number[] {
  return native.ioBuildSampleIndices(
    datasetLen,
    opts?.sampler ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
    opts?.epoch === undefined ? null : BigInt(opts.epoch),
    opts?.worldSize ?? null,
    opts?.rank ?? null,
    opts?.shuffle ?? null,
    opts?.dropLast ?? null,
  );
}

export function parallelBatchIndices(
  datasetLen: number,
  opts?: {
    batchSize?: number;
    numWorkers?: number;
    dropLast?: boolean;
    sampler?: "sequential" | "philox_shuffle";
    seed?: bigint | number;
    epoch?: bigint | number;
  },
): number[][] {
  return native.ioParallelBatchIndices(
    datasetLen,
    opts?.batchSize ?? null,
    opts?.numWorkers ?? null,
    opts?.dropLast ?? null,
    opts?.sampler ?? null,
    opts?.seed === undefined ? null : BigInt(opts.seed),
    opts?.epoch === undefined ? null : BigInt(opts.epoch),
  );
}

export function mapParallelBatches(
  values: readonly number[],
  opts?: { scale?: number; offset?: number; batchSize?: number; numWorkers?: number },
): number[][] {
  return native.ioMapParallelBatches(
    [...values],
    opts?.scale ?? null,
    opts?.offset ?? null,
    opts?.batchSize ?? null,
    opts?.numWorkers ?? null,
  );
}

export function ioFormatCatalog(): IoFormatCatalog {
  return native.ioFormatCatalog();
}
