import { native, type NativeTensorHandle } from "./native.js";

const RAW_HANDLE = Symbol("synop.tensor.rawHandle");
const WRAP_TOKEN = Symbol("synop.tensor.wrapToken");

/**
 * Deterministic RAII Tensor backed by SynOP's pure-Rust `DenseTensor`.
 * Implements TC39 Explicit Resource Management (`using t = Tensor.zeros([2, 2])`).
 */
export class Tensor implements Disposable {
  readonly [RAW_HANDLE]: NativeTensorHandle;

  private constructor(handle: NativeTensorHandle, token: symbol) {
    if (token !== WRAP_TOKEN) {
      throw new TypeError("Tensor cannot be constructed directly; use Tensor.fromFloat32Array/zeros/ones");
    }
    this[RAW_HANDLE] = handle;
  }

  /** @internal */
  static _fromNative(handle: NativeTensorHandle): Tensor {
    return new Tensor(handle, WRAP_TOKEN);
  }

  static fromFloat32Array(data: Float32Array | readonly number[], shape: readonly number[]): Tensor {
    const f32 = data instanceof Float32Array ? data : Float32Array.from(data);
    return new Tensor(native.NativeTensor.fromFloat32Array(f32, [...shape]), WRAP_TOKEN);
  }

  static zeros(shape: readonly number[]): Tensor {
    return new Tensor(native.NativeTensor.zeros([...shape]), WRAP_TOKEN);
  }

  static ones(shape: readonly number[]): Tensor {
    return new Tensor(native.NativeTensor.ones([...shape]), WRAP_TOKEN);
  }

  get isDisposed(): boolean {
    return this[RAW_HANDLE].isDisposed;
  }

  get shape(): number[] {
    return this[RAW_HANDLE].shape;
  }

  get rank(): number {
    return this[RAW_HANDLE].rank;
  }

  get numel(): number {
    return this[RAW_HANDLE].numel;
  }

  get dtype(): string {
    return this[RAW_HANDLE].dtype;
  }

  toFloat32Array(): Float32Array {
    return this[RAW_HANDLE].toFloat32Array();
  }

  add(other: Tensor): Tensor {
    return new Tensor(this[RAW_HANDLE].add(other[RAW_HANDLE]), WRAP_TOKEN);
  }

  sub(other: Tensor): Tensor {
    return new Tensor(this[RAW_HANDLE].sub(other[RAW_HANDLE]), WRAP_TOKEN);
  }

  mul(other: Tensor): Tensor {
    return new Tensor(this[RAW_HANDLE].mul(other[RAW_HANDLE]), WRAP_TOKEN);
  }

  matmul(other: Tensor, transposeB = false): Tensor {
    return new Tensor(this[RAW_HANDLE].matmul(other[RAW_HANDLE], transposeB), WRAP_TOKEN);
  }

  softmax(): Tensor {
    return new Tensor(this[RAW_HANDLE].softmax(), WRAP_TOKEN);
  }

  dispose(): void {
    this[RAW_HANDLE].dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

/** @internal */
export function wrapNativeTensor(handle: NativeTensorHandle): Tensor {
  return Tensor._fromNative(handle);
}

/** @internal */
export function unwrapNativeTensor(tensor: Tensor): NativeTensorHandle {
  return tensor[RAW_HANDLE];
}
