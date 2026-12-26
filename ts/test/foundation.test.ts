import assert from "node:assert/strict";
import test from "node:test";

import { dtype, opschema } from "../src/index.js";

test("Foundation #1: all 34 ScalarDTypes, softfloat roundtrip, cast classification", () => {
  const names = dtype.allDTypeNames();
  assert.equal(names.length, 34);
  assert.ok(names.includes("float32"));
  assert.ok(names.includes("bfloat16"));
  assert.ok(names.includes("float8_e4m3fn"));

  const f32 = dtype.dtypeInfo("f32");
  assert.equal(f32.bitWidth, 32);
  assert.equal(f32.byteSize, 4);
  assert.equal(f32.isFloating, true);

  const fp8 = dtype.dtypeInfo("f8_e4m3fn");
  assert.equal(fp8.isFp8, true);
  assert.equal(fp8.byteSize, 1);

  assert.ok(dtype.classifyCast("bf16", "f32").length > 0);

  const spec = dtype.floatSpecInfo("f8_e4m3fn");
  assert.equal(spec.totalBits, 8);
  assert.equal(spec.expBits, 4);
  assert.equal(spec.mantissaBits, 3);

  const rt = dtype.softfloatRoundtripF32("bf16", [1.0, -2.5, 0.25], "rne");
  assert.equal(rt.length, 3);
  assert.ok(Math.abs((rt[0] ?? 0) - 1.0) < 1e-4);
  assert.ok(Math.abs((rt[1] ?? 0) - -2.5) < 1e-4);
});

test("Foundation #1: all 26 QuantSchemes, block quant/dequant/dot, alignment, BitPacked1, FP8/FP4, Philox", () => {
  const schemes = dtype.allQuantSchemes();
  assert.equal(schemes.length, 26);
  assert.ok(schemes.includes("gguf_q4_0"));
  assert.ok(schemes.includes("nvfp4_e2m1"));

  const qspec = dtype.quantBlockSpec("gguf_q4_0");
  assert.equal(qspec.blockElements, 32);
  assert.equal(qspec.dataBlockBytes, 18);

  const vals = new Float32Array(32).fill(0.5);
  const { data, scales } = dtype.quantizeBlockF32("gguf_q4_0", vals);
  const deq = dtype.dequantizeBlockF32("gguf_q4_0", data, scales, 32);
  assert.equal(deq.length, 32);
  assert.ok(Math.abs((deq[0] ?? 0) - 0.5) < 0.1);

  const rhs = new Float32Array(32).fill(2.0);
  const dot = dtype.quantizedDotF32("gguf_q4_0", data, scales, rhs);
  assert.ok(Math.abs(dot - 32.0) < 2.0);

  const verdict = dtype.validateQuantSlice("gguf_q4_0", 0, 64, true);
  assert.equal(verdict.kind, "zero_copy_aligned");

  // BitPacked1
  const bp = dtype.packBitpacked1([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0], 0.5);
  assert.equal(bp.activeCount, 4);
  const unpacked = dtype.unpackBitpacked1(bp.words, 8);
  assert.deepEqual(Array.from(unpacked), [1, 0, 1, 1, 0, 0, 0, 1]);
  assert.deepEqual(dtype.iterActiveBits(0b10110n), [1, 2, 4]);

  // Surrogate gradient & FP8/NVFP4 scaling & FP4 x2
  assert.ok(dtype.surrogateGrad("fast_sigmoid", 0.0, { alpha: 4.0 }) > 0);
  assert.ok(dtype.computeFp8Scale(10.0, "f8_e4m3fn") > 0);
  const nv = dtype.computeNvfp4TwoLevelScales(10.0, 5.0);
  assert.ok(nv.globalScale > 0);
  assert.ok(Math.abs(dtype.reduceAmaxHistory([1.0, 4.0, 2.0], "max") - 4.0) < 1e-6);

  const fp4 = dtype.encodeFp4E2m1X2([0.5, -1.5, 2.0, 0.0]);
  const fp4Dec = dtype.decodeFp4E2m1X2(fp4);
  assert.equal(fp4Dec.length, 4);
  assert.ok(Math.abs((fp4Dec[1] ?? 0) - -1.5) < 1e-4);

  // Dense byte cast (f32 -> bf16 -> f32)
  const srcF32 = new Float32Array([1.5, -3.0]);
  const srcBuf = Buffer.from(srcF32.buffer, srcF32.byteOffset, srcF32.byteLength);
  const bf16Buf = dtype.castDenseBytes(srcBuf, "f32", "bf16");
  assert.equal(bf16Buf.length, 4);
  const backBuf = dtype.castDenseBytes(bf16Buf, "bf16", "f32");
  const backF32 = new Float32Array(backBuf.buffer, backBuf.byteOffset, backBuf.byteLength / 4);
  assert.ok(Math.abs((backF32[0] ?? 0) - 1.5) < 1e-2);

  // L0 Philox determinism & domain separation
  const blk1 = dtype.philox4x32Block(42n, dtype.RngDomain.WEIGHT_INIT, 0n);
  const blk2 = dtype.philox4x32Block(42n, dtype.RngDomain.WEIGHT_INIT, 0n);
  const blkOther = dtype.philox4x32Block(42n, dtype.RngDomain.DROPOUT, 0n);
  assert.deepEqual(blk1, blk2);
  assert.notDeepEqual(blk1, blkOther);

  const r1 = new dtype.PhiloxRng(123n, dtype.RngDomain.DIFFUSION_INIT);
  const r2 = new dtype.PhiloxRng(123n, dtype.RngDomain.DIFFUSION_INIT);
  assert.deepEqual(Array.from(r1.nextUniformF32(4)), Array.from(r2.nextUniformF32(4)));
  assert.equal(r1.nextNormalF32(4).length, 4);
});

test("Foundation #2: live .rodata CoreOpTableView matches SSOT 63 ops, numeric policy, meta inference & CompileContext", () => {
  const ops = opschema.listOps();
  assert.equal(ops.length, opschema.CORE_OP_COUNT);
  assert.equal(opschema.TOTAL_DEFINED_CORE_OPS, opschema.CORE_OP_COUNT);

  const mm = opschema.getOp(opschema.OpCode.MATMUL);
  assert.equal(mm.qualifiedName, "core::matmul");
  assert.equal(opschema.getOpByName("core::matmul").opcode, opschema.OpCode.MATMUL);

  const pol = opschema.getNumericPolicy(opschema.OpCode.MATMUL);
  assert.ok(pol.fwdAccumDtype.length > 0);

  const inferred = opschema.inferCoreOpMeta(
    opschema.OpCode.MATMUL,
    [
      [2, 3],
      [3, 4],
    ],
    ["f32", "f32"],
  );
  assert.equal(inferred.length, 1);
  assert.deepEqual(inferred[0]?.dims, [2, 4]);

  const cc = opschema.checkCompileContext({
    stance: "default",
    execMode: "eager",
    sdpaPref: "auto",
    flushDenormals: false,
    frameCount: 0,
    accumCount: 0,
  });
  assert.equal(cc.allowsRecompile, true);
  assert.equal(cc.isLazy, false);
});
