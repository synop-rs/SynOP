import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Tensor, tensor, io } from "../src/index.js";

function assertClose(actual: number, expected: number, tol = 1e-3, msg?: string): void {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${msg ?? "value"}: expected ${expected} ± ${tol}, got ${actual}`,
  );
}

describe("Layer 2: synop-tensor", () => {
  it("runs einsum, spec parsing, meta & exact linear algebra decompositions", () => {
    const spec = tensor.parseEinsumSpec("ij,jk->ik", [2, 2]);
    assert.deepEqual(spec.inputs, ["ij", "jk"]);
    assert.equal(spec.output, "ik");

    const strides = tensor.contiguousShapeStrides([2, 3, 4]);
    assert.deepEqual(strides.strides, [12, 4, 1]);

    using a = Tensor.fromFloat32Array([4, 1, 1, 3], [2, 2]);
    const meta = tensor.tensorMeta(a);
    assert.equal(meta.rank, 2);
    assert.equal(meta.numel, 4);
    assert.equal(meta.isContiguous, true);

    using b = Tensor.fromFloat32Array([1, 2], [2, 1]);
    using ab = tensor.einsum("ij,jk->ik", [a, b]);
    assert.deepEqual(Array.from(ab.toFloat32Array()), [6, 7]);

    // Cholesky, LU, QR, Eigh, SVD, Solve, Inv, Det, Slogdet
    using chol = tensor.cholesky(a, false);
    assertClose(chol.toFloat32Array()[0]!, 2.0, 1e-4);

    const luRes = tensor.lu(a);
    using lMat = luRes.l;
    using uMat = luRes.u;
    assert.equal(luRes.p.length, 2);
    assert.deepEqual(lMat.shape, [2, 2]);
    assert.deepEqual(uMat.shape, [2, 2]);

    const qrRes = tensor.qr(a);
    using qMat = qrRes.q;
    using rMat = qrRes.r;
    assert.deepEqual(qMat.shape, [2, 2]);
    assert.deepEqual(rMat.shape, [2, 2]);

    const eigRes = tensor.eigh(a);
    using evals = eigRes.eigenvalues;
    using evecs = eigRes.eigenvectors;
    assert.equal(evals.numel, 2);
    assert.deepEqual(evecs.shape, [2, 2]);

    const svdRes = tensor.svd(a);
    using uSvd = svdRes.u;
    using sSvd = svdRes.s;
    using vtSvd = svdRes.vt;
    assert.equal(uSvd.numel, 4);
    assert.equal(sSvd.numel, 2);
    assert.equal(vtSvd.numel, 4);

    assertClose(tensor.det(a), 11.0, 1e-4);
    const sl = tensor.slogdet(a);
    assertClose(sl.sign, 1.0, 1e-5);
    assertClose(sl.logabsdet, Math.log(11.0), 1e-4);

    using xSol = tensor.solve(a, b);
    // [4,1;1,3] * [1/11, 7/11]^T = [1, 2]^T
    assertClose(xSol.toFloat32Array()[0]!, 1 / 11, 1e-4);
    assertClose(xSol.toFloat32Array()[1]!, 7 / 11, 1e-4);

    using aInv = tensor.inv(a);
    using eye = a.matmul(aInv);
    assertClose(eye.toFloat32Array()[0]!, 1.0, 1e-4);
    assertClose(eye.toFloat32Array()[3]!, 1.0, 1e-4);

    assert.ok(tensor.matrixNorm(a) > 0);
    assert.ok(tensor.nuclearNorm(a) > 0);
    assert.ok(tensor.cond(a) >= 1.0);

    const sqrtRes = tensor.matrixSqrtSpd(a);
    using sq = sqrtRes.sqrt;
    using isq = sqrtRes.invSqrt;
    using recon = sq.matmul(sq);
    assertClose(recon.toFloat32Array()[0]!, 4.0, 1e-3);
    assert.equal(isq.numel, 4);

    using ns = tensor.newtonSchulzOrthogonalize(a, 5);
    assert.deepEqual(ns.shape, [2, 2]);

    // Krylov CG & GMRES + Hutchinson trace
    using bVec = Tensor.fromFloat32Array([1, 2], [2]);
    const cg = tensor.solveCg(a, bVec, { maxIters: 50, rtol: 1e-6 });
    using cgSol = cg.solution;
    assertClose(cgSol.toFloat32Array()[0]!, 1 / 11, 1e-3);
    assert.ok(cg.relResidual < 1e-4);

    const gm = tensor.solveGmres(a, bVec, { restartM: 8, maxIters: 50, rtol: 1e-6 });
    using gmSol = gm.solution;
    assertClose(gmSol.toFloat32Array()[1]!, 7 / 11, 1e-3);

    const tr = tensor.hutchinsonTrace(a, { numSamples: 128, seed: 7n });
    assertClose(tr, 7.0, 1.5);

    const telem = tensor.linalgTelemetryCounters();
    assert.equal(typeof telem.cusolverHandleCreates, "bigint");
  });

  it("runs sparse CSR/COO/CSC/BSR matrices & spatial/graph primitives", () => {
    using dense = Tensor.fromFloat32Array([1, 0, 2, 0, 3, 0], [2, 3]);
    const csr = tensor.CsrMatrix.fromDense(dense);
    assert.equal(csr.nnz, 3);
    assert.deepEqual(csr.shape, [2, 3]);
    using rhs = Tensor.fromFloat32Array([1, 2, 3], [3, 1]);
    using spOut = csr.spmm(rhs);
    assert.deepEqual(Array.from(spOut.toFloat32Array()), [7, 6]);

    const coo = new tensor.CooMatrix(2, 3, [0, 0, 1], [0, 2, 1], [1, 2, 3]);
    assert.equal(coo.nnz, 3);
    const csc = tensor.CscMatrix.fromCsr(coo.toCsr());
    using cscOut = csc.spmm(rhs);
    assert.deepEqual(Array.from(cscOut.toFloat32Array()), [7, 6]);

    const bsr = new tensor.BsrMatrix(1, 1, 2, 2, [0, 1], [0], [1, 0, 0, 2]);
    using bsrX = Tensor.fromFloat32Array([3, 4], [2, 1]);
    using bsrY = bsr.spmm(bsrX);
    assert.deepEqual(Array.from(bsrY.toFloat32Array()), [3, 8]);

    // Spatial KNN, radius search, ball query, FPS, scatter reduce/softmax
    using pts = Tensor.fromFloat32Array([0, 0, 1, 0, 0, 2, 5, 5], [4, 2]);
    using q = Tensor.fromFloat32Array([0.1, 0.1], [1, 2]);
    const knn = tensor.knnSearch(pts, q, 2);
    assert.deepEqual(knn.indices[0], [0, 1]);

    const rad = tensor.radiusSearch(pts, q, 1.5);
    assert.ok(rad.length >= 2);
    const bq = tensor.ballQuery(pts, q, 1.5, 4);
    assert.ok(bq[0]!.length >= 2);
    const fps = tensor.farthestPointSampling(pts, 3, 0);
    assert.equal(fps.length, 3);
    assert.equal(fps[0], 0);
    assert.equal(fps[1], 3);

    using src = Tensor.fromFloat32Array([1, 2, 3, 4, 5, 6], [3, 2]);
    using red = tensor.scatterReduce(src, [0, 1, 0], 2, "sum");
    assert.deepEqual(Array.from(red.toFloat32Array()), [6, 8, 3, 4]);

    using logits = Tensor.fromFloat32Array([0, 0, 1], [3, 1]);
    using ssm = tensor.scatterSoftmax(logits, [0, 0, 1], 2);
    assertClose(ssm.toFloat32Array()[0]!, 0.5, 1e-4);
    assertClose(ssm.toFloat32Array()[2]!, 1.0, 1e-4);
  });
});

describe("Layer 2: synop-io", () => {
  it("roundtrips Safetensors v1 in-memory & on disk + MmapFile", () => {
    using w = Tensor.fromFloat32Array([1.5, -2.5, 3.0, 4.25], [2, 2]);
    using b = Tensor.fromFloat32Array([0.1, 0.2], [2]);

    const buf = io.serializeSafetensors({ weight: w, bias: b }, { format: "synop-ts" });
    assert.ok(buf.length > 32);

    const decoded = io.deserializeSafetensors(buf);
    assert.deepEqual(Object.keys(decoded).sort(), ["bias", "weight"]);
    assert.deepEqual(Array.from(decoded["weight"]!.toFloat32Array()), [1.5, -2.5, 3.0, 4.25]);
    assert.deepEqual(decoded["bias"]!.shape, [2]);
    for (const t of Object.values(decoded)) t.dispose();

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "synop-ts-io-"));
    try {
      const stPath = path.join(tmpDir, "model.safetensors");
      io.saveSafetensors(stPath, { weight: w, bias: b }, { format: "synop-ts" });
      const loaded = io.loadSafetensors(stPath);
      assert.deepEqual(Array.from(loaded["weight"]!.toFloat32Array()), [1.5, -2.5, 3.0, 4.25]);
      for (const t of Object.values(loaded)) t.dispose();

      // Zero-copy OS MmapFile
      const mm = io.MmapFile.open(stPath);
      assert.equal(mm.length, buf.length);
      assert.equal(mm.isEmpty, false);
      const head = mm.readBytes(0, 8);
      assert.equal(head.length, 8);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("writes & parses GGUF v3 binaries and runs Parallel DataLoader samplers", () => {
    assert.equal(io.GGML_TYPES.f32, 0);
    assert.ok(io.ggmlTypeToStorageFormat(io.GGML_TYPES.q40) !== null);
    assert.equal(io.ggmlTensorByteLen(io.GGML_TYPES.f32, 16), 64);

    const writer = new io.GgufWriter();
    writer.addMetaStr("general.architecture", "synop-demo");
    writer.addMetaU32("demo.layers", 4);
    writer.addMetaF32("demo.eps", 1e-5);
    writer.addMetaBool("demo.causal", true);
    using w = Tensor.fromFloat32Array([1, 2, 3, 4], [2, 2]);
    writer.addDenseTensor("blk.0.weight", w);
    const ggufBytes = writer.finishBytes();

    const parsed = io.GgufFile.parse(ggufBytes);
    assert.equal(parsed.version, 3);
    assert.deepEqual(parsed.tensorNames(), ["blk.0.weight"]);
    const info = parsed.tensorInfo("blk.0.weight");
    assert.ok(info !== null);
    assert.equal(info.byteLen, 16);
    const rawTensor = parsed.tensorBytes("blk.0.weight");
    assert.ok(rawTensor !== null && rawTensor.length === 16);
    const meta = parsed.metadataRecord();
    assert.equal(meta["general.architecture"], "synop-demo");
    assert.equal(meta["demo.layers"], 4);
    assert.equal(meta["demo.causal"], true);

    // Samplers & Parallel DataLoader
    const seq = io.buildSampleIndices(6, { sampler: "sequential" });
    assert.deepEqual(seq, [0, 1, 2, 3, 4, 5]);
    const shuf = io.buildSampleIndices(6, { sampler: "philox_shuffle", seed: 99n, epoch: 1n });
    assert.deepEqual([...shuf].sort((a, b) => a - b), [0, 1, 2, 3, 4, 5]);

    const batches = io.parallelBatchIndices(10, { batchSize: 4, numWorkers: 2 });
    assert.deepEqual(batches, [
      [0, 1, 2, 3],
      [4, 5, 6, 7],
      [8, 9],
    ]);

    const mapped = io.mapParallelBatches([1, 2, 3, 4], { scale: 2, offset: 1, batchSize: 2 });
    assert.deepEqual(mapped, [
      [3, 5],
      [7, 9],
    ]);
  });
});
