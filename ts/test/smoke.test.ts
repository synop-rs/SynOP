import assert from "node:assert/strict";
import test from "node:test";

import {
  Tensor,
  abiVersion,
  coreOpCount,
  opschema,
  rl,
  targetBackends,
  version,
} from "../src/index.js";

test("SynOP Node-API v9 metadata matches SSOT generated opschema", () => {
  assert.equal(typeof version(), "string");
  assert.ok(version().length > 0);
  assert.equal(abiVersion(), opschema.SCHEMA_ABI_VERSION);
  assert.equal(coreOpCount(), opschema.CORE_OP_COUNT);
  assert.equal(coreOpCount(), 63);
  const backends = targetBackends().map((b) => b.toLowerCase());
  assert.ok(backends.includes("cuda"));
  assert.ok(backends.includes("cpu"));
});

test("Native Rust Tensor ops + Float32Array interop + TC39 Symbol.dispose RAII", () => {
  let leaked: Tensor;
  {
    using a = Tensor.fromFloat32Array(new Float32Array([1, 2, 3, 4]), [2, 2]);
    using b = Tensor.fromFloat32Array([5, 6, 7, 8], [2, 2]);
    assert.deepEqual(a.shape, [2, 2]);
    assert.equal(a.rank, 2);
    assert.equal(a.numel, 4);
    assert.equal(a.dtype, "float32");

    using c = a.add(b);
    assert.deepEqual(Array.from(c.toFloat32Array()), [6, 8, 10, 12]);

    using prod = a.matmul(b);
    assert.deepEqual(Array.from(prod.toFloat32Array()), [19, 22, 43, 50]);

    using sm = a.softmax();
    const smVals = sm.toFloat32Array();
    assert.ok(Math.abs((smVals[0] ?? 0) + (smVals[1] ?? 0) - 1.0) < 1e-5);
    assert.ok(Math.abs((smVals[2] ?? 0) + (smVals[3] ?? 0) - 1.0) < 1e-5);

    leaked = a;
    assert.equal(leaked.isDisposed, false);
  }

  // Deterministic disposal upon leaving `using` block!
  assert.equal(leaked.isDisposed, true);
  assert.throws(() => leaked.toFloat32Array(), /already been disposed/);
});

test("Layer 6 universal RL & OPD distillation losses execute natively from TypeScript", () => {
  const grpo = rl.grpoLoss([-1.0, -2.0], [-1.1, -1.9], [1.0, -1.0], {
    refLogprobs: [-1.05, -1.95],
    clipLow: 0.2,
    clipHigh: 0.2,
    klBeta: 0.04,
  });
  assert.ok(Number.isFinite(grpo.totalLoss));
  assert.ok(Number.isFinite(grpo.policyLoss));
  assert.ok(grpo.klLoss >= 0);

  const opd = rl.opdDivergenceLoss([-0.5, -1.2], [-0.4, -1.5]);
  assert.ok(Number.isFinite(opd));
});
