import assert from "node:assert/strict";
import test from "node:test";

import { hal } from "../src/index.js";

test("Layer 0 HAL: GPU arch profiles separate Hopper SM90, Blackwell DC SM100, and SM120", () => {
  const h100 = hal.gpuProfileFromSm(9, 0);
  const b200 = hal.gpuProfileFromSm(10, 0);
  const sm120 = hal.gpuProfileFromSm(12, 0);
  const cpu = hal.gpuProfileCpuDefault();

  assert.equal(h100.supportsWgmma, true);
  assert.equal(h100.supportsTcgen05Tmem, false);

  assert.equal(b200.supportsTcgen05Tmem, true);
  assert.equal(b200.supportsWgmma, false);
  assert.equal(hal.gpuProfileSupportsFa(10, 0, "fa4"), true);

  assert.equal(sm120.supportsSm120BlockScaledMma, true);
  assert.equal(sm120.supportsTcgen05Tmem, false);
  assert.equal(sm120.supportsWgmma, false);
  assert.equal(cpu.smArch, 0);

  const nvrtc = hal.resolveNvrtcTarget(120, 12, 4);
  assert.equal(nvrtc.clampedByToolkit, true);
  assert.ok(nvrtc.resolvedSm < 120);
});

test("Layer 0 HAL: CPU ISA, OS PAL, LaunchGrid, DeviceInfo, BLIS GEMM, WorkStealingDeque, NUMA & W^X", () => {
  const isa = hal.probeCpuIsa();
  assert.ok(isa.detectedIsa.length > 0 && isa.vectorWidthBytes >= 4);
  assert.ok(hal.osPageSize() >= 4096);
  assert.ok(hal.THP_THRESHOLD_BYTES > 0);
  assert.equal(hal.csprngBytes(16).length, 16);
  assert.equal(typeof hal.csprngU64(), "bigint");

  const confined = hal.joinConfinedPath("/tmp/synop_base", "weights/model.safetensors");
  assert.ok(confined.endsWith("weights/model.safetensors"));
  assert.throws(() => hal.joinConfinedPath("/tmp/synop_base", "../../etc/passwd"));

  const epoch = hal.forkEpochStamp();
  assert.equal(epoch.isValidInCurrentProcess, true);

  const lg = hal.validateLaunchGrid([4, 2, 1], [32, 1, 1], { sharedMemBytes: 1024 });
  assert.equal(lg.totalThreads, 256n);

  const cpuInfo = hal.cpuDeviceInfo(0);
  assert.equal(cpuInfo.kind, "cpu");
  assert.equal(hal.cpuSupportsNativeDtype("f32"), true);
  assert.ok(hal.enumerateDevices().length >= 1);
  assert.ok(hal.registryDeviceCount() >= 0);

  // BLIS GEMM on CPU
  const cMat = hal.blisGemmF32(2, 2, 2, [1, 2, 3, 4], [5, 6, 7, 8]);
  assert.deepEqual(Array.from(cMat), [19, 22, 43, 50]);
  assert.ok(hal.verifyDenormalGuard(true).includes("Flush"));

  // Chase-Lev WorkStealingDeque
  const dq = new hal.WorkStealingDeque(16);
  assert.equal(dq.isEmpty, true);
  dq.pushLocal(10n);
  dq.pushLocal(20n);
  dq.pushLocal(30n);
  assert.equal(dq.length, 3);
  assert.equal(dq.steal(), 10n);
  assert.equal(dq.popLocal(), 30n);
  assert.equal(dq.popLocal(), 20n);
  assert.equal(dq.isEmpty, true);

  // NUMA slab allocator & W^X JIT code buffer & ABI catalog
  const alloc = new hal.NumaSlabAllocator(0);
  assert.equal(alloc.numaNode, 0);
  const slab = alloc.probeAllocate(4096, { hugePolicy: "default", zeroInit: true });
  assert.ok(slab.byteLen >= 4096);

  const wx = hal.probeWxCodeBuffer(Buffer.from([0xc3]));
  assert.equal(wx.codeLen, 1);
  assert.ok(wx.mappedLen >= 4096);
  assert.equal(wx.isSealedExec, true);

  const abi = hal.halAbiCatalog();
  assert.ok(abi.cudaVtableBytes > 0 && abi.pjrtVtableBytes > 0 && abi.simdVtableBytes > 0);
});
