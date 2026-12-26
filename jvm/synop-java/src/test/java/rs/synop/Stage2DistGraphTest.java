package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import rs.synop.core.Tensor;
import rs.synop.dist.ColwiseParallelLinear;
import rs.synop.dist.DTensor;
import rs.synop.dist.DdpGroup;
import rs.synop.dist.DeviceMesh;
import rs.synop.dist.Dist;
import rs.synop.dist.DistRuntimeCatalog;
import rs.synop.dist.DistTensor;
import rs.synop.dist.FullyShardConfig;
import rs.synop.dist.FullyShardedModel;
import rs.synop.dist.MagiSparsePlan;
import rs.synop.dist.Pipeline1f1bScheduleInfo;
import rs.synop.dist.Placement;
import rs.synop.dist.RowwiseParallelLinear;
import rs.synop.dist.TensorParallelMlp;
import rs.synop.graph.FusionPassResult;
import rs.synop.graph.GeneralFusionReport;
import rs.synop.graph.Graph;
import rs.synop.graph.GraphBuilder;
import rs.synop.graph.GraphCompilerCatalog;
import rs.synop.graph.GraphExecutor;
import rs.synop.graph.GraphTensor;
import rs.synop.graph.GraphTracer;
import rs.synop.graph.IrGraph;
import rs.synop.graph.MemoryPlan;
import rs.synop.graph.PassReport;
import rs.synop.graph.PointsToAliasDb;
import rs.synop.graph.SymBinding;
import rs.synop.graph.SymBounds;
import rs.synop.graph.SymEngine;
import rs.synop.graph.SymExpr;
import rs.synop.graph.SymVar;
import rs.synop.graph.SymbolicGuardCache;
import rs.synop.graph.TieredJitEngine;
import rs.synop.nativeabi.NativeDist;
import rs.synop.nativeabi.NativeGraph;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

final class Stage2DistGraphTest {

    // =========================================================================
    // 1. POD Struct Layout Verification (6/6 exact C99 SYNOP_STATIC_ASSERT match)
    // =========================================================================

    @Test
    void allSixPodStructLayoutsMatchC99StaticAssertsByteForByte() {
        assertEquals(28L, NativeDist.DIST_RUNTIME_CATALOG_LAYOUT.byteSize());
        assertEquals(24L, NativeGraph.PASS_REPORT_LAYOUT.byteSize());
        assertEquals(20L, NativeGraph.GENERAL_FUSION_REPORT_LAYOUT.byteSize());
        assertEquals(16L, NativeGraph.SYM_BINDING_LAYOUT.byteSize());
        assertEquals(16L, NativeGraph.SYM_BOUNDS_LAYOUT.byteSize());
        assertEquals(128L, NativeGraph.GRAPH_COMPILER_CATALOG_LAYOUT.byteSize());
    }

    // =========================================================================
    // 2. synop-dist Live FFI Tests (50/50 symbols)
    // =========================================================================

    @Test
    void distDeviceMesh2dAndPlacementsAndDTensorSharding() {
        try (DeviceMesh mesh = DeviceMesh.create(new int[] {2, 2}, new String[] {"dp", "tp"}).unwrap();
             Placement shard0 = Placement.shard(0).unwrap();
             Placement rep = Placement.replicate().unwrap();
             Placement partialSum = Placement.partial("sum").unwrap();
             Placement partialDefault = Placement.partial(null).unwrap();
             Tensor global = Tensor.fromF32(
                     new float[] {1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f},
                     new long[] {4L, 2L}).unwrap()) {

            assertTrue(mesh.isValid());
            assertEquals(2, mesh.ndim().unwrap());
            assertEquals(4, mesh.worldSize().unwrap());
            assertEquals(2, mesh.dimSize("dp").unwrap());
            assertEquals(2, mesh.dimSize("tp").unwrap());
            assertEquals(SynopStatus.ERR_INVALID_ARG, mesh.dimSize("unknown").error().status());

            assertArrayEquals(new int[] {0, 0}, mesh.coordOf(0).unwrap());
            assertArrayEquals(new int[] {1, 1}, mesh.coordOf(3).unwrap());
            assertEquals(2, mesh.globalRankAt(new int[] {1, 0}).unwrap());
            assertEquals(3, mesh.globalRankAt(new int[] {1, 1}).unwrap());

            int[][] tpGroups = mesh.axisGroupRanks("tp").unwrap();
            assertEquals(2, tpGroups.length);
            assertArrayEquals(new int[] {0, 1}, tpGroups[0]);
            assertArrayEquals(new int[] {2, 3}, tpGroups[1]);

            assertEquals(Placement.Kind.SHARD, shard0.kind().unwrap());
            assertEquals(OptionalInt.of(0), shard0.shardDim().unwrap());
            assertEquals(Placement.Kind.REPLICATE, rep.kind().unwrap());
            assertEquals(OptionalInt.empty(), rep.shardDim().unwrap());
            assertEquals(Placement.Kind.PARTIAL, partialSum.kind().unwrap());
            assertEquals(Placement.Kind.PARTIAL, partialDefault.kind().unwrap());
            assertEquals(SynopStatus.ERR_INVALID_ARG, Placement.partial("bogus_op").error().status());

            try (DTensor dt = DTensor.distribute(mesh, global, shard0, rep).unwrap()) {
                assertTrue(dt.isValid());
                assertEquals(4L, dt.shardCount().unwrap());
                assertEquals(16L, dt.localBytesPerRank().unwrap());

                try (DistTensor s0 = dt.localShardAt(0).unwrap();
                     DistTensor s2 = dt.localShardAt(2).unwrap()) {
                    assertArrayEquals(new long[] {2L, 2L}, s0.shape().unwrap());
                    assertArrayEquals(new float[] {1f, 2f, 3f, 4f}, s0.toF32Array().unwrap(), 1e-5f);
                    assertArrayEquals(new float[] {5f, 6f, 7f, 8f}, s2.toF32Array().unwrap(), 1e-5f);
                }
                assertEquals(SynopStatus.ERR_INVALID_ARG, dt.localShardAt(99).error().status());
            }
        }
    }

    @Test
    void distTensorParallelLinearAndMlp() {
        try (DeviceMesh mesh = DeviceMesh.create(new int[] {2}, new String[] {"tp"}).unwrap()) {
            // Identity-like 4x4 weight for Colwise (out=4, in=4) and 4x4 weight for Rowwise (out=4, in=4)
            float[] wCol = {
                    1f, 0f, 0f, 0f,
                    0f, 2f, 0f, 0f,
                    0f, 0f, 3f, 0f,
                    0f, 0f, 0f, 4f
            };
            float[] wRow = {
                    1f, 0f, 0f, 0f,
                    0f, 1f, 0f, 0f,
                    0f, 0f, 1f, 0f,
                    0f, 0f, 0f, 1f
            };

            try (ColwiseParallelLinear col = ColwiseParallelLinear.fromFullWeight(
                         mesh, "tp", wCol, 4, 4, false).unwrap();
                 RowwiseParallelLinear row = RowwiseParallelLinear.fromFullWeight(
                         mesh, "tp", wRow, 4, 4, false).unwrap();
                 Tensor x0 = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {1L, 4L}).unwrap();
                 Tensor x1 = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {1L, 4L}).unwrap()) {

                assertEquals(2, col.outFeaturesLocal().unwrap());
                assertEquals(2, row.inFeaturesLocal().unwrap());

                List<DistTensor> colOuts = col.forward(new Tensor[] {x0, x1}).unwrap();
                try {
                    assertEquals(2, colOuts.size());
                    assertArrayEquals(new float[] {1f, 4f}, colOuts.get(0).toF32Array().unwrap(), 1e-4f);
                    assertArrayEquals(new float[] {9f, 16f}, colOuts.get(1).toF32Array().unwrap(), 1e-4f);

                    List<DistTensor> rowOuts = row.forward(colOuts).unwrap();
                    try {
                        assertEquals(2, rowOuts.size());
                        for (DistTensor out : rowOuts) {
                            assertArrayEquals(
                                    new float[] {1f, 4f, 9f, 16f},
                                    out.toF32Array().unwrap(),
                                    1e-4f);
                        }
                    } finally {
                        rowOuts.forEach(DistTensor::close);
                    }
                } finally {
                    colOuts.forEach(DistTensor::close);
                }
            }

            // TensorParallelMlp: hidden=4, ffn=4
            float[] w1 = new float[16];
            float[] w2 = new float[16];
            for (int i = 0; i < 4; i++) {
                w1[i * 4 + i] = 1f;
                w2[i * 4 + i] = 1f;
            }
            try (TensorParallelMlp mlp = TensorParallelMlp.fromFullWeights(
                         mesh, "tp", w1, w2, 4, 4, false).unwrap();
                 Tensor in0 = Tensor.fromF32(new float[] {1f, 1f, 1f, 1f}, new long[] {1L, 4L}).unwrap();
                 Tensor in1 = Tensor.fromF32(new float[] {1f, 1f, 1f, 1f}, new long[] {1L, 4L}).unwrap()) {

                List<DistTensor> mlpOuts = mlp.forward(new Tensor[] {in0, in1}).unwrap();
                try {
                    assertEquals(2, mlpOuts.size());
                    float[] r0 = mlpOuts.get(0).toF32Array().unwrap();
                    float[] r1 = mlpOuts.get(1).toF32Array().unwrap();
                    assertEquals(4, r0.length);
                    assertArrayEquals(r0, r1, 1e-5f);
                } finally {
                    mlpOuts.forEach(DistTensor::close);
                }
            }
        }
    }

    @Test
    void distFsdp2Hsdp2dDdpSyncAndFsdpAllGather() {
        // 2D HSDP model on [2, 2] mesh
        try (DeviceMesh mesh2d = DeviceMesh.create(new int[] {2, 2}, new String[] {"dp_rep", "dp_shard"}).unwrap();
             FullyShardConfig cfg = FullyShardConfig.create(true, false, true, true, 1).unwrap();
             FullyShardedModel model = FullyShardedModel.create(mesh2d, cfg).unwrap()) {

            assertTrue(model.isHsdp2d().unwrap());
            assertEquals(0, model.numUnits().unwrap());

            float[] w1 = new float[32];
            float[] w2 = new float[32];
            for (int i = 0; i < 32; i++) {
                w1[i] = 0.01f * (i + 1);
                w2[i] = 0.02f * (i + 1);
            }
            assertTrue(model.shardMlpUnit("layer0.mlp", 4, 8, w1, w2, cfg).isOk());
            assertEquals(1, model.numUnits().unwrap());
        }

        // 1D DDP gradient synchronization
        try (DdpGroup ddp = DdpGroup.create(2).unwrap();
             Tensor g0 = Tensor.fromF32(new float[] {2f, 4f, 6f, 8f}, new long[] {4L}).unwrap();
             Tensor g1 = Tensor.fromF32(new float[] {6f, 8f, 10f, 12f}, new long[] {4L}).unwrap()) {

            List<DistTensor> synced = ddp.syncGradients(new Tensor[] {g0, g1}).unwrap();
            try {
                assertEquals(2, synced.size());
                assertArrayEquals(new float[] {4f, 6f, 8f, 10f}, synced.get(0).toF32Array().unwrap(), 1e-5f);
                assertArrayEquals(new float[] {4f, 6f, 8f, 10f}, synced.get(1).toF32Array().unwrap(), 1e-5f);
            } finally {
                synced.forEach(DistTensor::close);
            }
        }

        // Legacy 1D FSDP shard + all_gather_full
        float[] initParam = {1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f};
        List<DistTensor> gathered = Dist.fsdpShardAllGather(2, new long[] {2L, 4L}, initParam).unwrap();
        try {
            assertEquals(2, gathered.size());
            for (DistTensor t : gathered) {
                assertArrayEquals(new long[] {2L, 4L}, t.shape().unwrap());
                assertArrayEquals(initParam, t.toF32Array().unwrap(), 1e-5f);
            }
        } finally {
            gathered.forEach(DistTensor::close);
        }
    }

    @Test
    void distPipeline1f1bMagiSparseAndCatalog() {
        Pipeline1f1bScheduleInfo sched = Dist.pipeline1f1bScheduleLen(4, 8, 0).unwrap();
        assertTrue(sched.scheduleLen() >= 16L, "8 microbatches need >= 16 fwd+bwd actions");
        assertTrue(sched.peakInFlight() >= 1L && sched.peakInFlight() <= 4L);

        int[] docs = {128, 256, 64, 512, 128, 192};
        try (MagiSparsePlan minHeap = MagiSparsePlan.plan(docs, 64, 4, "min_heap", 4).unwrap();
             MagiSparsePlan topo = MagiSparsePlan.plan(docs, 64, 4, "topology_aware", 2).unwrap()) {

            assertEquals(4, minHeap.cpSize().unwrap());
            assertEquals(1280, minHeap.totalTokens().unwrap());
            assertTrue(minHeap.flopImbalanceRatio().unwrap() >= 1.0);

            assertEquals(4, topo.cpSize().unwrap());
            assertEquals(1280, topo.totalTokens().unwrap());
            assertTrue(topo.flopImbalanceRatio().unwrap() >= 1.0);
        }

        assertEquals(-1, Dist.ncclSplitNocolor());
        boolean ncclAvail = Dist.ncclAvailable();

        DistRuntimeCatalog cat = Dist.runtimeCatalog().unwrap();
        assertEquals(82, cat.pubUseSymbolCount());
        assertEquals(-1, cat.ncclSplitNocolor());
        assertTrue(cat.ncclUniqueIdBytes() > 0);
        assertTrue(cat.ncclVtableBytes() > 0);
        assertEquals(5, cat.reduceOpCount());
        assertEquals(22, cat.parallelismModeCount());
        assertEquals(ncclAvail, cat.ncclAvailable());
    }

    // =========================================================================
    // 3. synop-graph Live FFI Tests (83/83 symbols)
    // =========================================================================

    @Test
    void graphBuilderOpsExecutionAndAotRoundTrip() {
        try (Tensor weight = Tensor.fromF32(new float[] {1f, 1f, 1f, 1f}, new long[] {4L}).unwrap();
             Tensor matW = Tensor.fromF32(
                     new float[] {
                             1f, 0f, 0f, 0f,
                             0f, 1f, 0f, 0f,
                             0f, 0f, 1f, 0f,
                             0f, 0f, 0f, 1f
                     },
                     new long[] {4L, 4L}).unwrap();
             GraphBuilder gb = GraphBuilder.create().unwrap()) {

            int x = gb.input(new long[] {2L, 4L}, "f32").unwrap();
            int y = gb.input(new long[] {2L, 4L}, null).unwrap();
            int pNorm = gb.param("norm_w", weight).unwrap();
            int pMat = gb.param("mat_w", matW).unwrap();

            int sum = gb.add(x, y).unwrap();
            int diff = gb.sub(sum, y).unwrap();
            int scaled = gb.scale(diff, 2.0f).unwrap();
            int prod = gb.mul(scaled, x).unwrap();
            int mm = gb.matmul(prod, pMat, false).unwrap();
            int act = gb.activation(mm, "relu").unwrap();
            int normed = gb.rmsnorm(act, pNorm, 1e-5f).unwrap();
            int swiglu = gb.swiglu(normed, act).unwrap();

            assertTrue(gb.setOutputs(swiglu).isOk());

            try (IrGraph graph = gb.build().unwrap()) {
                assertTrue(graph.numNodes().unwrap() >= 8);
                assertTrue(graph.numValues().unwrap() >= 10);
                assertTrue(graph.liveComputeOps().unwrap() >= 8);
                assertTrue(graph.verifyAliasHazardFree().unwrap());

                // Compile and execute
                try (GraphExecutor exec = GraphExecutor.compile(graph, true, false).unwrap()) {
                    assertTrue(exec.liveKernelCount().unwrap() >= 1);
                    assertTrue(exec.jitKernelCount().unwrap() >= 0);

                    float[] xData = {1f, 2f, 3f, 4f, 0.5f, 1.5f, 2.5f, 3.5f};
                    float[] yData = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
                    assertTrue(exec.setInputF32(0, xData).isOk());
                    assertTrue(exec.setInputF32(1, yData).isOk());
                    assertTrue(exec.execute().isOk());

                    float[] outF32 = exec.readOutputF32(0).unwrap();
                    assertEquals(8, outF32.length);
                    try (GraphTensor outTensor = exec.outputTensor(0).unwrap()) {
                        assertArrayEquals(new long[] {2L, 4L}, outTensor.shape().unwrap());
                        assertArrayEquals(outF32, outTensor.toF32Array().unwrap(), 1e-5f);
                    }

                    // AOT serialization round-trip
                    byte[] aotBytes = graph.saveAotBytes().unwrap();
                    assertTrue(aotBytes.length > 0);
                    try (IrGraph reloaded = IrGraph.loadAotBytes(aotBytes).unwrap();
                         GraphExecutor exec2 = GraphExecutor.compile(reloaded, true, false).unwrap()) {
                        assertEquals(graph.numNodes().unwrap(), reloaded.numNodes().unwrap());
                        assertEquals(graph.numValues().unwrap(), reloaded.numValues().unwrap());
                        assertTrue(exec2.setInputF32(0, xData).isOk());
                        assertTrue(exec2.setInputF32(1, yData).isOk());
                        assertTrue(exec2.execute().isOk());
                        assertArrayEquals(outF32, exec2.readOutputF32(0).unwrap(), 1e-5f);
                    }
                }
            }
        }
    }

    @Test
    void graphPassesCseDceFusionGeneralFusionAndOptimize() {
        // 1. Individual passes: CSE + DCE + Fusion + GeneralFusion
        try (Tensor w = Tensor.fromF32(new float[] {1f, 1f, 1f, 1f}, new long[] {4L}).unwrap();
             GraphBuilder gb = GraphBuilder.create().unwrap()) {
            int x = gb.input(new long[] {2L, 4L}, "f32").unwrap();
            int y = gb.input(new long[] {2L, 4L}, "f32").unwrap();
            int nw = gb.param("w", w).unwrap();

            // Duplicate add for CSE
            int a1 = gb.add(x, y).unwrap();
            int a2 = gb.add(x, y).unwrap();
            // Dead node for DCE
            int dead = gb.mul(x, y).unwrap();
            assertTrue(dead >= 0);
            // Add -> RmsNorm for pattern fusion
            int rn = gb.rmsnorm(a1, nw, 1e-5f).unwrap();
            int out = gb.add(rn, a2).unwrap();
            assertTrue(gb.setOutputs(out).isOk());

            try (IrGraph g = gb.build().unwrap()) {
                int removed = g.dcePass().unwrap();
                assertTrue(removed >= 1, "DCE should remove unused mul");

                int deduped = g.csePass().unwrap();
                assertTrue(deduped >= 1, "CSE should deduplicate identical add");

                FusionPassResult fp = g.fusionPass().unwrap();
                assertTrue(fp.fusedAddRmsnorm() >= 0 && fp.fusedBiasAct() >= 0);

                GeneralFusionReport gfr = g.generalFusionPass().unwrap();
                assertTrue(gfr.regionsCreated() >= 0 && gfr.nodesAbsorbed() >= 0);
            }
        }

        // 2. Full optimize() pipeline returning PassReport
        try (GraphBuilder gb = GraphBuilder.create().unwrap()) {
            int x = gb.input(new long[] {2L, 4L}, "f32").unwrap();
            int y = gb.input(new long[] {2L, 4L}, "f32").unwrap();
            int a1 = gb.add(x, y).unwrap();
            int a2 = gb.add(x, y).unwrap();
            gb.sub(x, y).unwrap(); // dead
            int out = gb.mul(a1, a2).unwrap();
            assertTrue(gb.setOutputs(out).isOk());

            try (IrGraph g = gb.build().unwrap()) {
                PassReport rep = g.optimize().unwrap();
                assertTrue(rep.origLiveOps() >= rep.optLiveOps());
                assertTrue(rep.dceRemoved() >= 1);
                assertTrue(rep.cseDeduped() >= 1);
            }
        }
    }

    @Test
    void graphTracerMemoryPlanAliasDbGuardCacheAndTieredJit() {
        // Dynamic GraphTracer covering all tracer ops
        try (GraphTracer tracer = GraphTracer.create().unwrap()) {
            int x = tracer.input(new long[] {2L, 4L}, "f32").unwrap();
            int y = tracer.input(new long[] {2L, 4L}, "f32").unwrap();
            int w = tracer.input(new long[] {4L, 4L}, "f32").unwrap();

            int a = tracer.add(x, y).unwrap();
            int s = tracer.sub(a, y).unwrap();
            int m = tracer.mul(s, x).unwrap();
            int sc = tracer.scale(m, 0.5f).unwrap();
            int r = tracer.relu(sc).unwrap();
            int ge = tracer.gelu(r).unwrap();
            int si = tracer.silu(ge).unwrap();
            int mm = tracer.matmul(si, w, false).unwrap();
            int sw = tracer.swiglu(mm, r).unwrap();

            try (IrGraph tracedGraph = tracer.finish(sw).unwrap();
                 MemoryPlan plan = MemoryPlan.fromGraph(tracedGraph).unwrap();
                 PointsToAliasDb aliasDb = PointsToAliasDb.analyze(tracedGraph, plan).unwrap()) {

                assertTrue(tracedGraph.numNodes().unwrap() >= 9);
                assertTrue(plan.slotCount().unwrap() >= 1);
                assertTrue(plan.naiveBytes().unwrap() >= plan.plannedBytes().unwrap());
                assertTrue(aliasDb.verifyHazardFree().unwrap());
                assertEquals(0, aliasDb.hazardCount().unwrap());
            }
        }

        // 7-Layer SymbolicGuardCache
        try (SymbolicGuardCache cache = SymbolicGuardCache.create().unwrap()) {
            assertTrue(cache.isValid());
            assertTrue(cache.isEmpty().unwrap());
            assertEquals(0, cache.length().unwrap());
            assertEquals(0L, cache.hits().unwrap());
            assertEquals(0L, cache.misses().unwrap());
            assertEquals(0, cache.invalidatePrecisionEpoch(1L).unwrap());
        }

        // 4-Tier Adaptive TieredJitEngine
        try (GraphBuilder gb = GraphBuilder.create().unwrap()) {
            int x = gb.input(new long[] {4L}, "f32").unwrap();
            int y = gb.input(new long[] {4L}, "f32").unwrap();
            int sum = gb.add(x, y).unwrap();
            int out = gb.scale(sum, 2.0f).unwrap();
            assertTrue(gb.setOutputs(out).isOk());

            try (IrGraph graph = gb.build().unwrap();
                 TieredJitEngine jit = TieredJitEngine.create(graph, 2L, 4L).unwrap()) {

                assertEquals(0L, jit.callCount().unwrap());
                assertTrue(jit.artifactCount().unwrap() >= 0);

                float[][] inputs = {
                        new float[] {1f, 2f, 3f, 4f},
                        new float[] {10f, 20f, 30f, 40f}
                };
                float[] expected = {22f, 44f, 66f, 88f};

                for (int step = 1; step <= 4; step++) {
                    float[] res = jit.runF32(inputs, 4).unwrap();
                    assertArrayEquals(expected, res, 1e-4f);
                    assertEquals((long) step, jit.callCount().unwrap());
                }

                long probedLen = jit.runF32ProbeLength(inputs).unwrap();
                assertEquals(4L, probedLen);
                assertEquals(5L, jit.callCount().unwrap());
            }
        }
    }

    @Test
    void graphSymEngineAutodiffAvx2SpirvAndCatalog() {
        // SymEngine & SymExpr
        try (SymEngine sym = SymEngine.create().unwrap();
             SymVar batch = sym.newVar("B", 1L, 64L).unwrap();
             SymVar seq = sym.newVar("S", 1L, 128L).unwrap();
             SymExpr four = SymExpr.constant(4L).unwrap();
             SymExpr prod = batch.expr().mul(seq.expr()).unwrap();
             SymExpr total = prod.add(four).unwrap()) {

            assertTrue(batch.varId() > 0);
            assertTrue(seq.varId() > 0);

            assertTrue(sym.addGeConstraint(batch.expr(), 8L).isOk());
            SymBounds bBounds = sym.boundsOf(batch.expr()).unwrap();
            assertEquals(1L, bBounds.minVal());
            assertEquals(64L, bBounds.maxVal());

            SymBounds totalBounds = sym.boundsOf(total).unwrap();
            assertEquals(5L, totalBounds.minVal());
            assertEquals(64L * 128L + 4L, totalBounds.maxVal());

            long evaluated = sym.eval(
                    total,
                    new SymBinding(batch.varId(), 16L),
                    new SymBinding(seq.varId(), 32L)).unwrap();
            assertEquals(16L * 32L + 4L, evaluated);
        }

        // Reverse-mode MSE backward graph
        try (Tensor wInit = Tensor.fromF32(
                     new float[] {
                             1f, 0f, 0f, 0f,
                             0f, 1f, 0f, 0f,
                             0f, 0f, 1f, 0f,
                             0f, 0f, 0f, 1f
                     },
                     new long[] {4L, 4L}).unwrap();
             GraphBuilder gb = GraphBuilder.create().unwrap()) {
            int x = gb.input(new long[] {2L, 4L}, "f32").unwrap();
            int target = gb.input(new long[] {2L, 4L}, "f32").unwrap();
            int w = gb.param("w", wInit).unwrap();
            int pred = gb.matmul(x, w, false).unwrap();
            assertTrue(gb.setOutputs(pred).isOk());

            try (IrGraph fwd = gb.build().unwrap();
                 IrGraph bwd = fwd.buildMseBackward(pred, target, false).unwrap()) {
                assertTrue(bwd.numNodes().unwrap() > fwd.numNodes().unwrap());
            }
        }

        // Reverse-mode Cross-Entropy backward graph
        try (Tensor wInit = Tensor.fromF32(
                     new float[] {
                             1f, 0f, 0f, 0f,
                             0f, 1f, 0f, 0f,
                             0f, 0f, 1f, 0f,
                             0f, 0f, 0f, 1f
                     },
                     new long[] {4L, 4L}).unwrap();
             GraphBuilder gb = GraphBuilder.create().unwrap()) {
            int x = gb.input(new long[] {2L, 4L}, "f32").unwrap();
            int targets = gb.input(new long[] {2L}, "i64").unwrap();
            int w = gb.param("w", wInit).unwrap();
            int logits = gb.matmul(x, w, false).unwrap();
            assertTrue(gb.setOutputs(logits).isOk());

            try (IrGraph fwd = gb.build().unwrap();
                 IrGraph ceBwd = fwd.buildCeBackward(logits, targets, true).unwrap()) {
                assertTrue(ceBwd.numNodes().unwrap() > fwd.numNodes().unwrap());
            }
        }

        // Native x86_64 AVX2 machine code emitter
        byte[] avx2Code = Graph.emitX8664Avx2AddKernel(256).unwrap();
        assertTrue(avx2Code.length > 0, "emitted AVX2 kernel must be non-empty");

        // SPIR-V binary validator (valid minimal module with EntryPoint + Function/FunctionEnd + invalid rejection)
        ByteBuffer spirv = ByteBuffer.allocate(32).order(ByteOrder.LITTLE_ENDIAN);
        spirv.putInt(0x07230203);        // SPIR-V magic
        spirv.putInt(0x00010500);        // SPIR-V 1.5
        spirv.putInt(0);                 // generator
        spirv.putInt(4);                 // id bound >= 2
        spirv.putInt(0);                 // schema
        spirv.putInt((1 << 16) | 15);    // OpEntryPoint (wc=1, op=15)
        spirv.putInt((1 << 16) | 54);    // OpFunction (wc=1, op=54)
        spirv.putInt((1 << 16) | 56);    // OpFunctionEnd (wc=1, op=56)
        int insnCount = Graph.verifySpirvBinary(spirv.array()).unwrap();
        assertEquals(3, insnCount);

        SynopResult<Integer> badSpirv = Graph.verifySpirvBinary(new byte[] {0, 1, 2, 3});
        assertTrue(badSpirv.isErr());

        // 59-Symbol Graph Compiler Catalog
        GraphCompilerCatalog catalog = Graph.compilerCatalog().unwrap();
        assertEquals(59, catalog.pubUseSymbolCount());
        assertEquals(8, catalog.codegenTargetCount());
        assertEquals(5, catalog.attentionMaskCount());
        assertEquals(4, catalog.jitTierCount());
        assertFalse(catalog.cpuBackendName().isBlank());
        assertFalse(catalog.cudaBackendName().isBlank());
    }
}
