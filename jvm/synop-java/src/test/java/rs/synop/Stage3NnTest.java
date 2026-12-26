package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import rs.synop.compute.Compute;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeNn;
import rs.synop.nn.AttentionModules.HybridBlock;
import rs.synop.nn.AttentionModules.KvCompressor;
import rs.synop.nn.AttentionModules.LinearAttention;
import rs.synop.nn.AttentionModules.LoopedBlock;
import rs.synop.nn.AttentionModules.MultiHeadAttention;
import rs.synop.nn.AttentionModules.SparseAttention;
import rs.synop.nn.AttentionModules.UniversalAttention;
import rs.synop.nn.CoreLayers.Embedding;
import rs.synop.nn.CoreLayers.Linear;
import rs.synop.nn.CoreLayers.PortFusion;
import rs.synop.nn.CoreLayers.RmsNorm;
import rs.synop.nn.CoreLayers.RunningNormStats;
import rs.synop.nn.CoreLayers.Sequential;
import rs.synop.nn.CoreLayers.UnaryModule;
import rs.synop.nn.DiffusionModules.DiTBlock;
import rs.synop.nn.DiffusionModules.DiscreteDiffusion;
import rs.synop.nn.DiffusionModules.MtpDepthHead;
import rs.synop.nn.DiffusionModules.NoiseFlowScheduler;
import rs.synop.nn.DiffusionModules.SpeculativeDrafter;
import rs.synop.nn.DiffusionModules.VerifyScheduler;
import rs.synop.nn.DiffusionStepConfig;
import rs.synop.nn.EmbodiedData.ActionDynamics;
import rs.synop.nn.EmbodiedData.ActionHead;
import rs.synop.nn.EmbodiedData.DataLoader;
import rs.synop.nn.EmbodiedData.TensorDataset;
import rs.synop.nn.GnnModules.GcnConv;
import rs.synop.nn.GnnModules.GraphBatch;
import rs.synop.nn.GnnModules.GraphLayer;
import rs.synop.nn.LlamaConfig;
import rs.synop.nn.LlamaModels.KvCache;
import rs.synop.nn.LlamaModels.LlamaBlock;
import rs.synop.nn.LlamaModels.LlamaModel;
import rs.synop.nn.LlamaModels.QuantizedLinearQ40;
import rs.synop.nn.LlamaModels.QuantizedLlama;
import rs.synop.nn.MaskedDiffusionElbo;
import rs.synop.nn.MoeModules.AuxBias;
import rs.synop.nn.MoeModules.LatentProjector;
import rs.synop.nn.MoeModules.MoeLayer;
import rs.synop.nn.MoeModules.MoeRouter;
import rs.synop.nn.MoeModules.SharedExpert;
import rs.synop.nn.MoeModules.SwiGluExpert;
import rs.synop.nn.MoeModules.UniversalMoe;
import rs.synop.nn.Nn;
import rs.synop.nn.NnCatalog;
import rs.synop.nn.NnEnums.ActionHeadMode;
import rs.synop.nn.NnEnums.DLoopConfidenceMetric;
import rs.synop.nn.NnEnums.Activation;
import rs.synop.nn.NnEnums.AelifPreset;
import rs.synop.nn.NnEnums.AffinityKind;
import rs.synop.nn.NnEnums.InjectionMode;
import rs.synop.nn.NnEnums.IzhikevichPreset;
import rs.synop.nn.NnEnums.PadMode;
import rs.synop.nn.NnEnums.PredictionType;
import rs.synop.nn.NnEnums.ResetMode;
import rs.synop.nn.NnEnums.SamplerKind;
import rs.synop.nn.NnEnums.ScatterReduceOp;
import rs.synop.nn.NnEnums.SurrogateKind;
import rs.synop.nn.NnEnums.UpsampleMode;
import rs.synop.nn.NnEnums.VarianceType;
import rs.synop.nn.NnOutputs.ActionDynamicsOutput;
import rs.synop.nn.NnOutputs.AelifStepOutput;
import rs.synop.nn.NnOutputs.AlifStepOutput;
import rs.synop.nn.NnOutputs.AttnResidualOutput;
import rs.synop.nn.NnOutputs.BitPackedOutput;
import rs.synop.nn.NnOutputs.ChunkRouteOutput;
import rs.synop.nn.NnOutputs.DataLoaderBatch;
import rs.synop.nn.NnOutputs.DatasetSample;
import rs.synop.nn.NnOutputs.DiscreteCorruptOutput;
import rs.synop.nn.NnOutputs.DrafterProposal;
import rs.synop.nn.NnOutputs.GraphBatchCounts;
import rs.synop.nn.NnOutputs.HNetForwardOutput;
import rs.synop.nn.NnOutputs.IzhikevichState;
import rs.synop.nn.NnOutputs.KvCacheInfo;
import rs.synop.nn.NnOutputs.LifStepOutput;
import rs.synop.nn.NnOutputs.LinearAttnOutput;
import rs.synop.nn.NnOutputs.LinearDims;
import rs.synop.nn.NnOutputs.LoopedBlockOutput;
import rs.synop.nn.NnOutputs.LstmUnrollOutput;
import rs.synop.nn.NnOutputs.MoeForwardOutput;
import rs.synop.nn.NnOutputs.MoeLayerOutput;
import rs.synop.nn.NnOutputs.MoeRouteOutput;
import rs.synop.nn.NnOutputs.MtpTrainingLoss;
import rs.synop.nn.NnOutputs.NgramHasherInfo;
import rs.synop.nn.NnOutputs.PlifStepOutput;
import rs.synop.nn.NnOutputs.RaonDetailedProjection;
import rs.synop.nn.NnOutputs.RunningNormTensors;
import rs.synop.nn.NnOutputs.TttLinearOutput;
import rs.synop.nn.NnOutputs.VoxelRulebookStats;
import rs.synop.nn.ResidualHighways.AttnResidual;
import rs.synop.nn.ResidualHighways.RaonProjector;
import rs.synop.nn.ResidualHighways.ResidualConn;
import rs.synop.nn.ResidualHighways.SinkhornProjector;
import rs.synop.nn.SequenceModules.DynamicChunkRouter;
import rs.synop.nn.SequenceModules.Engram;
import rs.synop.nn.SequenceModules.EquivariantTp;
import rs.synop.nn.SequenceModules.Fno2d;
import rs.synop.nn.SequenceModules.GruCell;
import rs.synop.nn.SequenceModules.HNet;
import rs.synop.nn.SequenceModules.HNetRagged;
import rs.synop.nn.SequenceModules.LstmCell;
import rs.synop.nn.SequenceModules.NgramHasher;
import rs.synop.nn.SequenceModules.SparseConv3d;
import rs.synop.nn.SequenceModules.SpectralConv2d;
import rs.synop.nn.SequenceModules.TokenCanon;
import rs.synop.nn.SequenceModules.TttLinear;
import rs.synop.nn.SequenceModules.VoxelRulebook;
import rs.synop.nn.SnnModules.AelifBlock;
import rs.synop.nn.SnnModules.AelifNeuron;
import rs.synop.nn.SnnModules.AlifNeuron;
import rs.synop.nn.SnnModules.BitPackedLinear;
import rs.synop.nn.SnnModules.EpropLinear;
import rs.synop.nn.SnnModules.IzhikevichNeuron;
import rs.synop.nn.SnnModules.LifNeuron;
import rs.synop.nn.SnnModules.PlifNeuron;
import rs.synop.nn.SnnModules.Spikformer;
import rs.synop.nn.SnnModules.StdpSynapse;

final class Stage3NnTest {

    private static float[] seqFloats(int n, float scale) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = ((i % 7) - 3) * scale + 0.1f;
        }
        return a;
    }

    @Test
    void allSevenPodStructLayoutsMatchC99StaticAssertsByteForByte() {
        assertEquals(32L, NativeNn.LLAMA_CONFIG_LAYOUT.byteSize());
        assertEquals(16L, NativeNn.RAON_PROJECTION_METRICS_LAYOUT.byteSize());
        assertEquals(32L, NativeNn.MOE_TELEMETRY_LAYOUT.byteSize());
        assertEquals(16L, NativeNn.MASKED_DIFFUSION_ELBO_LAYOUT.byteSize());
        assertEquals(16L, NativeNn.BIT_PACKED_STATS_LAYOUT.byteSize());
        assertEquals(32L, NativeNn.DIFFUSION_STEP_CONFIG_LAYOUT.byteSize());
        assertEquals(64L, NativeNn.NN_CATALOG_LAYOUT.byteSize());
    }

    @Test
    void nnCatalogReports188PubUseParityAndNonZeroSizes() {
        NnCatalog cat = Nn.catalog().unwrap();
        assertEquals(188, cat.pubUseSymbolCount());
        assertTrue(cat.linearBytes() > 0);
        assertTrue(cat.llamaConfigBytes() > 0);
        assertTrue(cat.llamaModelBytes() > 0);
        assertTrue(cat.kvCacheBytes() > 0);
        assertTrue(cat.universalAttnBytes() > 0);
        assertTrue(cat.linearAttnBytes() > 0);
        assertTrue(cat.universalMoeBytes() > 0);
        assertTrue(cat.sparseAttnBytes() > 0);
        assertTrue(cat.engramBlockBytes() > 0);
        assertTrue(cat.hnetBlockBytes() > 0);
        assertTrue(cat.noiseFlowSchedulerBytes() > 0);
        assertTrue(cat.discreteDiffusionBytes() > 0);
        assertTrue(cat.spikformerBlockBytes() > 0);
        assertTrue(cat.graphBatchBytes() > 0);
        assertTrue(cat.actionDynamicsBytes() > 0);
    }

    @Test
    void coreLayersLinearEmbeddingRmsNormSequentialRunningNormAndPortFusion() {
        try (Linear lin = Linear.create(32L, 8L, true, 42L).unwrap();
             Tensor x = Tensor.fromF32(seqFloats(64, 0.2f), new long[] {2, 32}).unwrap();
             Tensor y = lin.forward(x).unwrap();
             Tensor w = lin.weight().unwrap();
             Linear qLin = lin.quantizeBlock("gguf_q4_0").unwrap();
             Tensor qy = qLin.forward(x).unwrap()) {
            LinearDims dims = lin.dims().unwrap();
            assertEquals(32L, dims.inFeatures());
            assertEquals(8L, dims.outFeatures());
            assertArrayEquals(new long[] {2, 8}, y.shape().unwrap());
            assertArrayEquals(new long[] {8, 32}, w.shape().unwrap());
            Optional<Tensor> optBias = lin.bias().unwrap();
            assertTrue(optBias.isPresent());
            try (Tensor b = optBias.get()) {
                assertArrayEquals(new long[] {8}, b.shape().unwrap());
                lin.setWeight(w).unwrap();
                lin.setBias(b).unwrap();
            }
            assertArrayEquals(new long[] {2, 8}, qy.shape().unwrap());
        }

        try (Embedding emb = Embedding.create(16L, 4L, 7L).unwrap();
             Tensor ew = emb.weight().unwrap();
             Tensor ey = emb.forward(new int[] {1, 3, 5}).unwrap();
             RmsNorm norm = RmsNorm.create(4L, 1e-5f).unwrap();
             Tensor nw = norm.weight().unwrap();
             Tensor ny = norm.forward(ey).unwrap()) {
            assertArrayEquals(new long[] {16, 4}, ew.shape().unwrap());
            assertArrayEquals(new long[] {3, 4}, ey.shape().unwrap());
            assertEquals(1e-5f, norm.eps().unwrap(), 1e-7f);
            assertArrayEquals(new long[] {4}, nw.shape().unwrap());
            assertArrayEquals(new long[] {3, 4}, ny.shape().unwrap());
        }

        try (Sequential seq = Sequential.create().unwrap();
             UnaryModule uLin = UnaryModule.linear(4L, 6L, true, 1L).unwrap();
             UnaryModule uAct = UnaryModule.activation(Activation.GELU).unwrap();
             UnaryModule uLn = UnaryModule.layerNorm(6L, 1e-5f).unwrap();
             Tensor x = Tensor.fromF32(seqFloats(8, 0.3f), new long[] {2, 4}).unwrap()) {
            assertTrue(uLin.paramCount().unwrap() > 0L);
            seq.push(uLin).unwrap();
            assertFalse(uLin.isValid());
            seq.push(uAct).unwrap();
            seq.push(uLn).unwrap();
            assertEquals(3L, seq.len().unwrap());
            assertTrue(seq.paramCount().unwrap() > 0L);
            try (Tensor out = seq.forward(x).unwrap()) {
                assertArrayEquals(new long[] {2, 6}, out.shape().unwrap());
            }
        }

        try (RunningNormStats stats = RunningNormStats.create(4L).unwrap();
             RunningNormTensors rt = stats.tensors().unwrap();
             PortFusion pf = PortFusion.create(4L, 4L, 6L, 9L).unwrap();
             Tensor h = Tensor.fromF32(seqFloats(8, 0.2f), new long[] {2, 4}).unwrap();
             Tensor c = Tensor.fromF32(seqFloats(8, 0.1f), new long[] {2, 4}).unwrap();
             Tensor pfy = pf.forward(h, c).unwrap();
             Tensor pay = Nn.unaryPortAdapterApply(4L, 6L, 11L, h).unwrap()) {
            assertEquals(4L, rt.mean().numel().unwrap());
            assertEquals(4L, rt.var().numel().unwrap());
            assertArrayEquals(new long[] {2, 6}, pfy.shape().unwrap());
            assertArrayEquals(new long[] {2, 6}, pay.shape().unwrap());
        }
    }

    @Test
    void unaryNormsConvPoolUpsampleShufflePadDropoutAndBlocks() {
        try (Tensor x4d = Tensor.fromF32(seqFloats(1 * 4 * 4 * 4, 0.1f), new long[] {1, 4, 4, 4}).unwrap();
             Tensor x3d = Tensor.fromF32(seqFloats(1 * 4 * 8, 0.1f), new long[] {1, 4, 8}).unwrap();
             Tensor x5d = Tensor.fromF32(seqFloats(1 * 2 * 3 * 3 * 3, 0.1f), new long[] {1, 2, 3, 3, 3}).unwrap();
             Tensor x2d = Tensor.fromF32(seqFloats(2 * 4, 0.1f), new long[] {2, 4}).unwrap();
             UnaryModule rms = UnaryModule.rmsNorm(4L, 1e-5f).unwrap();
             UnaryModule gn = UnaryModule.groupNorm(2L, 4L, 1e-5f).unwrap();
             UnaryModule bn1 = UnaryModule.batchNorm1d(4L, 0.1f, 1e-5f).unwrap();
             UnaryModule bn2 = UnaryModule.batchNorm2d(4L, 0.1f, 1e-5f).unwrap();
             UnaryModule in2 = UnaryModule.instanceNorm2d(4L, 1e-5f).unwrap();
             UnaryModule c1 = UnaryModule.conv1d(4L, 6L, 3L, 1L, 1L, 1L, 1L, true, 1L).unwrap();
             UnaryModule c2 = UnaryModule.conv2d(4L, 6L, 3L, 3L, 1L, 1L, 1L, 1L, 1L, 1L, 1L, true, 2L).unwrap();
             UnaryModule c3 = UnaryModule.conv3d(2L, 3L, 3L, 3L, 3L, 1L, 1L, 1L, 1L, 1L, 1L, true, 3L).unwrap();
             UnaryModule ct2 = UnaryModule.convTranspose2d(4L, 2L, 2L, 2L, 2L, 2L, 0L, 0L, true, 4L).unwrap();
             UnaryModule mp = UnaryModule.maxPool2d(2L, 2L, 2L, 2L, 0L, 0L).unwrap();
             UnaryModule ap = UnaryModule.avgPool2d(2L, 2L, 2L, 2L, 0L, 0L).unwrap();
             UnaryModule aap = UnaryModule.adaptiveAvgPool2d(2L, 2L).unwrap();
             UnaryModule up = UnaryModule.upsample2d(8L, 8L, UpsampleMode.BILINEAR, false).unwrap();
             UnaryModule ps = UnaryModule.pixelShuffle(2L).unwrap();
             UnaryModule pu = UnaryModule.pixelUnshuffle(2L).unwrap();
             UnaryModule pad = UnaryModule.pad2d(1L, 1L, 1L, 1L, PadMode.ZERO).unwrap();
             UnaryModule dr = UnaryModule.dropout(0.0f).unwrap();
             UnaryModule dr2 = UnaryModule.dropout2d(0.0f).unwrap();
             UnaryModule dp = UnaryModule.dropPath(0.0f).unwrap();
             UnaryModule pr = UnaryModule.prelu(1L, 0.25f).unwrap();
             UnaryModule fl = UnaryModule.flatten(1L).unwrap();
             UnaryModule rb = UnaryModule.residualBlock(4L, 5L).unwrap();
             UnaryModule ssm = UnaryModule.ssmBlock(4L, 4L, 6L).unwrap();
             UnaryModule dc = UnaryModule.deformConv2d(4L, 4L, 3L, 3L, 1L, 1L, 1L, 1L, 7L).unwrap();
             UnaryModule sc1 = UnaryModule.spectralConv1d(4L, 4L, 2L, 8L).unwrap()) {
            try (Tensor yRms = rms.forward(x2d).unwrap();
                 Tensor yGn = gn.forward(x4d).unwrap();
                 Tensor yBn1 = bn1.forward(x2d).unwrap();
                 Tensor yBn2 = bn2.forward(x4d).unwrap();
                 Tensor yIn2 = in2.forward(x4d).unwrap();
                 Tensor yC1 = c1.forward(x3d).unwrap();
                 Tensor yC2 = c2.forward(x4d).unwrap();
                 Tensor yC3 = c3.forward(x5d).unwrap();
                 Tensor yCt2 = ct2.forward(x4d).unwrap();
                 Tensor yMp = mp.forward(x4d).unwrap();
                 Tensor yAp = ap.forward(x4d).unwrap();
                 Tensor yAap = aap.forward(x4d).unwrap();
                 Tensor yUp = up.forward(x4d).unwrap();
                 Tensor yPs = ps.forward(x4d).unwrap();
                 Tensor yPu = pu.forward(x4d).unwrap();
                 Tensor yPad = pad.forward(x4d).unwrap();
                 Tensor yDr = dr.forward(x2d).unwrap();
                 Tensor yDr2 = dr2.forward(x4d).unwrap();
                 Tensor yDp = dp.forward(x2d).unwrap();
                 Tensor yPr = pr.forward(x2d).unwrap();
                 Tensor yFl = fl.forward(x4d).unwrap();
                 Tensor yRb = rb.forward(x2d).unwrap();
                 Tensor ySsm = ssm.forward(Tensor.fromF32(seqFloats(1 * 6 * 4, 0.1f), new long[] {1, 6, 4}).unwrap()).unwrap();
                 Tensor yDc = dc.forward(x4d).unwrap();
                 Tensor ySc1 = sc1.forward(x3d).unwrap()) {
                assertArrayEquals(new long[] {2, 4}, yRms.shape().unwrap());
                assertArrayEquals(new long[] {1, 4, 4, 4}, yGn.shape().unwrap());
                assertArrayEquals(new long[] {2, 4}, yBn1.shape().unwrap());
                assertArrayEquals(new long[] {1, 4, 4, 4}, yBn2.shape().unwrap());
                assertArrayEquals(new long[] {1, 4, 4, 4}, yIn2.shape().unwrap());
                assertArrayEquals(new long[] {1, 6, 8}, yC1.shape().unwrap());
                assertArrayEquals(new long[] {1, 6, 4, 4}, yC2.shape().unwrap());
                assertArrayEquals(new long[] {1, 3, 3, 3, 3}, yC3.shape().unwrap());
                assertArrayEquals(new long[] {1, 2, 8, 8}, yCt2.shape().unwrap());
                assertArrayEquals(new long[] {1, 4, 2, 2}, yMp.shape().unwrap());
                assertArrayEquals(new long[] {1, 4, 2, 2}, yAp.shape().unwrap());
                assertArrayEquals(new long[] {1, 4, 2, 2}, yAap.shape().unwrap());
                assertArrayEquals(new long[] {1, 4, 8, 8}, yUp.shape().unwrap());
                assertArrayEquals(new long[] {1, 1, 8, 8}, yPs.shape().unwrap());
                assertArrayEquals(new long[] {1, 16, 2, 2}, yPu.shape().unwrap());
                assertArrayEquals(new long[] {1, 4, 6, 6}, yPad.shape().unwrap());
                assertArrayEquals(new long[] {2, 4}, yDr.shape().unwrap());
                assertArrayEquals(new long[] {1, 4, 4, 4}, yDr2.shape().unwrap());
                assertArrayEquals(new long[] {2, 4}, yDp.shape().unwrap());
                assertArrayEquals(new long[] {2, 4}, yPr.shape().unwrap());
                assertArrayEquals(new long[] {1, 64}, yFl.shape().unwrap());
                assertArrayEquals(new long[] {2, 4}, yRb.shape().unwrap());
                assertArrayEquals(new long[] {1, 6, 4}, ySsm.shape().unwrap());
                assertArrayEquals(new long[] {1, 4, 4, 4}, yDc.shape().unwrap());
                assertArrayEquals(new long[] {1, 4, 8}, ySc1.shape().unwrap());
            }
        }
    }

    @Test
    void raonHelmertSinkhornMhcAndAttnResidualHighways() {
        float[] helmert = Nn.buildHelmertBasis(4L).unwrap();
        assertEquals(12, helmert.length);
        assertEquals("layers.0.weight", Nn.joinParamPath("layers.0", "weight").unwrap());

        try (RaonProjector raon = RaonProjector.create(4L, 1.0f).unwrap();
             SinkhornProjector sink = SinkhornProjector.create(4L, 10L).unwrap()) {
            long pLen = raon.paramLen().unwrap();
            assertEquals(9L, pLen);
            float[] z = new float[(int) pLen];
            for (int i = 0; i < z.length; i++) {
                z[i] = 0.1f * (i + 1);
            }
            float[] mat = raon.project(z).unwrap();
            assertEquals(16, mat.length);
            RaonDetailedProjection det = raon.projectDetailed(z, 0.8f).unwrap();
            assertEquals(16, det.matrix().length);
            assertTrue(Double.isFinite(det.metrics().rho()));
            assertTrue(Double.isFinite(det.metrics().gamma()));

            float[] sMat = sink.project(seqFloats(16, 0.2f)).unwrap();
            assertEquals(16, sMat.length);
        }

        try (ResidualConn std = ResidualConn.standard().unwrap();
             ResidualConn hyp = ResidualConn.hyper(2L, 1L).unwrap();
             ResidualConn gat = ResidualConn.gated(4L, 2L, 2L).unwrap();
             ResidualConn mhcR = ResidualConn.mhcRaon(4L, 1.0f, 3L).unwrap();
             ResidualConn mhcS = ResidualConn.mhcSinkhorn(4L, 8L, 4L).unwrap();
             Tensor x = Tensor.fromF32(seqFloats(8, 0.2f), new long[] {1, 2, 4}).unwrap();
             Tensor sub = Tensor.fromF32(seqFloats(8, 0.1f), new long[] {1, 2, 4}).unwrap();
             Tensor yStd = std.applyStep(x, sub).unwrap();
             Tensor yMhc = mhcR.applyStep(x, sub).unwrap()) {
            assertFalse(std.name().unwrap().isEmpty());
            assertEquals(2L, hyp.numBranches().unwrap());
            assertEquals(2L, gat.numBranches().unwrap());
            assertEquals(4L, mhcR.numBranches().unwrap());
            assertEquals(4L, mhcS.numBranches().unwrap());
            assertArrayEquals(new long[] {1, 2, 4}, yStd.shape().unwrap());
            assertArrayEquals(new long[] {1, 2, 4}, yMhc.shape().unwrap());
            assertEquals(16, mhcR.mhcMixingMatrix().unwrap().length);
        }

        try (AttnResidual full = AttnResidual.full(4L, 10L).unwrap();
             AttnResidual blk = AttnResidual.block(4L, 11L).unwrap();
             Tensor c0 = Tensor.fromF32(seqFloats(8, 0.2f), new long[] {1, 2, 4}).unwrap();
             Tensor c1 = Tensor.fromF32(seqFloats(8, 0.3f), new long[] {1, 2, 4}).unwrap();
             AttnResidualOutput outFull = full.attend(new Tensor[] {c0, c1}).unwrap();
             AttnResidualOutput outBlk = blk.attend(new Tensor[] {c0, c1}).unwrap()) {
            assertArrayEquals(new long[] {1, 2, 4}, outFull.y().shape().unwrap());
            assertTrue(outFull.weights().length > 0);
            assertArrayEquals(new long[] {1, 2, 4}, outBlk.y().shape().unwrap());
        }
    }

    @Test
    void attentionGqaMlaSparseKvCompressorLinearHybridAndLooped() {
        try (Tensor x = Tensor.fromF32(seqFloats(1 * 8 * 16, 0.1f), new long[] {1, 8, 16}).unwrap();
             MultiHeadAttention mha = MultiHeadAttention.create(16L, 4L, 1L).unwrap();
             UniversalAttention gqa = UniversalAttention.causalGqa(16L, 4L, 2L, 10000.0f, 2L).unwrap();
             UniversalAttention bidir = UniversalAttention.bidirectional(16L, 4L, true, 3L).unwrap();
             UniversalAttention mla = UniversalAttention.causalMla(16L, 4L, 8L, 8L, 4L, 4L, 4L).unwrap();
             SparseAttention sparse = SparseAttention.gatedMla(16L, 4L, 4L, 2L, 4L, 2L, 5L).unwrap();
             LinearAttention linAttn = LinearAttention.create("gdn", 16L, 4L, 6L).unwrap();
             HybridBlock hybrid = HybridBlock.create(16L, 4L, 32L, "retnet", 1e-5f, 7L).unwrap();
             LoopedBlock looped = LoopedBlock.create(16L, 32L, 4L, 1L, 3L, 0.9f, InjectionMode.ADDITIVE, 8L).unwrap();
             Tensor yMha = mha.forward(x, x, true).unwrap();
             Tensor yGqa = gqa.forward(x).unwrap();
             Tensor yBidir = bidir.forward(x).unwrap();
             Tensor yMla = mla.forward(x).unwrap();
             Tensor ySparse = sparse.forward(x).unwrap();
             LinearAttnOutput yLin = linAttn.forward(x, null).unwrap();
             Tensor yHyb = hybrid.forward(x).unwrap();
             LoopedBlockOutput yLoop = looped.forward(x, 2L).unwrap()) {
            assertArrayEquals(new long[] {1, 8, 16}, yMha.shape().unwrap());
            assertArrayEquals(new long[] {1, 8, 16}, yGqa.shape().unwrap());
            assertArrayEquals(new long[] {1, 8, 16}, yBidir.shape().unwrap());
            assertArrayEquals(new long[] {1, 8, 16}, yMla.shape().unwrap());
            assertArrayEquals(new long[] {1, 8, 16}, ySparse.shape().unwrap());
            assertArrayEquals(new long[] {1, 8, 16}, yLin.y().shape().unwrap());
            assertNotNull(yLin.state());
            assertFalse(hybrid.mixerKind().unwrap().isEmpty());
            assertArrayEquals(new long[] {1, 8, 16}, yHyb.shape().unwrap());
            assertArrayEquals(new long[] {1, 8, 16}, yLoop.y().shape().unwrap());
            assertTrue(yLoop.loopsExecuted() >= 1L && yLoop.loopsExecuted() <= 2L);
        }

        try (Tensor keys = Tensor.fromF32(seqFloats(1 * 8 * 4, 0.1f), new long[] {1, 8, 4}).unwrap();
             KvCompressor avg = KvCompressor.avgPool(2L).unwrap();
             KvCompressor sm = KvCompressor.softmaxPool(2L, 4L, 1L).unwrap();
             KvCompressor fps = KvCompressor.fpsKmeans(4L, 2L, 3L).unwrap();
             KvCompressor hvy = KvCompressor.heavy(2L, 0.5f).unwrap();
             KvCompressor id = KvCompressor.identity().unwrap();
             Tensor cAvg = avg.compressKeys(keys).unwrap();
             Tensor cSm = sm.compressKeys(keys).unwrap();
             Tensor cFps = fps.compressKeys(keys).unwrap();
             Tensor cHvy = hvy.compressKeys(keys).unwrap();
             Tensor cId = id.compressKeys(keys).unwrap()) {
            assertEquals(2L, avg.ratio().unwrap());
            assertEquals(1L, id.ratio().unwrap());
            assertTrue(cAvg.numel().unwrap() > 0L);
            assertTrue(cSm.numel().unwrap() > 0L);
            assertTrue(cFps.numel().unwrap() > 0L);
            assertTrue(cHvy.numel().unwrap() > 0L);
            assertArrayEquals(new long[] {1, 8, 4}, cId.shape().unwrap());
        }
    }

    @Test
    void moeUniversalRouterLayerAuxBiasLatentAndExperts() {
        try (Tensor x3d = Tensor.fromF32(seqFloats(2 * 4 * 8, 0.1f), new long[] {2, 4, 8}).unwrap();
             Tensor x2d = Tensor.fromF32(seqFloats(8 * 8, 0.1f), new long[] {8, 8}).unwrap();
             UniversalMoe uMoe = UniversalMoe.create(8L, 4L, 2L, 16L, 1L, 16L, 4L, 1L).unwrap();
             MoeRouter router = MoeRouter.create(8L, 4L, 2L, AffinityKind.SIGMOID, true, 1.0f, 0.01f, 2L).unwrap();
             MoeLayer layer = MoeLayer.create(8L, 16L, 4L, 3L).unwrap();
             AuxBias bias = AuxBias.create(4L, 0.01f, 1.0f).unwrap();
             LatentProjector lp = LatentProjector.create(8L, 4L, true, 4L).unwrap();
             SwiGluExpert swi = SwiGluExpert.create(8L, 16L, 5L).unwrap();
             SharedExpert sh = SharedExpert.create(1L, 8L, 16L, true, 6L).unwrap();
             MoeForwardOutput mOut = uMoe.forward(x3d, 4L).unwrap();
             MoeLayerOutput lOut = layer.forward(x2d).unwrap();
             Tensor z = lp.compress(x2d).unwrap();
             Tensor xRec = lp.expand(z).unwrap();
             Tensor ySwi = swi.forward(x2d).unwrap();
             Tensor ySh = sh.forward(x2d).unwrap()) {
            assertArrayEquals(new long[] {2, 4, 8}, mOut.y().shape().unwrap());
            assertEquals(2, mOut.telemetry().numTokens());
            assertEquals(2, mOut.telemetry().topK());
            assertEquals(4, mOut.expertLoads().length);

            MoeRouteOutput rOut = router.route(x2d, 2L, 4L).unwrap();
            assertEquals(8, rOut.telemetry().numTokens());
            assertEquals(4, rOut.expertLoads().length);

            assertArrayEquals(new long[] {8, 8}, lOut.y().shape().unwrap());
            assertArrayEquals(new long[] {8, 4}, lOut.probs().shape().unwrap());

            bias.update(new int[] {5, 1, 1, 1}).unwrap();
            assertEquals(4, bias.copyBiases(4L).unwrap().length);

            assertEquals(2.0f, lp.ratio().unwrap(), 1e-4f);
            assertArrayEquals(new long[] {8, 4}, z.shape().unwrap());
            assertArrayEquals(new long[] {8, 8}, xRec.shape().unwrap());
            assertArrayEquals(new long[] {8, 8}, ySwi.shape().unwrap());
            assertArrayEquals(new long[] {8, 8}, ySh.shape().unwrap());
        }
    }

    @Test
    void llamaKvCacheBlockSafetensorsGgufAndQuantizedLlama(@TempDir Path tmpDir) {
        LlamaConfig cfg = new LlamaConfig(64, 32, 1, 4, 2, 64, 10000.0f, 1e-5f);
        String sfPath = tmpDir.resolve("tiny_llama.safetensors").toString();
        String ggufPath = tmpDir.resolve("tiny_llama_q40.gguf").toString();

        try (KvCache cache = KvCache.create(1L, 1L, 2L, 16L, 8L).unwrap();
             LlamaBlock blk = LlamaBlock.create(cfg, 1L).unwrap();
             LlamaModel model = LlamaModel.create(cfg, 2L).unwrap();
             Tensor h = Tensor.fromF32(seqFloats(1 * 4 * 32, 0.1f), new long[] {1, 4, 32}).unwrap();
             Tensor yBlk = blk.forward(h).unwrap();
             Tensor logits = model.forward(new int[] {1, 2, 3, 4}, 1L, 4L).unwrap();
             Tensor preLogits = model.prefill(new int[] {1, 2, 3}, 1L, 3L, cache).unwrap();
             Tensor decLogits = model.decodeStep(new int[] {4}, 1L, cache).unwrap()) {
            assertTrue(blk.numParams().unwrap() > 0L);
            assertArrayEquals(new long[] {1, 4, 32}, yBlk.shape().unwrap());
            assertArrayEquals(new long[] {1, 4, 64}, logits.shape().unwrap());
            assertArrayEquals(new long[] {1, 3, 64}, preLogits.shape().unwrap());
            assertArrayEquals(new long[] {1, 1, 64}, decLogits.shape().unwrap());

            KvCacheInfo info = cache.info().unwrap();
            assertEquals(4L, info.seqLen());
            assertEquals(16L, info.maxSeqLen());
            assertEquals(1L, info.numLayers());
            cache.reset().unwrap();
            assertEquals(0L, cache.info().unwrap().seqLen());

            double loss = model.forwardBackwardLoss(
                    new int[] {1, 2, 3, 4}, new int[] {2, 3, 4, 5}, 1L, 4L).unwrap();
            assertTrue(Double.isFinite(loss) && loss > 0.0);

            model.saveSafetensors(sfPath).unwrap();
            model.loadSafetensors(sfPath).unwrap();
            model.exportGgufQ40(ggufPath).unwrap();
        }

        try (QuantizedLinearQ40 ql = QuantizedLinearQ40.fromF32(seqFloats(4 * 32, 0.1f), 4L, 32L).unwrap();
             Tensor x = Tensor.fromF32(seqFloats(2 * 32, 0.1f), new long[] {2, 32}).unwrap();
             Tensor y = ql.forward(x).unwrap();
             QuantizedLlama qLlama = QuantizedLlama.loadGgufMmap(ggufPath).unwrap();
             KvCache qCache = KvCache.create(1L, 1L, 2L, 16L, 8L).unwrap();
             Tensor promptToks = Compute.tensorFromU32(new int[] {1, 2, 3}, new long[] {1, 3}).unwrap();
             Tensor nextTok = Compute.tensorFromU32(new int[] {4}, new long[] {1, 1}).unwrap();
             Tensor qFwd = qLlama.forward(promptToks).unwrap();
             Tensor qPre = qLlama.prefill(promptToks, qCache).unwrap();
             Tensor qDec = qLlama.decodeStep(nextTok, qCache).unwrap()) {
            assertArrayEquals(new long[] {2, 4}, y.shape().unwrap());
            assertArrayEquals(new long[] {1, 3, 64}, qFwd.shape().unwrap());
            assertArrayEquals(new long[] {1, 3, 64}, qPre.shape().unwrap());
            assertArrayEquals(new long[] {1, 1, 64}, qDec.shape().unwrap());
        }
    }

    @Test
    void sequenceEngramHNetFnoTttEquivariantSparseConv3dAndRnns() {
        try (Engram eng = Engram.create(8L, 8L, 32L, new int[] {2, 3}, 2L, 16L, 1L).unwrap();
             TokenCanon tcId = TokenCanon.identity(16L).unwrap();
             TokenCanon tcSurf = TokenCanon.fromSurfaces(new String[] {"Hello", "hello", "World"}).unwrap();
             NgramHasher hasher = NgramHasher.create(new int[] {2, 3}, 2L, 16L).unwrap();
             Tensor h = Tensor.fromF32(seqFloats(1 * 4 * 8, 0.1f), new long[] {1, 4, 8}).unwrap();
             Tensor yEng = eng.forward(h, new int[] {1, 2, 3, 4}).unwrap()) {
            assertArrayEquals(new long[] {1, 4, 8}, yEng.shape().unwrap());
            assertEquals(16L, tcId.uniqueCount().unwrap());
            assertTrue(tcSurf.uniqueCount().unwrap() >= 2L);
            assertEquals(3, tcSurf.canonicalize(new int[] {0, 1, 2}).unwrap().length);
            NgramHasherInfo hi = hasher.info().unwrap();
            assertEquals(4L, hi.totalHeads());
            assertTrue(hi.totalEntries() > 0L);
            assertTrue(hasher.hashSequence(new int[] {1, 2, 3, 4}).unwrap().length > 0);
        }

        try (HNet hnet = HNet.create(8L, 16L, 4L, 2L, 16L, 32L, 0.5f, 1L).unwrap();
             HNetRagged ragged = HNetRagged.create(16L, 4L, 2L, 32L, 1e-5f, 2L).unwrap();
             DynamicChunkRouter cr = DynamicChunkRouter.create(8L, 0.5f, 3L).unwrap();
             Tensor hByte = Tensor.fromF32(seqFloats(1 * 6 * 8, 0.1f), new long[] {1, 6, 8}).unwrap();
             Tensor packed = Tensor.fromF32(seqFloats(5 * 16, 0.1f), new long[] {5, 16}).unwrap();
             HNetForwardOutput hnOut = hnet.forward(hByte, 16L).unwrap();
             Tensor yRag = ragged.forward(packed, new int[] {0, 2, 5}).unwrap()) {
            assertArrayEquals(new long[] {1, 6, 8}, hnOut.y().shape().unwrap());
            assertTrue(hnOut.boundaryProbs().length >= 1);
            assertArrayEquals(new long[] {5, 16}, yRag.shape().unwrap());
            ChunkRouteOutput cro = cr.route(hByte, 16L).unwrap();
            assertTrue(cro.probs().length >= 1);
            assertEquals(cro.probs().length, cro.boundaries().length);
        }

        try (Fno2d fno = Fno2d.create(2L, 4L, 4L, 2L, 2L, 1L).unwrap();
             SpectralConv2d sc2 = SpectralConv2d.create(2L, 2L, 2L, 2L, 2L).unwrap();
             TttLinear ttt = TttLinear.create(8L, 2L, 0.1f, 3L).unwrap();
             EquivariantTp etp = EquivariantTp.create(2L, 2L, 4L).unwrap();
             VoxelRulebook rb = VoxelRulebook.build(
                     new int[] {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0}, 3L, 3L, 3L, 3L).unwrap();
             SparseConv3d sp3 = SparseConv3d.create(4L, 6L, 3L, 3L, 3L, true, 5L).unwrap();
             Tensor grid = Tensor.fromF32(seqFloats(1 * 2 * 4 * 4, 0.1f), new long[] {1, 2, 4, 4}).unwrap();
             Tensor yFno = fno.forward(grid).unwrap();
             Tensor ySc2 = sc2.forward(grid).unwrap();
             Tensor xTtt = Tensor.fromF32(seqFloats(1 * 4 * 8, 0.1f), new long[] {1, 4, 8}).unwrap();
             TttLinearOutput tttOut = ttt.forward(xTtt).unwrap();
             Tensor xEq = Tensor.fromF32(seqFloats(3 * 2 * 9, 0.1f), new long[] {3, 2, 9}).unwrap();
             Tensor coords = Tensor.fromF32(new float[] {0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 0f}, new long[] {3, 3}).unwrap();
             Tensor yEq = etp.forward(xEq, coords).unwrap();
             Tensor feats = Tensor.fromF32(seqFloats(3 * 4, 0.1f), new long[] {3, 4}).unwrap();
             Tensor ySp3 = sp3.forward(feats, rb).unwrap()) {
            assertArrayEquals(new long[] {1, 2, 4, 4}, yFno.shape().unwrap());
            assertArrayEquals(new long[] {1, 2, 4, 4}, ySc2.shape().unwrap());
            assertArrayEquals(new long[] {1, 4, 8}, tttOut.y().shape().unwrap());
            assertNotNull(tttOut.w());
            assertNotNull(tttOut.b());
            assertEquals(3L, yEq.shape().unwrap()[0]);
            VoxelRulebookStats st = rb.stats().unwrap();
            assertEquals(3L, st.nActive());
            assertTrue(st.totalRules() >= 3L);
            assertArrayEquals(new long[] {3, 6}, ySp3.shape().unwrap());
        }

        try (GruCell gru = GruCell.create(4L, 6L, 1L).unwrap();
             LstmCell lstm = LstmCell.create(4L, 6L, 2L).unwrap();
             Tensor x0 = Tensor.fromF32(seqFloats(2 * 4, 0.1f), new long[] {2, 4}).unwrap();
             Tensor x1 = Tensor.fromF32(seqFloats(2 * 4, 0.2f), new long[] {2, 4}).unwrap();
             Tensor h0 = Tensor.zerosF32(new long[] {2, 6}).unwrap();
             Tensor c0 = Tensor.zerosF32(new long[] {2, 6}).unwrap();
             Tensor hnGru = gru.unroll(new Tensor[] {x0, x1}, h0).unwrap();
             LstmUnrollOutput lstmOut = lstm.unroll(new Tensor[] {x0, x1}, h0, c0).unwrap()) {
            assertArrayEquals(new long[] {2, 6}, hnGru.shape().unwrap());
            assertArrayEquals(new long[] {2, 6}, lstmOut.hn().shape().unwrap());
            assertArrayEquals(new long[] {2, 6}, lstmOut.cn().shape().unwrap());
        }
    }

    @Test
    void diffusionFlowDiTDiscreteDiffusionAndSpeculativeDrafters() {
        float[] tsSample = Nn.sampleLogitNormal(4L, 0.0f, 1.0f, 42L, 0L).unwrap();
        assertEquals(4, tsSample.length);
        try (Tensor emb = Nn.sinusoidalEmbedding(tsSample, 8L, 10000.0f).unwrap()) {
            assertArrayEquals(new long[] {4, 8}, emb.shape().unwrap());
        }

        DiffusionStepConfig stepCfg = new DiffusionStepConfig(
                PredictionType.EPSILON.tag(), VarianceType.FIXED_SMALL.tag(),
                4, 1.0f, 0.995f, false, false, 0.0f, 1.0f);

        try (NoiseFlowScheduler rf = NoiseFlowScheduler.rectifiedFlow(1.0f).unwrap();
             NoiseFlowScheduler ddim = NoiseFlowScheduler.ddimDefault(100L, 0.0f).unwrap();
             Tensor x0 = Tensor.fromF32(seqFloats(8, 0.2f), new long[] {2, 4}).unwrap();
             Tensor noise = Tensor.fromF32(seqFloats(8, 0.1f), new long[] {2, 4}).unwrap();
             Tensor xt = rf.addNoise(x0, noise, 0.5f).unwrap();
             Tensor prevRf = rf.step(noise, 0.5f, 0.25f, xt, null, 7L).unwrap();
             Tensor prevDdim = ddim.step(noise, 0.5f, 0.25f, xt, stepCfg, 8L).unwrap();
             DiTBlock dit = DiTBlock.create(8L, 8L, 2L, 16L, 9L).unwrap();
             Tensor h = Tensor.fromF32(seqFloats(1 * 4 * 8, 0.1f), new long[] {1, 4, 8}).unwrap();
             Tensor cond = Tensor.fromF32(seqFloats(1 * 8, 0.1f), new long[] {1, 8}).unwrap();
             Tensor yDit = dit.forward(h, cond).unwrap()) {
            assertTrue(rf.timesteps(4L).unwrap().length >= 4);
            assertTrue(ddim.timesteps(4L).unwrap().length >= 4);
            assertArrayEquals(new long[] {2, 4}, xt.shape().unwrap());
            assertArrayEquals(new long[] {2, 4}, prevRf.shape().unwrap());
            assertArrayEquals(new long[] {2, 4}, prevDdim.shape().unwrap());
            assertArrayEquals(new long[] {1, 4, 8}, yDit.shape().unwrap());
        }

        try (DiscreteDiffusion llada = DiscreteDiffusion.llada(16L, 15).unwrap();
             DiscreteDiffusion gemma = DiscreteDiffusion.gemma(16L, 15, 2L).unwrap();
             DiscreteDiffusion tidar = DiscreteDiffusion.tidar(16L, 15).unwrap();
             Tensor logits = Tensor.fromF32(seqFloats(1 * 4 * 16, 0.1f), new long[] {1, 4, 16}).unwrap()) {
            DiscreteCorruptOutput cOut = llada.corrupt(new int[] {1, 2, 3, 4}, 1L, 0.8f, 42L).unwrap();
            assertEquals(4, cOut.corrupted().length);
            assertEquals(4, cOut.maskFlags().length);
            MaskedDiffusionElbo elbo = llada.elboLoss(
                    logits, new int[] {1, 2, 3, 4}, new byte[] {0, 1, 1, 0}, 1L, 4L, 0.5f).unwrap();
            assertEquals(2, elbo.maskedCount());
            assertTrue(Double.isFinite(elbo.loss()));
            assertEquals(4, gemma.corrupt(new int[] {1, 2, 3, 4}, 0L, 0.5f, 1L).unwrap().corrupted().length);
            assertEquals(4, tidar.corrupt(new int[] {1, 2, 3, 4}, 0L, 0.5f, 2L).unwrap().corrupted().length);
        }

        try (SpeculativeDrafter mtp = SpeculativeDrafter.mtpChain(16L, 8L, 2L, 0.3f, 1L).unwrap();
             SpeculativeDrafter dflash = SpeculativeDrafter.dflash(16L, 8L, 4L, 2L, 2L).unwrap();
             SpeculativeDrafter dspark = SpeculativeDrafter.dspark(16L, 8L, 4L, 4L, 3L).unwrap();
             MtpDepthHead depthHead = MtpDepthHead.create(8L, 4L).unwrap();
             VerifyScheduler vs = VerifyScheduler.create(1L, 4L, 0.3f).unwrap();
             Tensor lastH = Tensor.fromF32(seqFloats(2 * 8, 0.1f), new long[] {2, 8}).unwrap();
             Tensor hSeq = Tensor.fromF32(seqFloats(1 * 5 * 8, 0.1f), new long[] {1, 5, 8}).unwrap();
             Tensor tokEmb = Tensor.fromF32(seqFloats(2 * 8, 0.1f), new long[] {2, 8}).unwrap();
             Tensor hNext = depthHead.step(lastH, tokEmb).unwrap()) {
            DrafterProposal pMtp = mtp.propose(lastH, new int[] {1, 2}, 2L, 2L).unwrap();
            assertEquals(4L, pMtp.totalTokens());
            DrafterProposal pDf = dflash.propose(lastH, new int[] {1, 2}, 2L, 3L).unwrap();
            assertEquals(6L, pDf.totalTokens());
            DrafterProposal pDs = dspark.propose(lastH, new int[] {1, 2}, 2L, 3L).unwrap();
            assertEquals(6L, pDs.totalTokens());

            MtpTrainingLoss mtpLoss = mtp.mtpTrainingLoss(
                    hSeq, new int[] {1, 2, 3, 4, 5}, 1L, 5L, 4L).unwrap();
            assertTrue(Double.isFinite(mtpLoss.totalLoss()));
            assertEquals(2, mtpLoss.depthLosses().length);

            assertArrayEquals(new long[] {2, 8}, hNext.shape().unwrap());
            assertNotNull(vs.shouldStop(new float[] {0.9f, 0.1f}).unwrap());
            long chosen = vs.chooseLen(new float[] {0.9f, 0.8f, 0.1f, 0.1f}).unwrap();
            assertTrue(chosen >= 1L && chosen <= 4L);
        }
    }

    @Test
    void gnnGraphBatchGcnAndAllSevenGraphLayers() {
        int[] src = {0, 1, 2, 3};
        int[] dst = {1, 2, 3, 0};
        int[] gid = {0, 0, 1, 1};
        try (GraphBatch gb = GraphBatch.create(4L, src, dst, gid, 2L).unwrap();
             Tensor edgeAttr = Tensor.fromF32(seqFloats(4 * 3, 0.1f), new long[] {4, 3}).unwrap();
             Tensor x = Tensor.fromF32(seqFloats(4 * 8, 0.1f), new long[] {4, 8}).unwrap();
             Tensor srcT = Compute.tensorFromU32(src, new long[] {4}).unwrap();
             Tensor dstT = Compute.tensorFromU32(dst, new long[] {4}).unwrap();
             Tensor ewT = Tensor.onesF32(new long[] {4}).unwrap();
             GcnConv gcn = GcnConv.create(8L, 8L, 1L).unwrap();
             GraphLayer gat = GraphLayer.gatv2(8L, 4L, 2L, 0.2f, 2L).unwrap();
             GraphLayer sage = GraphLayer.sage(8L, 8L, ScatterReduceOp.MEAN, true, 3L).unwrap();
             GraphLayer gin = GraphLayer.gin(8L, 8L, 8L, 0.0f, 4L).unwrap();
             GraphLayer mpnn = GraphLayer.mpnnEdge(8L, 3L, 8L, 5L).unwrap();
             GraphLayer rgcn = GraphLayer.rgcn(8L, 8L, 2L, 2L, 6L).unwrap();
             GraphLayer pool = GraphLayer.globalPool(ScatterReduceOp.SUM).unwrap();
             GraphLayer gps = GraphLayer.gpsBlock(8L, 2L, 16L, 7L).unwrap()) {
            GraphBatchCounts counts = gb.counts().unwrap();
            assertEquals(4L, counts.numNodes());
            assertEquals(4L, counts.numEdges());
            gb.setEdgeAttr(edgeAttr).unwrap();
            gb.setEdgeType(new int[] {0, 1, 0, 1}).unwrap();

            try (Tensor yGcn = gcn.forward(x, srcT, dstT, ewT).unwrap();
                 Tensor yGat = gat.forward(x, gb).unwrap();
                 Tensor ySage = sage.forward(x, gb).unwrap();
                 Tensor yGin = gin.forward(x, gb).unwrap();
                 Tensor yMpnn = mpnn.forward(x, gb).unwrap();
                 Tensor yRgcn = rgcn.forward(x, gb).unwrap();
                 Tensor yPool = pool.forward(x, gb).unwrap();
                 Tensor yGps = gps.forward(x, gb).unwrap()) {
                assertArrayEquals(new long[] {4, 8}, yGcn.shape().unwrap());
                assertArrayEquals(new long[] {4, 8}, yGat.shape().unwrap());
                assertArrayEquals(new long[] {4, 8}, ySage.shape().unwrap());
                assertArrayEquals(new long[] {4, 8}, yGin.shape().unwrap());
                assertArrayEquals(new long[] {4, 8}, yMpnn.shape().unwrap());
                assertArrayEquals(new long[] {4, 8}, yRgcn.shape().unwrap());
                assertArrayEquals(new long[] {2, 8}, yPool.shape().unwrap());
                assertArrayEquals(new long[] {4, 8}, yGps.shape().unwrap());
            }
        }
    }

    @Test
    void snnLifPlifAlifAelifIzhikevichSpikformerBitPackedEpropAndStdp() {
        try (Tensor x = Tensor.fromF32(new float[] {1.5f, 0.2f, 2.0f, -0.5f}, new long[] {1, 4}).unwrap();
             Tensor v0 = Tensor.zerosF32(new long[] {1, 4}).unwrap();
             Tensor a0 = Tensor.zerosF32(new long[] {1, 4}).unwrap();
             LifNeuron lif = LifNeuron.create(0.9f, 1.0f, 2.0f).unwrap();
             PlifNeuron plif = PlifNeuron.create(4L, 0.8f, 1.0f, SurrogateKind.FAST_SIGMOID, 2.0f, ResetMode.ZERO_HARD).unwrap();
             AlifNeuron alif = AlifNeuron.create(0.9f, 0.85f, 1.0f, 0.5f, ResetMode.SUBTRACT_SOFT).unwrap();
             AelifNeuron aelif = AelifNeuron.create(4L, AelifPreset.ADAPTING, SurrogateKind.ATAN, 2.0f).unwrap();
             AelifBlock aelifBlk = AelifBlock.create(4L, 3L, AelifPreset.TONIC, 1L).unwrap();
             IzhikevichNeuron izhi = IzhikevichNeuron.create(IzhikevichPreset.REGULAR_SPIKING).unwrap();
             Spikformer spk = Spikformer.create(8L, 2L, 16L, 2L, 0.9f, 1.0f, 2L).unwrap();
             BitPackedLinear bpl = BitPackedLinear.create(4L, 6L, true, 3L).unwrap();
             EpropLinear eprop = EpropLinear.create(4L, 3L, 0.9f, 1.0f, 4L).unwrap();
             StdpSynapse stdp = StdpSynapse.create(4L, 3L, 0.5f, 0.9f, 0.9f, 0.01f, 0.012f).unwrap();
             LifStepOutput oLif = lif.step(x, v0).unwrap();
             PlifStepOutput oPlif = plif.step(x, v0).unwrap();
             AlifStepOutput oAlif = alif.step(x, v0, a0).unwrap();
             AelifStepOutput oAelif = aelif.step(x, v0, a0).unwrap();
             Tensor yAelifBlk = aelifBlk.forward(x).unwrap();
             Tensor xSpk = Tensor.fromF32(seqFloats(4 * 8, 0.3f), new long[] {4, 8}).unwrap();
             Tensor ySpk = spk.forward(xSpk).unwrap();
             Tensor spikesIn = Tensor.fromF32(new float[] {1f, 0f, 1f, 0f}, new long[] {1, 4}).unwrap();
             BitPackedOutput oBp = bpl.forward(spikesIn).unwrap()) {
            assertArrayEquals(new long[] {1, 4}, oLif.spikes().shape().unwrap());
            assertArrayEquals(new long[] {1, 4}, oLif.vNext().shape().unwrap());

            assertArrayEquals(new long[] {1, 4}, oPlif.spikes().shape().unwrap());
            assertArrayEquals(new long[] {1, 4}, oPlif.vPre().shape().unwrap());
            assertEquals(4, plif.effectiveBetas(4L).unwrap().length);

            assertArrayEquals(new long[] {1, 4}, oAlif.spikes().shape().unwrap());
            assertArrayEquals(new long[] {1, 4}, oAlif.thresh().shape().unwrap());

            assertArrayEquals(new long[] {1, 4}, oAelif.spikes().shape().unwrap());
            assertArrayEquals(new long[] {1, 4}, oAelif.wNext().shape().unwrap());

            assertArrayEquals(new long[] {1, 4}, yAelifBlk.shape().unwrap());
            assertArrayEquals(new long[] {4, 8}, ySpk.shape().unwrap());

            assertArrayEquals(new long[] {1, 6}, oBp.y().shape().unwrap());
            assertEquals(2, oBp.stats().activeEvents());
            assertEquals(0.5, oBp.stats().density(), 1e-6);

            IzhikevichState izState = izhi.initState(4L).unwrap();
            assertEquals(4, izState.v().length);
            float[] izSpikes = izhi.step(new float[] {15f, 15f, 15f, 15f}, izState.v(), izState.u()).unwrap();
            assertEquals(4, izSpikes.length);

            float[] eSpikes = eprop.step(new float[] {1f, 0.5f, 0.2f, 1f}, new float[] {0.1f, -0.1f, 0.2f}, 4L).unwrap();
            assertEquals(3, eSpikes.length);

            stdp.update(new float[] {1f, 0f, 1f, 0f}, new float[] {1f, 1f, 0f}).unwrap();
            assertEquals(12, stdp.copyWeight(12L).unwrap().length);
        }
    }

    @Test
    void embodiedActionWorldModelAndTensorDatasetDataLoader() {
        try (ActionDynamics dyn = ActionDynamics.create(8L, 4L, 8L, 2L, 16L, true, 1L).unwrap();
             ActionHead head = ActionHead.create(8L, 16L, 3L, 4L, ActionHeadMode.DIRECT_REGRESSION, 1.0f, 0.5f, 2L).unwrap();
             Tensor latent = Tensor.fromF32(seqFloats(1 * 2 * 8, 0.1f), new long[] {1, 2, 8}).unwrap();
             Tensor action = Tensor.fromF32(seqFloats(1 * 4, 0.1f), new long[] {1, 4}).unwrap();
             Tensor cond = Tensor.fromF32(seqFloats(2 * 8, 0.1f), new long[] {2, 8}).unwrap();
             ActionDynamicsOutput dynOut = dyn.step(latent, action).unwrap();
             Tensor actOut = head.forward(cond).unwrap()) {
            assertArrayEquals(new long[] {1, 2, 8}, dynOut.nextZ().shape().unwrap());
            assertNotNull(dynOut.reward());
            assertArrayEquals(new long[] {2, 3, 4}, actOut.shape().unwrap());
        }

        float[] feats = new float[6 * 3];
        float[] tgts = new float[6 * 2];
        for (int i = 0; i < feats.length; i++) {
            feats[i] = i * 0.5f;
        }
        for (int i = 0; i < tgts.length; i++) {
            tgts[i] = i * 1.0f;
        }
        try (TensorDataset ds = TensorDataset.create(feats, tgts, 3L, 2L).unwrap();
             DataLoader seqDl = DataLoader.create(ds, 2L, SamplerKind.SEQUENTIAL, 1L, null, 0L, false, 4L).unwrap();
             DataLoader rndDl = DataLoader.create(ds, 2L, SamplerKind.RANDOM, 2L, null, 0L, false, 4L).unwrap();
             DataLoader wDl = DataLoader.create(
                     ds, 2L, SamplerKind.WEIGHTED, 3L,
                     new double[] {1, 1, 2, 2, 3, 3}, 4L, false, 4L).unwrap()) {
            assertEquals(6L, ds.len().unwrap());
            DatasetSample s0 = ds.get(0L, 4L, 4L).unwrap();
            assertArrayEquals(new float[] {0f, 0.5f, 1.0f}, s0.features(), 1e-6f);
            assertArrayEquals(new float[] {0f, 1.0f}, s0.targets(), 1e-6f);

            assertEquals(3L, seqDl.countBatches(0L, 0L).unwrap());
            assertEquals(3L, rndDl.countBatches(0L, 0L).unwrap());
            assertEquals(2L, wDl.countBatches(0L, 0L).unwrap());

            DataLoaderBatch b0 = seqDl.collectBatch(0L, 0L, 16L, 16L).unwrap();
            assertEquals(2L, b0.batchSize());
            assertEquals(6, b0.features().length);
            assertEquals(4, b0.targets().length);
        }
    }

    @Test
    void dloopStageConfidenceAllMetricsAndValidationWorkLive() {
        float[] probs = {0.9f, 0.8f, 0.5f};
        float expectedSum = (float) (Math.log(0.9) + Math.log(0.8) + Math.log(0.5));
        float expectedMean = expectedSum / 3.0f;
        float expectedProd = (float) (0.9 * 0.8 * 0.5);

        assertEquals(
                expectedSum,
                Nn.dloopStageConfidence(probs, DLoopConfidenceMetric.SUM_LOG_PROB).unwrap(),
                1e-6f);
        assertEquals(
                expectedMean,
                Nn.dloopStageConfidence(probs, DLoopConfidenceMetric.MEAN_LOG_PROB).unwrap(),
                1e-6f);
        assertEquals(
                expectedProd,
                Nn.dloopStageConfidence(probs, DLoopConfidenceMetric.PRODUCT_PROB).unwrap(),
                1e-6f);

        assertTrue(Nn.dloopStageConfidence(null, DLoopConfidenceMetric.SUM_LOG_PROB).isErr());
        assertTrue(Nn.dloopStageConfidence(new float[0], DLoopConfidenceMetric.SUM_LOG_PROB).isErr());
        assertTrue(Nn.dloopStageConfidence(probs, 99).isErr());
        assertTrue(Nn.dloopStageConfidence(new float[] {0.9f, Float.NaN}, DLoopConfidenceMetric.SUM_LOG_PROB).isErr());
        assertTrue(Nn.dloopStageConfidence(new float[] {0.9f, -0.1f}, DLoopConfidenceMetric.PRODUCT_PROB).isErr());
    }
}
