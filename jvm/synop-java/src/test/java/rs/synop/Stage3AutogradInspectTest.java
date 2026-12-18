package rs.synop;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Optional;
import org.junit.jupiter.api.Test;
import rs.synop.autograd.Autograd;
import rs.synop.autograd.Autograd.AutogradRuntimeCatalog;
import rs.synop.autograd.Autograd.JvpResult;
import rs.synop.autograd.Autograd.PinnDerivativesResult;
import rs.synop.autograd.DualTensor;
import rs.synop.autograd.ForwardDualGuard;
import rs.synop.autograd.GradAccumulator;
import rs.synop.autograd.GradScaler;
import rs.synop.autograd.GradStore;
import rs.synop.autograd.ImplicitIftSolver;
import rs.synop.autograd.ImplicitIftSolver.FixedPointResult;
import rs.synop.autograd.ImplicitIftSolver.ImplicitVjpResult;
import rs.synop.autograd.LbfgsOptimizer;
import rs.synop.autograd.LrSchedulers;
import rs.synop.autograd.MuonOptimizer;
import rs.synop.autograd.NeuralOdeAdjoint;
import rs.synop.autograd.NeuralOdeAdjoint.OdeAdjointResult;
import rs.synop.autograd.Optimizer;
import rs.synop.autograd.OptimizerConfigs.AdadeltaConfig;
import rs.synop.autograd.OptimizerConfigs.AdafactorConfig;
import rs.synop.autograd.OptimizerConfigs.AdagradConfig;
import rs.synop.autograd.OptimizerConfigs.AdamConfig;
import rs.synop.autograd.OptimizerConfigs.AdamWConfig;
import rs.synop.autograd.OptimizerConfigs.LbfgsConfig;
import rs.synop.autograd.OptimizerConfigs.LbfgsStepResult;
import rs.synop.autograd.OptimizerConfigs.LionConfig;
import rs.synop.autograd.OptimizerConfigs.MuonConfig;
import rs.synop.autograd.OptimizerConfigs.NAdamConfig;
import rs.synop.autograd.OptimizerConfigs.RAdamConfig;
import rs.synop.autograd.OptimizerConfigs.RmspropConfig;
import rs.synop.autograd.OptimizerConfigs.SgdConfig;
import rs.synop.autograd.OptimizerStateDict;
import rs.synop.autograd.OptimizerStateDict.StateTensor;
import rs.synop.autograd.ParamGroup;
import rs.synop.autograd.ReduceLrOnPlateau;
import rs.synop.autograd.Reduction;
import rs.synop.autograd.Tape;
import rs.synop.autograd.TapeLossNode;
import rs.synop.autograd.TrackedTensor;
import rs.synop.core.Tensor;
import rs.synop.inspect.ActivationProbe;
import rs.synop.inspect.ActiveSessionRegistry;
import rs.synop.inspect.GradConflictAnalyzer;
import rs.synop.inspect.GradSnrAnalyzer;
import rs.synop.inspect.Inspect;
import rs.synop.inspect.InspectReport;
import rs.synop.inspect.InspectTypes.ActivationStatsInfo;
import rs.synop.inspect.InspectTypes.AttentionForensicsInfo;
import rs.synop.inspect.InspectTypes.ChannelEqualizationResult;
import rs.synop.inspect.InspectTypes.GradConflictInfo;
import rs.synop.inspect.InspectTypes.GradSnrInfo;
import rs.synop.inspect.InspectTypes.GradStage;
import rs.synop.inspect.InspectTypes.GradTapInfo;
import rs.synop.inspect.InspectTypes.HessianSpectrumResult;
import rs.synop.inspect.InspectTypes.HwTelemetrySampleInfo;
import rs.synop.inspect.InspectTypes.InspectRuntimeCatalog;
import rs.synop.inspect.InspectTypes.LayerQuantMetricsInfo;
import rs.synop.inspect.InspectTypes.MoeRoutingForensicsInfo;
import rs.synop.inspect.InspectTypes.NonFiniteCounts;
import rs.synop.inspect.InspectTypes.ParamDeltaResult;
import rs.synop.inspect.InspectTypes.ParamDistributionInfo;
import rs.synop.inspect.InspectTypes.ParamSpectralInfo;
import rs.synop.inspect.InspectTypes.PluginSummaryInfo;
import rs.synop.inspect.InspectTypes.ProbePointKind;
import rs.synop.inspect.InspectTypes.ProbeSignature;
import rs.synop.inspect.InspectTypes.ProbeStreamRecordInfo;
import rs.synop.inspect.InspectTypes.ProbeWeaveDirectiveInfo;
import rs.synop.inspect.InspectTypes.QuantRecommendationReport;
import rs.synop.inspect.InspectTypes.Severity;
import rs.synop.inspect.InspectTypes.SpikeForensicsInfo;
import rs.synop.inspect.InspectTypes.StepBoundaryMarkerInfo;
import rs.synop.inspect.OnlineWelford;
import rs.synop.inspect.PluginRegistry;
import rs.synop.inspect.ProbeSession;
import rs.synop.inspect.ProbeSessionStream;
import rs.synop.inspect.QuantForensics;
import rs.synop.inspect.TelemetryCollector;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeInspect;

/**
 * Live Stage 3 FFM integration test suite covering 100% of {@code synop_c_autograd.h}
 * (186 C99 symbols, 17 PODs, 5 Panama upcall callback bridges) and {@code synop_c_inspect.h}
 * (76 C99 symbols, 22 PODs).
 */
class Stage3AutogradInspectTest {

    // =========================================================================
    // 1. Exact C99 POD StructLayout Verification (39 / 39 PODs)
    // =========================================================================

    @Test
    void verifyAll17AutogradPodLayouts() {
        assertEquals(16L, NativeAutograd.TAPE_LOSS_NODE_LAYOUT.byteSize());
        assertEquals(24L, NativeAutograd.ADAMW_CONFIG_LAYOUT.byteSize());
        assertEquals(24L, NativeAutograd.ADAM_CONFIG_LAYOUT.byteSize());
        assertEquals(16L, NativeAutograd.SGD_CONFIG_LAYOUT.byteSize());
        assertEquals(24L, NativeAutograd.RMSPROP_CONFIG_LAYOUT.byteSize());
        assertEquals(16L, NativeAutograd.ADAGRAD_CONFIG_LAYOUT.byteSize());
        assertEquals(16L, NativeAutograd.ADADELTA_CONFIG_LAYOUT.byteSize());
        assertEquals(24L, NativeAutograd.NADAM_CONFIG_LAYOUT.byteSize());
        assertEquals(20L, NativeAutograd.RADAM_CONFIG_LAYOUT.byteSize());
        assertEquals(16L, NativeAutograd.LION_CONFIG_LAYOUT.byteSize());
        assertEquals(20L, NativeAutograd.ADAFACTOR_CONFIG_LAYOUT.byteSize());
        assertEquals(24L, NativeAutograd.MUON_CONFIG_LAYOUT.byteSize());
        assertEquals(32L, NativeAutograd.LBFGS_CONFIG_LAYOUT.byteSize());
        assertEquals(16L, NativeAutograd.LBFGS_STEP_RESULT_LAYOUT.byteSize());
        assertEquals(16L, NativeAutograd.FIXED_POINT_INFO_LAYOUT.byteSize());
        assertEquals(16L, NativeAutograd.IMPLICIT_VJP_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeAutograd.AUTOGRAD_RUNTIME_CATALOG_LAYOUT.byteSize());
    }

    @Test
    void verifyAll22InspectPodLayouts() {
        assertEquals(16L, NativeInspect.NON_FINITE_COUNTS_LAYOUT.byteSize());
        assertEquals(88L, NativeInspect.PARAM_SPECTRAL_INFO_LAYOUT.byteSize());
        assertEquals(88L, NativeInspect.PARAM_DISTRIBUTION_INFO_LAYOUT.byteSize());
        assertEquals(48L, NativeInspect.PARAM_DELTA_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeInspect.HESSIAN_SPECTRUM_INFO_LAYOUT.byteSize());
        assertEquals(64L, NativeInspect.ACTIVATION_STATS_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeInspect.CHANNEL_EQUALIZATION_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeInspect.GRAD_CONFLICT_INFO_LAYOUT.byteSize());
        assertEquals(40L, NativeInspect.GRAD_SNR_INFO_LAYOUT.byteSize());
        assertEquals(48L, NativeInspect.LAYER_QUANT_METRICS_INFO_LAYOUT.byteSize());
        assertEquals(80L, NativeInspect.QUANT_PATH_REC_INFO_LAYOUT.byteSize());
        assertEquals(32L, NativeInspect.QUANT_RECOMMENDATION_HEADER_LAYOUT.byteSize());
        assertEquals(24L, NativeInspect.ATTENTION_FORENSICS_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeInspect.MOE_ROUTING_FORENSICS_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeInspect.SPIKE_FORENSICS_INFO_LAYOUT.byteSize());
        assertEquals(40L, NativeInspect.HW_TELEMETRY_SAMPLE_INFO_LAYOUT.byteSize());
        assertEquals(32L, NativeInspect.PROBE_WEAVE_DIRECTIVE_INFO_LAYOUT.byteSize());
        assertEquals(32L, NativeInspect.GRAD_TAP_INFO_LAYOUT.byteSize());
        assertEquals(88L, NativeInspect.PROBE_STREAM_RECORD_INFO_LAYOUT.byteSize());
        assertEquals(32L, NativeInspect.STEP_BOUNDARY_MARKER_INFO_LAYOUT.byteSize());
        assertEquals(192L, NativeInspect.PLUGIN_SUMMARY_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeInspect.INSPECT_RUNTIME_CATALOG_LAYOUT.byteSize());
    }

    // =========================================================================
    // 2. Autograd: Reverse-Mode Tape & Losses
    // =========================================================================

    @Test
    void tapeForwardAndBackwardFromLoss() {
        try (Tape tape = Tape.create().unwrap();
                Tensor xTensor = Tensor.fromF32(new float[] {2.0f, 3.0f}, new long[] {1, 2}).unwrap();
                Tensor wTensor = Tensor.fromF32(new float[] {4.0f, -1.0f}, new long[] {2, 1}).unwrap();
                Tensor target = Tensor.fromF32(new float[] {1.0f}, new long[] {1, 1}).unwrap();
                TrackedTensor x = tape.leaf(xTensor, true).unwrap();
                TrackedTensor w = tape.leaf(wTensor, true).unwrap();
                TrackedTensor y = tape.matmul(x, w, false).unwrap()) {
            assertTrue(x.requiresGrad().unwrap());
            int xId = x.id().unwrap();
            try (Tensor yVal = y.tensor().unwrap()) {
                assertEquals(5.0f, yVal.toF32Array().unwrap()[0], 1e-4f);
            }
            TapeLossNode lossNode = tape.mseLoss(y, target).unwrap();
            assertEquals(16.0, lossNode.loss(), 1e-4);

            try (GradStore grads = tape.backwardFromLoss(lossNode.nodeId()).unwrap()) {
                Optional<Tensor> dxOpt = grads.get(x).unwrap();
                Optional<Tensor> dxByIdOpt = grads.getById(xId).unwrap();
                Optional<Tensor> dwOpt = grads.get(w).unwrap();
                assertTrue(dxOpt.isPresent());
                assertTrue(dxByIdOpt.isPresent());
                assertTrue(dwOpt.isPresent());
                try (Tensor dx = dxOpt.get();
                        Tensor dxById = dxByIdOpt.get();
                        Tensor dw = dwOpt.get()) {
                    // loss = (5 - 1)^2 = 16; dL/dy = 8; dL/dx = 8 * w^T = [32, -8]
                    float[] dxVals = dx.toF32Array().unwrap();
                    assertEquals(32.0f, dxVals[0], 1e-3f);
                    assertEquals(-8.0f, dxVals[1], 1e-3f);
                    assertArrayEquals(dxVals, dxById.toF32Array().unwrap(), 1e-5f);
                    // dL/dw = x^T * 8 = [16, 24]
                    float[] dwVals = dw.toF32Array().unwrap();
                    assertEquals(16.0f, dwVals[0], 1e-3f);
                    assertEquals(24.0f, dwVals[1], 1e-3f);
                }
            }
        }
    }

    @Test
    void tapeUnaryActivationsAndLosses() {
        try (Tape tape = Tape.create().unwrap();
                Tensor aTensor = Tensor.fromF32(new float[] {0.5f, 1.5f, 2.0f, -0.5f}, new long[] {2, 2}).unwrap();
                Tensor tgt = Tensor.fromF32(new float[] {0.0f, 1.0f, 1.0f, 0.0f}, new long[] {2, 2}).unwrap();
                TrackedTensor a = tape.leaf(aTensor, true).unwrap();
                TrackedTensor r = tape.relu(a).unwrap();
                TrackedTensor g = tape.gelu(r).unwrap();
                TrackedTensor s = tape.silu(g).unwrap();
                TrackedTensor c = tape.clamp(s, -10.0f, 10.0f).unwrap();
                TrackedTensor sc = tape.scale(c, 0.5f).unwrap()) {
            TapeLossNode smooth = tape.smoothL1Loss(sc, tgt, 1.0f, Reduction.MEAN).unwrap();
            assertTrue(Double.isFinite(smooth.loss()) && smooth.loss() >= 0.0);
            try (Tensor gradOut = Tensor.onesF32(new long[] {2, 2}).unwrap();
                    GradStore gs = tape.backward(sc, gradOut).unwrap()) {
                assertTrue(gs.get(a).unwrap().isPresent());
                gs.get(a).unwrap().get().close();
            }
        }
    }

    // =========================================================================
    // 3. Autograd: Complete 12-Optimizer Suite + ParamGroup + StateDict + L-BFGS Upcall
    // =========================================================================

    @Test
    void optimizersAdamWParamGroupsStateDictAndFirstOrderSuite() {
        try (Tensor p0 = Tensor.fromF32(new float[] {1.0f, 2.0f}, new long[] {2}).unwrap();
                Tensor p1 = Tensor.fromF32(new float[] {-1.0f, 0.5f}, new long[] {2}).unwrap();
                Tensor g0 = Tensor.fromF32(new float[] {0.1f, -0.2f}, new long[] {2}).unwrap();
                Tensor g1 = Tensor.fromF32(new float[] {0.3f, 0.4f}, new long[] {2}).unwrap();
                ParamGroup pg0 = ParamGroup.create(new long[] {0L}, 1e-2f, 0.01f).unwrap();
                ParamGroup pg1 = ParamGroup.create(new long[] {1L}, 5e-3f, 0.0f).unwrap()) {
            assertEquals(1e-2f, pg0.lr().unwrap(), 1e-6f);
            assertEquals(0.01f, pg0.weightDecay().unwrap(), 1e-6f);
            assertArrayEquals(new long[] {0L}, pg0.indices().unwrap());

            try (Optimizer opt = Optimizer.adamWWithParamGroups(
                    new Tensor[] {p0, p1},
                    new ParamGroup[] {pg0, pg1},
                    AdamWConfig.defaults()).unwrap()) {
                opt.setGroupLr(1L, 2e-3f).unwrap();
                float totalNorm = opt.stepVerified(new Tensor[] {p0, p1}, new Tensor[] {g0, g1}, 10.0f).unwrap();
                assertTrue(totalNorm > 0.0f && Float.isFinite(totalNorm));
                assertEquals(1, opt.stepCount().unwrap());
                assertTrue(opt.stateNumel().isErr());

                try (OptimizerStateDict sd = opt.stateDict().unwrap()) {
                    assertEquals(1, sd.stepCount().unwrap());
                    assertFalse(sd.optimizerType().unwrap().isEmpty());
                    long tCount = sd.tensorCount().unwrap();
                    assertTrue(tCount > 0L);
                    String k0 = sd.tensorKeyAt(0L).unwrap();
                    StateTensor st0 = sd.getTensor(k0).unwrap();
                    assertTrue(st0.values().length > 0);
                    opt.loadStateDict(sd).unwrap();
                }
            }

            // StateDict manual construction & insert/get
            try (OptimizerStateDict custom = OptimizerStateDict.create("adamw", 7).unwrap()) {
                assertEquals("adamw", custom.optimizerType().unwrap());
                assertEquals(7, custom.stepCount().unwrap());
                custom.insertTensor("m.0", new long[] {2L}, new float[] {0.25f, -0.5f}).unwrap();
                StateTensor fetched = custom.getTensor("m.0").unwrap();
                assertArrayEquals(new long[] {2L}, fetched.dims());
                assertArrayEquals(new float[] {0.25f, -0.5f}, fetched.values(), 1e-6f);
            }

            // Smoke all other standard optimizers
            Tensor[] oneP = new Tensor[] {p0};
            Tensor[] oneG = new Tensor[] {g0};
            try (Optimizer adamW = Optimizer.adamW(oneP, AdamWConfig.defaults()).unwrap();
                    Optimizer adam = Optimizer.adam(oneP, AdamConfig.defaults()).unwrap();
                    Optimizer sgd = Optimizer.sgd(oneP, SgdConfig.defaults()).unwrap();
                    Optimizer rms = Optimizer.rmsprop(oneP, RmspropConfig.defaults()).unwrap();
                    Optimizer adagrad = Optimizer.adagrad(oneP, AdagradConfig.defaults()).unwrap();
                    Optimizer adadelta = Optimizer.adadelta(oneP, AdadeltaConfig.defaults()).unwrap();
                    Optimizer nadam = Optimizer.nAdam(oneP, NAdamConfig.defaults()).unwrap();
                    Optimizer radam = Optimizer.rAdam(oneP, RAdamConfig.defaults()).unwrap();
                    Optimizer lion = Optimizer.lion(oneP, LionConfig.defaults()).unwrap();
                    Optimizer adafactor = Optimizer.adafactor(oneP, AdafactorConfig.defaults()).unwrap()) {
                adamW.setLr(5e-3f).unwrap();
                assertEquals(5e-3f, adamW.lr().unwrap(), 1e-6f);
                adamW.step(oneP, oneG).unwrap();
                adam.step(oneP, oneG).unwrap();
                sgd.step(oneP, oneG).unwrap();
                rms.step(oneP, oneG).unwrap();
                adagrad.step(oneP, oneG).unwrap();
                adadelta.step(oneP, oneG).unwrap();
                nadam.step(oneP, oneG).unwrap();
                radam.step(oneP, oneG).unwrap();
                lion.step(oneP, oneG).unwrap();
                adafactor.step(oneP, oneG).unwrap();
                assertTrue(adafactor.stateNumel().unwrap() > 0L);
                assertEquals(1, lion.stepCount().unwrap());
            }
        }
    }

    @Test
    void muonAndLiveLbfgsUpcallClosure() {
        // Muon Newton-Schulz + step
        float[] mat = new float[] {1.0f, 0.2f, -0.1f, 2.0f};
        float[] ortho = MuonOptimizer.newtonSchulz5(mat, 2L, 2L, 5L, 1e-7f).unwrap();
        assertEquals(4, ortho.length);
        try (Tensor w = Tensor.fromF32(new float[] {1.0f, 0.5f, -0.5f, 1.0f}, new long[] {2, 2}).unwrap();
                Tensor g = Tensor.fromF32(new float[] {0.1f, -0.2f, 0.3f, 0.1f}, new long[] {2, 2}).unwrap();
                MuonOptimizer muon = MuonOptimizer.create(MuonConfig.defaults()).unwrap()) {
            muon.step(new Tensor[] {w}, new Tensor[] {g}).unwrap();
            assertEquals(1L, muon.stepCount().unwrap());
        }

        // L-BFGS via real Panama Linker.upcallStub: minimize f(x) = 0.5*((x0 - 3)^2 + (x1 + 2)^2)
        try (LbfgsOptimizer lbfgs = LbfgsOptimizer.create(LbfgsConfig.defaults()).unwrap()) {
            double[] x = new double[] {0.0, 0.0};
            LbfgsStepResult res = null;
            for (int iter = 0; iter < 5; iter++) {
                res = lbfgs.stepClosure(x, (cur, outGrad) -> {
                    double d0 = cur[0] - 3.0;
                    double d1 = cur[1] + 2.0;
                    outGrad[0] = d0;
                    outGrad[1] = d1;
                    return 0.5 * (d0 * d0 + d1 * d1);
                }).unwrap();
            }
            assertNotNull(res);
            assertTrue(res.loss() < 1e-6, "L-BFGS should converge to minimum; loss=" + res.loss());
            assertEquals(3.0, x[0], 1e-3);
            assertEquals(-2.0, x[1], 1e-3);
            lbfgs.reset().unwrap();
        }
    }

    @Test
    void clipVerifyScalerAccumulatorAndAll9Schedulers() {
        try (Tensor p = Tensor.fromF32(new float[] {1.0f, 2.0f}, new long[] {2}).unwrap();
                Tensor g = Tensor.fromF32(new float[] {3.0f, 4.0f}, new long[] {2}).unwrap();
                Optimizer opt = Optimizer.sgd(new Tensor[] {p}, SgdConfig.defaults()).unwrap();
                GradScaler scaler = GradScaler.create(1024.0f, 2.0f, 0.5f, 10L).unwrap();
                GradAccumulator acc = GradAccumulator.create().unwrap()) {
            assertEquals(5.0f, Autograd.verifyGrads(new Tensor[] {g}).unwrap(), 1e-4f);
            float preClipNorm = Autograd.clipGradNorm(new Tensor[] {g}, 2.5f).unwrap();
            assertEquals(5.0f, preClipNorm, 1e-4f);

            assertEquals(1024.0f, scaler.scale().unwrap(), 1e-3f);
            assertEquals(0L, scaler.skippedSteps().unwrap());
            scaler.scaleGradsInplace(new Tensor[] {g}).unwrap();
            assertTrue(scaler.stepAndUpdate(opt, new Tensor[] {p}, new Tensor[] {g}).unwrap());

            try (Tensor m1 = Tensor.fromF32(new float[] {2.0f, 4.0f}, new long[] {2}).unwrap();
                    Tensor m2 = Tensor.fromF32(new float[] {6.0f, 8.0f}, new long[] {2}).unwrap()) {
                acc.addMicroGrads(new Tensor[] {m1}).unwrap();
                acc.addMicroGrads(new Tensor[] {m2}).unwrap();
                assertEquals(2L, acc.microSteps().unwrap());
                assertEquals(1L, acc.tensorCount().unwrap());
                Tensor[] means = acc.finishMean().unwrap();
                assertEquals(1, means.length);
                try (Tensor mean = means[0]) {
                    assertArrayEquals(new float[] {4.0f, 6.0f}, mean.toF32Array().unwrap(), 1e-4f);
                }
            }
        }

        // All 9 LR schedulers
        assertTrue(LrSchedulers.cosineWarmupLr(1e-3f, 1e-5f, 10L, 100L, 5L).unwrap() > 0.0f);
        assertEquals(1e-4f, LrSchedulers.stepLr(1e-3f, 10L, 0.1f, 10L).unwrap(), 1e-6f);
        assertEquals(1e-4f, LrSchedulers.multiStepLr(1e-3f, new long[] {5L, 15L}, 0.1f, 10L).unwrap(), 1e-6f);
        assertEquals(0.9f, LrSchedulers.exponentialLr(1.0f, 0.9f, 1L).unwrap(), 1e-5f);
        assertTrue(LrSchedulers.linearLr(1e-3f, 0.1f, 1.0f, 10L, 5L).unwrap() > 1e-4f);
        assertTrue(LrSchedulers.polynomialLr(1e-3f, 0.0f, 10L, 2.0f, 5L).unwrap() > 0.0f);
        assertTrue(LrSchedulers.oneCycleLr(1e-2f, 100L, 0.3f, 25.0f, 1e4f, 30L).unwrap() > 0.0f);
        assertTrue(LrSchedulers.cosineWarmRestartsLr(1e-3f, 10L, 2L, 0.0f, 5L).unwrap() > 0.0f);

        try (ReduceLrOnPlateau plateau = ReduceLrOnPlateau.create(1e-2f, 0.5f, 1L, 1e-5f).unwrap()) {
            assertEquals(1e-2f, plateau.lr().unwrap(), 1e-6f);
            plateau.stepMetric(1.0f).unwrap();
            plateau.stepMetric(1.1f).unwrap();
            float reduced = plateau.stepMetric(1.2f).unwrap();
            assertTrue(reduced < 1e-2f);
        }
    }

    // =========================================================================
    // 4. Autograd: Forward-Mode AD, Live Upcall JVP/kth/PINN/HVP, IFT & Neural ODE
    // =========================================================================

    @Test
    void forwardDualGuardDualTensorAndLiveUpcallJvpKthPinnHvp() {
        assertTrue(ForwardDualGuard.maxDepth() >= 4);
        assertEquals(0, ForwardDualGuard.currentLevel());
        assertEquals(3, ForwardDualGuard.verifyNestedEnter(3L).unwrap());

        try (Tensor x = Tensor.fromF32(new float[] {2.0f, 3.0f}, new long[] {2}).unwrap();
                Tensor v = Tensor.fromF32(new float[] {1.0f, 1.0f}, new long[] {2}).unwrap();
                ForwardDualGuard guard = ForwardDualGuard.enter().unwrap()) {
            assertEquals(1, guard.nestingDepth().unwrap());
            assertEquals(0, guard.parentLevel().unwrap());
            int lvl = guard.level().unwrap();
            assertTrue(lvl > 0);
            try (DualTensor d = guard.makeDual(x, v).unwrap();
                    DualTensor dSq = d.powU32(2).unwrap();
                    DualTensor dPlus = dSq.addScalar(1.0f).unwrap()) {
                assertEquals(1, dPlus.nestingOrder().unwrap());
                try (Tensor primal = dPlus.primal().unwrap();
                        Tensor tan = guard.unpackTangent(dPlus).unwrap().orElseThrow()) {
                    assertArrayEquals(new float[] {5.0f, 10.0f}, primal.toF32Array().unwrap(), 1e-4f);
                    // d/dx (x^2 + 1) = 2x => [4, 6]
                    assertArrayEquals(new float[] {4.0f, 6.0f}, tan.toF32Array().unwrap(), 1e-4f);
                }
            }
        }

        // Live Panama Linker.upcallStub JVP, k-th directional derivative, PINN PDE derivatives, and HVP
        try (Tensor x = Tensor.fromF32(new float[] {2.0f}, new long[] {1}).unwrap();
                Tensor v = Tensor.fromF32(new float[] {1.0f}, new long[] {1}).unwrap()) {
            // f(x) = x^3 => f(2)=8, f'(2)=12, f''(2)=12, f'''(2)=6
            try (JvpResult jvpRes = Autograd.jvp(d -> d.powU32(3).unwrap(), x, v).unwrap()) {
                assertEquals(8.0f, jvpRes.primal().toF32Array().unwrap()[0], 1e-3f);
                assertEquals(12.0f, jvpRes.tangent().toF32Array().unwrap()[0], 1e-3f);
            }
            try (Tensor d3 = Autograd.kthDirectionalDerivative(d -> d.powU32(3).unwrap(), x, v, 3L).unwrap()) {
                assertEquals(6.0f, d3.toF32Array().unwrap()[0], 1e-2f);
            }
            try (PinnDerivativesResult pinn = Autograd.pinnPdeDerivatives(d -> d.powU32(3).unwrap(), x, v).unwrap()) {
                assertEquals(8.0f, pinn.u().toF32Array().unwrap()[0], 1e-3f);
                assertEquals(12.0f, pinn.d1().toF32Array().unwrap()[0], 1e-3f);
                assertEquals(12.0f, pinn.d2().toF32Array().unwrap()[0], 1e-2f);
            }
            // grad_fn(x) = 3 * x^2 => HVP(2, 1) = 6 * 2 = 12
            try (Tensor hv = Autograd.hvp(d -> {
                try (DualTensor sq = d.powU32(2).unwrap()) {
                    return sq.scale(3.0f).unwrap();
                }
            }, x, v).unwrap()) {
                assertEquals(12.0f, hv.toF32Array().unwrap()[0], 1e-3f);
            }
        }

        // Matrix-free quadratic HVP: H = [[2, 0], [0, 5]], v = [3, 4] => [6, 20]
        try (Tensor hMat = Tensor.fromF32(new float[] {2.0f, 0.0f, 0.0f, 5.0f}, new long[] {2, 2}).unwrap();
                Tensor pt = Tensor.fromF32(new float[] {1.0f, 1.0f}, new long[] {2}).unwrap();
                Tensor vec = Tensor.fromF32(new float[] {3.0f, 4.0f}, new long[] {2}).unwrap();
                Tensor hv = Autograd.hvpQuadratic(hMat, pt, vec).unwrap()) {
            assertArrayEquals(new float[] {6.0f, 20.0f}, hv.toF32Array().unwrap(), 1e-4f);
        }
    }

    @Test
    void liveUpcallImplicitFixedPointAndNeuralOdeAdjoint() {
        // IFT fixed point: g(z) = 0.5 * z + 1.0 => z* = 2.0
        try (ImplicitIftSolver solver = ImplicitIftSolver.create(200L, 1e-6).unwrap();
                Tensor z0 = Tensor.fromF32(new float[] {0.0f, 0.0f}, new long[] {2}).unwrap();
                Tensor half = Tensor.fromF32(new float[] {0.5f, 0.5f}, new long[] {2}).unwrap();
                Tensor ones = Tensor.fromF32(new float[] {1.0f, 1.0f}, new long[] {2}).unwrap()) {
            try (FixedPointResult fp = solver.solveFixedPoint(z0, z -> {
                try (Tensor scaled = z.mul(half).unwrap()) {
                    return scaled.add(ones).unwrap();
                }
            }).unwrap()) {
                assertTrue(fp.info().iterations() > 0);
                assertTrue(fp.info().residual() < 1e-5);
                assertArrayEquals(new float[] {2.0f, 2.0f}, fp.zStar().toF32Array().unwrap(), 1e-4f);

                // Implicit VJP: J_z^T = 0.5*I, J_theta^T = I, dl_dz = [1, 1] => w = (I - 0.5I)^-1 [1,1] = [2, 2]
                try (Tensor dlDz = Tensor.fromF32(new float[] {1.0f, 1.0f}, new long[] {2}).unwrap();
                        Tensor jzT = Tensor.fromF32(new float[] {0.5f, 0.0f, 0.0f, 0.5f}, new long[] {2, 2}).unwrap();
                        Tensor jthT = Tensor.fromF32(new float[] {1.0f, 0.0f, 0.0f, 1.0f}, new long[] {2, 2}).unwrap();
                        ImplicitVjpResult vjp = solver.implicitVjpLinear(fp.zStar(), dlDz, jzT, jthT).unwrap()) {
                    assertTrue(vjp.info().residual() < 1e-4);
                    assertArrayEquals(new float[] {2.0f, 2.0f}, vjp.gradTheta().toF32Array().unwrap(), 1e-3f);
                }
            }
        }

        // Neural ODE RK4 + Adjoint backward: dz/dt = -z => z(1) = e^-1 * z(0)
        try (NeuralOdeAdjoint ode = NeuralOdeAdjoint.create(20L).unwrap();
                Tensor z0 = Tensor.fromF32(new float[] {2.0f}, new long[] {1}).unwrap();
                Tensor negOne = Tensor.fromF32(new float[] {-1.0f}, new long[] {1}).unwrap();
                Tensor dlDz1 = Tensor.fromF32(new float[] {1.0f}, new long[] {1}).unwrap()) {
            assertEquals(20L, ode.numSteps().unwrap());
            try (Tensor z1 = ode.integrateRk4(z0, 0.0f, 1.0f, (z, t) -> z.mul(negOne).unwrap()).unwrap()) {
                float expectedZ1 = (float) (2.0 * Math.exp(-1.0));
                assertEquals(expectedZ1, z1.toF32Array().unwrap()[0], 1e-4f);

                // For f(z, t) = theta * z with theta = -1: vjp_z = -az, vjp_theta = az * z
                try (OdeAdjointResult adj = ode.backwardAdjoint(
                        z1,
                        dlDz1,
                        new long[] {1L},
                        0.0f,
                        1.0f,
                        (z, t) -> z.mul(negOne).unwrap(),
                        (z, az, t) -> az.mul(negOne).unwrap(),
                        (z, az, t) -> az.mul(z).unwrap()).unwrap()) {
                    assertEquals(2.0f, adj.z0Reconstructed().toF32Array().unwrap()[0], 1e-3f);
                    assertEquals((float) Math.exp(-1.0), adj.gradZ0().toF32Array().unwrap()[0], 1e-3f);
                    assertTrue(Float.isFinite(adj.gradTheta().toF32Array().unwrap()[0]));
                }
            }
        }
    }

    @Test
    void autogradRuntimeCatalog() {
        AutogradRuntimeCatalog cat = Autograd.runtimeCatalog().unwrap();
        assertEquals(55, cat.exportedSymbolCount());
        assertEquals(12, cat.optimizerCount());
        assertEquals(9, cat.schedulerCount());
        assertTrue(cat.maxForwardDualNesting() >= 4);
    }

    // =========================================================================
    // 5. Inspect: Forensics, Probes, Quant Sensitivity, ProbeSession & Catalog
    // =========================================================================

    @Test
    void inspectNonFiniteParamGeometryHessianAndSimilarity() {
        try (Tensor dirty = Tensor.fromF32(
                        new float[] {1.0f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY},
                        new long[] {4}).unwrap()) {
            NonFiniteCounts nf = Inspect.scanNonFinite(dirty).unwrap();
            assertEquals(1L, nf.nanCount());
            assertEquals(2L, nf.infCount());
        }

        try (Tensor wA = Tensor.fromF32(
                        new float[] {1.0f, 0.1f, 0.2f, 2.0f, -0.3f, 0.5f, 0.4f, -0.2f, 1.5f},
                        new long[] {3, 3}).unwrap();
                Tensor wB = Tensor.fromF32(
                        new float[] {1.1f, 0.1f, 0.2f, 2.0f, -0.2f, 0.5f, 0.4f, -0.2f, 1.6f},
                        new long[] {3, 3}).unwrap()) {
            ParamSpectralInfo spec = Inspect.analyzeParamSpectral(wA, 10, 42L).unwrap();
            assertEquals(10, spec.pathId());
            assertEquals(3, spec.rows());
            assertEquals(3, spec.cols());
            assertTrue(spec.sigmaMax() >= spec.sigmaMin() && spec.frobeniusNorm() > 0.0);

            ParamDistributionInfo dist = Inspect.analyzeParamDistribution(wA, 10, 42L).unwrap();
            assertEquals(9L, dist.numel());
            assertEquals(0L, dist.nonFiniteCount());
            assertTrue(dist.l2Norm() > 0.0);

            ParamDeltaResult delta = Inspect.analyzeParamDelta(wA, wB, 10, 1L, 2L, 42L).unwrap();
            assertEquals(1L, delta.info().stepA());
            assertEquals(2L, delta.info().stepB());
            assertTrue(delta.info().deltaFroNorm() > 0.0);
            assertTrue(delta.info().cosineSimilarity() > 0.99);
            assertEquals(delta.info().angleCount(), delta.principalAnglesRad().length);
        }

        // Symmetric positive-definite Hessian [[4, 0], [0, 1]]
        try (Tensor hess = Tensor.fromF32(new float[] {4.0f, 0.0f, 0.0f, 1.0f}, new long[] {2, 2}).unwrap()) {
            HessianSpectrumResult hRes = Inspect.analyzeHessianMatrix(hess, 2L, 8L, 7L).unwrap();
            assertEquals(4.0, hRes.info().sharpnessLambdaMax(), 0.2);
            assertEquals(0, hRes.info().negativeCurvatureCount());
            assertTrue(hRes.topEigenvalues().length > 0);
        }

        // Linear CKA & Procrustes on identical matrices
        try (Tensor rep = Tensor.fromF32(
                        new float[] {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
                        new long[] {3, 2}).unwrap()) {
            assertEquals(1.0, Inspect.linearCka(rep, rep, 1e-8).unwrap(), 1e-4);
            assertEquals(0.0, Inspect.orthogonalProcrustes(rep, rep, 1e-8).unwrap(), 1e-4);
        }
    }

    @Test
    void inspectActivationGradConflictSnrQuantAndDomainForensics() {
        // ActivationProbe + SmoothQuant channel equalization
        try (ActivationProbe probe = ActivationProbe.create(3.0, 0.5f, 1e-5f).unwrap();
                Tensor act = Tensor.fromF32(new float[] {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, new long[] {2, 3}).unwrap();
                Tensor w = Tensor.fromF32(new float[] {0.5f, 1.0f, 0.25f, 0.75f, 0.5f, 1.5f}, new long[] {2, 3}).unwrap()) {
            probe.observe(101, act).unwrap();
            ActivationStatsInfo stats = probe.finalizePath(101).unwrap();
            assertEquals(6L, stats.count());
            assertEquals(3.5, stats.mean(), 1e-4);

            ChannelEqualizationResult eq = probe.channelEqualization(101, w).unwrap();
            assertEquals(3, eq.scales().length);
            assertEquals(3, eq.info().scaleCount());
        }

        // GradConflictAnalyzer + GradSnrAnalyzer + GradTap validation
        try (GradConflictAnalyzer conflict = GradConflictAnalyzer.create(GradStage.PRE_SYNC, 1e-8).unwrap();
                GradSnrAnalyzer snr = GradSnrAnalyzer.create(1e-8).unwrap();
                Tensor gPos = Tensor.fromF32(new float[] {1.0f, 0.0f}, new long[] {2}).unwrap();
                Tensor gNeg = Tensor.fromF32(new float[] {-1.0f, 0.0f}, new long[] {2}).unwrap()) {
            conflict.submit(1L, 10, GradStage.PRE_SYNC, gPos).unwrap();
            conflict.submit(1L, 20, GradStage.PRE_SYNC, gNeg).unwrap();
            assertEquals(1L, conflict.finalizeTask(1L).unwrap());
            GradConflictInfo[] items = conflict.copyResults().unwrap();
            assertEquals(1, items.length);
            assertTrue(items[0].isConflicting());
            assertEquals(-1.0, items[0].cosineSimilarity(), 1e-4);

            snr.observe(10, gPos).unwrap();
            snr.observe(10, gPos).unwrap();
            GradSnrInfo snrInfo = snr.finalizePath(10, 2.0, 1e-3).unwrap();
            assertEquals(2, snrInfo.sampleCount());
            assertEquals(1.0, snrInfo.meanGradL2(), 1e-4);
        }

        GradTapInfo tapIn = new GradTapInfo(0xFFL, 42L, 7, 11, 3, GradStage.POST_SYNC, (byte) 1, (short) 2);
        GradTapInfo tapOut = Inspect.validateGradTap(tapIn).unwrap();
        assertEquals(tapIn, tapOut);

        // N-Shadow QuantSensitivityForensics
        try (QuantForensics qf = QuantForensics.create(
                        new String[] {"gguf_q8_0", "gguf_q4_0"}, "bf16", 20.0f).unwrap();
                Tensor clean = Tensor.fromF32(
                        new float[] {
                            0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f,
                            0.9f, -1.0f, 0.25f, -0.35f, 0.45f, -0.55f, 0.65f, -0.75f,
                            0.15f, -0.25f, 0.35f, -0.45f, 0.55f, -0.65f, 0.75f, -0.85f,
                            0.95f, -0.05f, 0.12f, -0.22f, 0.32f, -0.42f, 0.52f, -0.62f
                        },
                        new long[] {32}).unwrap()) {
            qf.observe(500, clean).unwrap();
            Optional<LayerQuantMetricsInfo> m = qf.metricsFor(500, "gguf_q8_0").unwrap();
            assertTrue(m.isPresent());
            assertTrue(m.get().sqnrDb() > 20.0);

            QuantRecommendationReport rep = qf.recommend(false, 20.0f, 1L).unwrap();
            assertEquals(1L, rep.header().reportEpoch());
            assertEquals(1, rep.recommendations().length);
            assertFalse(rep.recommendations()[0].recommendedFormat().isEmpty());
        }

        // Domain Forensics: Attention, MoE routing, SNN spike rates
        try (Tensor attn = Tensor.fromF32(new float[] {0.7f, 0.2f, 0.1f, 0.6f, 0.3f, 0.1f}, new long[] {1, 2, 3}).unwrap();
                Tensor spikes = Tensor.fromF32(new float[] {0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f}, new long[] {3, 2}).unwrap()) {
            AttentionForensicsInfo attnInfo = Inspect.analyzeAttentionWeights(attn).unwrap();
            assertTrue(attnInfo.meanEntropyNats() > 0.0);
            assertTrue(attnInfo.sinkTokenMassPos0() > 0.5);

            MoeRoutingForensicsInfo moeInfo = Inspect.analyzeMoeRouting(new long[] {100L, 100L, 0L, 50L}).unwrap();
            assertEquals(4, moeInfo.numExperts());
            assertEquals(1, moeInfo.deadExpertCount());

            SpikeForensicsInfo spikeInfo = Inspect.analyzeSpikeRates(spikes).unwrap();
            assertTrue(spikeInfo.meanFiringRate() > 0.0 && spikeInfo.meanFiringRate() <= 1.0);
        }
    }

    @Test
    void inspectWelfordTelemetryReportProbeSessionAndCatalog() {
        try (OnlineWelford w = OnlineWelford.create().unwrap()) {
            w.updateF32(new float[] {1.0f, 2.0f, 3.0f, 4.0f}).unwrap();
            assertEquals(4L, w.count().unwrap());
            assertEquals(2.5, w.mean().unwrap(), 1e-5);
            assertTrue(w.variance().unwrap() > 0.0);
            assertTrue(w.std().unwrap() > 0.0);
            assertTrue(w.l2Norm().unwrap() > 0.0);
            assertTrue(Double.isFinite(w.skewness().unwrap()));
            assertTrue(Double.isFinite(w.excessKurtosis().unwrap()));
        }

        try (TelemetryCollector tc = TelemetryCollector.create(8L).unwrap()) {
            tc.record(1024L, 2048L, 10L, 500L).unwrap();
            tc.record(2048L, 4096L, 20L, 800L).unwrap();
            assertEquals(4096L, tc.maxPeakBytes().unwrap());
            HwTelemetrySampleInfo[] snap = tc.snapshot().unwrap();
            assertEquals(2, snap.length);
            assertEquals(4096L, snap[1].peakBytes());
        }

        try (InspectReport rep = InspectReport.create(42L).unwrap()) {
            rep.pushFinding(Severity.WARN, 1, "high kurtosis").unwrap();
            assertFalse(rep.hasCritical().unwrap());
            rep.pushFinding(Severity.CRITICAL, 2, "NaN gradient").unwrap();
            assertTrue(rep.hasCritical().unwrap());
            assertEquals(1L, rep.countBySeverity(Severity.WARN).unwrap());
            assertEquals(1L, rep.countBySeverity(Severity.CRITICAL).unwrap());
        }

        // Live ProbeSession + ActiveSessionRegistry + ProbeSessionStream + PluginRegistry
        try (ActiveSessionRegistry reg = ActiveSessionRegistry.create().unwrap()) {
            assertTrue(reg.isDetached().unwrap());
            assertEquals(0L, reg.activeSessionCount().unwrap());

            ProbeWeaveDirectiveInfo dir = new ProbeWeaveDirectiveInfo(
                    1L, 99L, 7, 1, (short) 1, ProbePointKind.FORWARD, (byte) 0);
            try (ProbeSession session = reg.attachGlobal(
                    ProbeSignature.FORWARD_TAP, new ProbeWeaveDirectiveInfo[] {dir}, 16L, 65536L).unwrap()) {
                assertFalse(reg.isDetached().unwrap());
                assertEquals(1L, reg.activeSessionCount().unwrap());
                long sessId = session.id().unwrap();
                assertEquals(ProbeSignature.FORWARD_TAP, session.activeSignatureBits().unwrap());

                try (ProbeSessionStream stream = session.stream().unwrap()) {
                    assertEquals(sessId, stream.sessionId().unwrap());
                    assertFalse(stream.isClosed().unwrap());
                    assertEquals(ProbeSignature.FORWARD_TAP, stream.activeSignatureBits().unwrap());

                    ProbeStreamRecordInfo rec = new ProbeStreamRecordInfo(
                            1L, 10L, 99L, 0L, 0.5, 0.1, 1.2, -0.5, 1.5, 7, 64, ProbePointKind.FORWARD);
                    assertEquals(1L, reg.emitTap(ProbeSignature.FORWARD_TAP, rec).unwrap());
                    assertTrue(stream.publishRecord(rec).unwrap());
                    assertEquals(2L, stream.publishedCount().unwrap());
                    assertEquals(0L, stream.droppedCount().unwrap());

                    assertEquals(2L, stream.drainRecords().unwrap());
                    ProbeStreamRecordInfo[] drained = stream.copyDrainedRecords().unwrap();
                    assertEquals(2, drained.length);
                    assertEquals(7, drained[0].pathId());
                }

                StepBoundaryMarkerInfo marker = new StepBoundaryMarkerInfo(10L, 2L, 1L, 0L);
                reg.pushStepBoundary(marker).unwrap();
                assertEquals(marker, reg.latestStepBoundary().unwrap());

                long published = session.detach().unwrap();
                assertEquals(2L, published);
            }
            assertTrue(reg.isDetached().unwrap());
        }

        try (PluginRegistry preg = PluginRegistry.create().unwrap()) {
            PluginSummaryInfo[] summaries = preg.summaries().unwrap();
            assertNotNull(summaries);
        }

        InspectRuntimeCatalog cat = Inspect.runtimeCatalog().unwrap();
        assertEquals(53, cat.exportedSymbolCount());
        assertEquals(32, cat.gradTapBytes());
        assertEquals(32, cat.probeWeaveDirectiveBytes());
        assertEquals(32, cat.stepBoundaryMarkerBytes());
        assertTrue(cat.hwTelemetrySampleBytes() > 0);
        assertTrue(cat.paramGeometryConfigBytes() > 0);
    }
}
