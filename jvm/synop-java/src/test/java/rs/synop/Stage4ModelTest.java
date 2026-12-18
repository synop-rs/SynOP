package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.invoke.MethodHandle;
import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Optional;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import rs.synop.core.Tensor;
import rs.synop.model.ActionSafetyBounds;
import rs.synop.model.AdapterBank;
import rs.synop.model.AdapterLayerWeights;
import rs.synop.model.ArchitectureRegistry;
import rs.synop.model.BoundModelRuntime;
import rs.synop.model.BuiltArchitecture;
import rs.synop.model.EncoderProjectorBridgeInfo;
import rs.synop.model.HfConfig;
import rs.synop.model.HfConfigInfo;
import rs.synop.model.KvCachePrecisionInfo;
import rs.synop.model.ModalityCodecRegistry;
import rs.synop.model.ModalityPayload;
import rs.synop.model.ModalitySpanHeaderInfo;
import rs.synop.model.Model;
import rs.synop.model.ModelArchitectureCatalog;
import rs.synop.model.ModelCardInfo;
import rs.synop.model.ModelGraphBuilder;
import rs.synop.model.ModelTopologyInfo;
import rs.synop.model.ParamTransform;
import rs.synop.model.PathGlobMatcher;
import rs.synop.model.PrecisionMapManager;
import rs.synop.model.PrecisionPathInfo;
import rs.synop.model.PrecisionScopeInfo;
import rs.synop.model.QatStePolicyInfo;
import rs.synop.model.ShardedWeightManifest;
import rs.synop.model.StateContainer;
import rs.synop.model.StateStampInfo;
import rs.synop.model.Tokenizer;
import rs.synop.model.TokenizerRegistry;
import rs.synop.model.WeightBank;
import rs.synop.model.WeightKeyMapper;
import rs.synop.model.WeightSourceInfo;
import rs.synop.nativeabi.NativeModel;
import rs.synop.safety.SynopResult;

final class Stage4ModelTest {

    private static final String TINY_LLAMA_JSON =
            """
            {
              "model_type": "llama",
              "architectures": ["LlamaForCausalLM"],
              "vocab_size": 32,
              "hidden_size": 16,
              "intermediate_size": 32,
              "num_hidden_layers": 1,
              "num_attention_heads": 2,
              "num_key_value_heads": 2,
              "rope_theta": 10000.0,
              "rms_norm_eps": 1e-5
            }
            """;

    private static final String MINIMAL_HF_BPE_TOKENIZER_JSON =
            """
            {
              "version": "1.0",
              "added_tokens": [
                {"id": 0, "content": "<pad>", "special": true}
              ],
              "model": {
                "type": "BPE",
                "vocab": {
                  "<pad>": 0,
                  "h": 1,
                  "e": 2,
                  "l": 3,
                  "o": 4,
                  "he": 5,
                  "ll": 6,
                  "hell": 7,
                  "hello": 8
                },
                "merges": ["h e", "l l", "he ll", "hell o"]
              }
            }
            """;

    private static byte[] buildMinimalSafetensors(String tensorName, float[] values) {
        int byteLen = values.length * Float.BYTES;
        String headerJson = String.format(
                "{\"%s\":{\"dtype\":\"F32\",\"shape\":[%d],\"data_offsets\":[0,%d]}}",
                tensorName, values.length, byteLen);
        byte[] headerBytes = headerJson.getBytes(StandardCharsets.UTF_8);
        ByteBuffer buf = ByteBuffer.allocate(8 + headerBytes.length + byteLen)
                .order(ByteOrder.LITTLE_ENDIAN);
        buf.putLong(headerBytes.length);
        buf.put(headerBytes);
        for (float v : values) {
            buf.putFloat(v);
        }
        return buf.array();
    }

    @Test
    void allTwelvePodStructLayoutsAnd124SymbolsMatchC99StaticAsserts() throws Exception {
        assertEquals(112L, NativeModel.HF_CONFIG_INFO_LAYOUT.byteSize());
        assertEquals(208L, NativeModel.MODEL_CARD_INFO_LAYOUT.byteSize());
        assertEquals(120L, NativeModel.MODEL_TOPOLOGY_INFO_LAYOUT.byteSize());
        assertEquals(152L, NativeModel.PRECISION_SCOPE_INFO_LAYOUT.byteSize());
        assertEquals(104L, NativeModel.PRECISION_PATH_INFO_LAYOUT.byteSize());
        assertEquals(8L, NativeModel.QAT_STE_POLICY_INFO_LAYOUT.byteSize());
        assertEquals(84L, NativeModel.KV_CACHE_PRECISION_INFO_LAYOUT.byteSize());
        assertEquals(112L, NativeModel.MODALITY_SPAN_HEADER_INFO_LAYOUT.byteSize());
        assertEquals(144L, NativeModel.ENCODER_PROJECTOR_BRIDGE_INFO_LAYOUT.byteSize());
        assertEquals(64L, NativeModel.WEIGHT_SOURCE_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeModel.STATE_STAMP_INFO_LAYOUT.byteSize());
        assertEquals(48L, NativeModel.ARCHITECTURE_CATALOG_LAYOUT.byteSize());

        int mhCount = 0;
        for (Field f : NativeModel.class.getDeclaredFields()) {
            if (f.getType() == MethodHandle.class) {
                MethodHandle mh = (MethodHandle) f.get(null);
                assertNotNull(mh, "Null MethodHandle for " + f.getName());
                mhCount++;
            }
        }
        assertEquals(124, mhCount);
    }

    @Test
    void hfConfigAnd31FamilyArchitectureRegistryBuildAndForward() {
        try (HfConfig cfg = HfConfig.fromJson(TINY_LLAMA_JSON).unwrap();
                ArchitectureRegistry reg = ArchitectureRegistry.withBuiltins().unwrap()) {
            assertTrue(cfg.isValid());
            assertTrue(reg.isValid());

            HfConfigInfo info = cfg.info().unwrap();
            assertEquals("llama", info.modelType());
            assertEquals(32, info.vocabSize());
            assertEquals(16, info.hiddenSize());
            assertEquals(32, info.intermediateSize());
            assertEquals(1, info.numHiddenLayers());
            assertEquals(2, info.numAttentionHeads());
            assertEquals(2, info.numKeyValueHeads());
            assertEquals(1, info.architecturesCount());
            assertEquals(10000.0, info.ropeTheta(), 1e-6);
            assertEquals(1e-5, info.rmsNormEps(), 1e-9);
            assertEquals("LlamaForCausalLM", cfg.architectureAt(0L).unwrap());

            assertEquals(31, reg.recipeCount().unwrap());
            assertTrue(reg.supportsModelType("llama").unwrap());
            assertTrue(reg.supportsModelType("deepseek_v3").unwrap());
            assertFalse(reg.supportsModelType("nonexistent_arch_xyz").unwrap());

            try (BuiltArchitecture fromJson = reg.buildFromJson(TINY_LLAMA_JSON, 42L).unwrap();
                    BuiltArchitecture fromCfg = reg.buildFromConfig(cfg, 42L).unwrap()) {
                assertTrue(fromJson.isValid());
                assertTrue(fromCfg.isValid());

                assertFalse(fromJson.familyName().unwrap().isEmpty());
                assertEquals("llama", fromJson.modelType().unwrap());

                ModelCardInfo card = fromJson.card().unwrap();
                assertTrue(card.parameterCountTotal() > 0L);
                assertEquals(32, card.vocabSize());
                assertFalse(card.modelId().isEmpty());
                assertFalse(card.archFamily().isEmpty());

                ModelTopologyInfo topo = fromCfg.topology().unwrap();
                assertTrue(topo.subnetCount() >= 1);
                assertTrue(topo.paramCount() >= 1);
                assertEquals(card.modelId(), topo.modelId());

                String localPath0 = fromJson.paramPathAt(0L).unwrap();
                String canonPath0 = fromJson.canonicalParamPathAt(0L).unwrap();
                assertFalse(localPath0.isEmpty());
                assertFalse(canonPath0.isEmpty());

                Optional<String> missingKey = fromJson.mapHfKey("definitely.missing.key").unwrap();
                assertTrue(missingKey.isEmpty());

                // Inspect minimal safetensors weight source
                byte[] stBytes = buildMinimalSafetensors(canonPath0, new float[] {1.0f, 2.0f, 3.0f, 4.0f});
                WeightSourceInfo wsInfo = fromJson.inspectWeightSource("safetensors", stBytes).unwrap();
                assertEquals(1, wsInfo.entryCount());
                assertTrue(wsInfo.totalBytes() >= 16L);
                assertFalse(wsInfo.formatFamily().isEmpty());

                // Forward pass through built architecture (3D [B=1, S=2, D=16])
                float[] xData = new float[32];
                for (int i = 0; i < xData.length; i++) {
                    xData[i] = ((i % 7) - 3) * 0.1f + 0.05f;
                }
                try (Tensor input = Tensor.fromF32(xData, new long[] {1L, 2L, 16L}).unwrap();
                        Tensor out = fromJson.forward(input, "backbone").unwrap()) {
                    assertTrue(out.numel().unwrap() > 0L);
                }
            }
        }
    }

    @Test
    void weightBankLoraSteeringAdapterBankAndBoundRuntimeLifecycle() {
        try (ArchitectureRegistry reg = ArchitectureRegistry.withBuiltins().unwrap();
                BuiltArchitecture arch = reg.buildFromJson(TINY_LLAMA_JSON, 7L).unwrap();
                WeightBank wb = arch.createWeightBank().unwrap();
                AdapterBank ab = arch.createAdapterBank(wb, 8).unwrap();
                BoundModelRuntime rt = arch.createBoundRuntime(ab).unwrap()) {

            assertTrue(wb.isValid());
            assertTrue(ab.isValid());
            assertTrue(rt.isValid());

            assertEquals(1L, wb.epoch().unwrap());
            assertTrue(wb.totalPhysicalBytes().unwrap() > 0L);
            assertTrue(wb.verifyComplete().unwrap());

            assertEquals(0, ab.adapterCount().unwrap());
            assertEquals(0, rt.adapterCount().unwrap());
            assertFalse(rt.modelId().unwrap().isEmpty());

            // LoRA adapter layer apply onto base weight (16x16 matching backbone::q_proj.weight) with rank=2
            float[] loraAData = new float[2 * 16];
            loraAData[0] = 1f;       // row 0, col 0
            loraAData[16 + 1] = 1f;  // row 1, col 1
            float[] loraBData = new float[16 * 2];
            loraBData[0] = 2f;       // row 0, col 0
            loraBData[2 + 1] = 2f;   // row 1, col 1
            try (Tensor baseW = Tensor.onesF32(new long[] {16L, 16L}).unwrap();
                    Tensor loraA = Tensor.fromF32(loraAData, new long[] {2L, 16L}).unwrap();
                    Tensor loraB = Tensor.fromF32(loraBData, new long[] {16L, 2L}).unwrap();
                    AdapterLayerWeights loraLayer =
                            AdapterLayerWeights.lora(0, loraA, loraB, (short) 2, 2.0f).unwrap();
                    Tensor composedLora = loraLayer.apply(baseW).unwrap()) {
                assertTrue(loraLayer.isValid());
                float[] vals = composedLora.toF32Array().unwrap();
                assertEquals(256, vals.length);
                // scale = alpha / rank = 2/2 = 1; baseW(0,0)=1 + (B@A)(0,0)=2 -> 3.0
                assertEquals(3.0f, vals[0], 1e-4f);
                assertEquals(3.0f, vals[16 + 1], 1e-4f);
                assertEquals(1.0f, vals[2 * 16 + 2], 1e-4f);

                // Register, swap active, clear active, unload adapter
                long epReg = ab.registerAdapter(
                        1, "lora-test", "backbone", "lora", new AdapterLayerWeights[] {loraLayer}).unwrap();
                assertTrue(epReg >= 1L);
                assertEquals(1, ab.adapterCount().unwrap());
                assertEquals(1, rt.adapterCount().unwrap());

                long epSwap = ab.swapActiveAdapter(true, 1).unwrap();
                assertTrue(epSwap >= epReg);
                long epClear = ab.swapActiveAdapter(false, 0).unwrap();
                assertTrue(epClear >= epSwap);
                long epUnload = ab.unloadAdapter(1).unwrap();
                assertTrue(epUnload >= epClear);
                assertEquals(0, ab.adapterCount().unwrap());
            }

            // Steering adapter layer apply
            try (Tensor baseVec = Tensor.onesF32(new long[] {4L}).unwrap();
                    Tensor steerVec = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {4L}).unwrap();
                    AdapterLayerWeights steerLayer =
                            AdapterLayerWeights.steering(0, steerVec, 0.5f).unwrap();
                    Tensor composedSteer = steerLayer.apply(baseVec).unwrap()) {
                float[] vals = composedSteer.toF32Array().unwrap();
                assertArrayEquals(new float[] {1.5f, 2.0f, 2.5f, 3.0f}, vals, 1e-4f);
            }
        }
    }

    @Test
    void precisionMapManagerQatStePolicyAndKvCachePrecisionSpec() {
        try (ArchitectureRegistry reg = ArchitectureRegistry.withBuiltins().unwrap();
                BuiltArchitecture arch = reg.buildFromJson(TINY_LLAMA_JSON, 11L).unwrap();
                PrecisionMapManager pm = arch.precisionManager("mixed_bf16").unwrap()) {
            assertTrue(pm.isValid());
            assertTrue(pm.guardEpoch().unwrap() >= 0L);

            PrecisionPathInfo pathInfo = pm.resolvePath(0, "backbone").unwrap();
            assertFalse(pathInfo.weightFormat().isEmpty());
            assertFalse(pathInfo.forwardDtype().isEmpty());
            assertFalse(pathInfo.accumDtype().isEmpty());
        }

        PrecisionScopeInfo scope = Model.precisionScopeFromDtype("bf16").unwrap();
        assertEquals("bfloat16", scope.forwardDtype());
        assertFalse(scope.accumDtype().isEmpty());
        assertFalse(scope.normAccumDtype().isEmpty());
        assertFalse(scope.softmaxAccumDtype().isEmpty());
        assertFalse(scope.residualDtype().isEmpty());

        long presetCount = Model.quantRecipePresetCount().unwrap();
        assertEquals(14L, presetCount);
        assertEquals("fp32_strict", Model.quantRecipePresetAt(0L).unwrap());
        assertEquals("bitnet_158_ternary", Model.quantRecipePresetAt(presetCount - 1L).unwrap());

        QatStePolicyInfo dualQat = Model.qatStePolicyInit(true, true, true).unwrap();
        assertTrue(dualQat.isDualAxis());
        assertTrue(dualQat.stochasticBwdRounding());
        assertTrue(dualQat.clampGradOutsideRange());

        QatStePolicyInfo weightOnlyQat = Model.qatStePolicyInit(false, false, false).unwrap();
        assertFalse(weightOnlyQat.isDualAxis());
        assertFalse(weightOnlyQat.stochasticBwdRounding());
        assertFalse(weightOnlyQat.clampGradOutsideRange());

        KvCachePrecisionInfo kvSpec = Model.kvCachePrecisionSpecValidate(
                "f8_e4m3fn",
                "f8_e4m3fn",
                "f32",
                "per_head",
                "per_channel",
                "per_channel",
                true,
                true,
                (short) 128).unwrap();
        assertTrue(kvSpec.isValid());
        assertTrue(kvSpec.allowFp8QkGemm());
        assertTrue(kvSpec.forceFp32SoftmaxLse());
        assertEquals(128, kvSpec.quantGroupSize());
        assertFalse(kvSpec.kDtype().isEmpty());
        assertFalse(kvSpec.vDtype().isEmpty());
        assertFalse(kvSpec.scaleDtype().isEmpty());
    }

    @Test
    void stateContainerAllSlotKindsEpochCasAndCowDeepFork() {
        try (ArchitectureRegistry reg = ArchitectureRegistry.withBuiltins().unwrap();
                BuiltArchitecture arch = reg.buildFromJson(TINY_LLAMA_JSON, 13L).unwrap();
                StateContainer sc = arch.stateContainer().unwrap();
                Tensor membrane = Tensor.zerosF32(new long[] {1L, 8L}).unwrap();
                Tensor latent = Tensor.onesF32(new long[] {1L, 8L}).unwrap();
                Tensor obs = Tensor.onesF32(new long[] {1L, 4L}).unwrap();
                Tensor act = Tensor.zerosF32(new long[] {1L, 2L}).unwrap();
                Tensor noisy = Tensor.onesF32(new long[] {1L, 8L}).unwrap();
                Tensor amax = Tensor.fromF32(new float[] {1.25f}, new long[] {1L}).unwrap()) {
            assertTrue(sc.isValid());

            StateStampInfo initial = sc.stamp().unwrap();
            assertEquals(0, initial.slotCount());

            sc.insertSpiking("backbone", 1, membrane).unwrap();
            sc.insertWorldLatent("backbone", 2, latent, 5L).unwrap();
            sc.insertControlWindow("backbone", 3, obs, act, 50, 10L).unwrap();
            sc.insertDenoisingTrajectory("backbone", 4, noisy, 20).unwrap();
            int remainingMasks = sc.insertDiscreteDiffusion(
                    "backbone", 5, new int[] {1, 2, 3}, 6L, 0, 4).unwrap();
            assertEquals(6, remainingMasks);
            sc.insertCalibrationStats("backbone", 6, amax).unwrap();

            StateStampInfo populated = sc.stamp().unwrap();
            assertEquals(6, populated.slotCount());

            long nextEpoch = sc.advanceEpoch(populated.epoch()).unwrap();
            assertEquals(populated.epoch() + 1L, nextEpoch);

            try (StateContainer cowFork = sc.forkBranch(false).unwrap();
                    StateContainer deepFork = sc.forkBranch(true).unwrap()) {
                assertTrue(cowFork.isValid());
                assertTrue(deepFork.isValid());
                assertEquals(6, cowFork.stamp().unwrap().slotCount());
                assertEquals(6, deepFork.stamp().unwrap().slotCount());
            }
        }
    }

    @Test
    void tokenizersBpeWordPieceUnigramHfJsonRegistryAndGpt2Unicode() {
        // 1. Byte-Level BPE
        String[] bpeVocab = {"<pad>", "h", "e", "l", "o", "he", "ll", "hell", "hello"};
        int[] bpeIds = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        String[] mLeft = {"h", "l", "he", "hell"};
        String[] mRight = {"e", "l", "ll", "o"};
        try (Tokenizer bpe = Tokenizer.byteLevelBpe(bpeVocab, bpeIds, mLeft, mRight, new int[] {0}).unwrap()) {
            assertTrue(bpe.isValid());
            assertEquals("byte_level_bpe", bpe.algorithmName().unwrap());
            assertEquals(9, bpe.vocabSize().unwrap());
            assertEquals(OptionalInt.of(8), bpe.tokenToId("hello").unwrap());
            assertEquals(Optional.of("hello"), bpe.idToToken(8).unwrap());
            assertTrue(bpe.idToToken(9999).unwrap().isEmpty());
            assertTrue(bpe.isSpecialToken(0).unwrap());
            assertFalse(bpe.isSpecialToken(8).unwrap());

            int[] encoded = bpe.encode("hello", false).unwrap();
            assertArrayEquals(new int[] {8}, encoded);
            assertEquals("hello", bpe.decode(encoded, true).unwrap());
        }

        // 2. WordPiece
        String[] wpVocab = {"[UNK]", "play", "##ing"};
        int[] wpIds = {0, 1, 2};
        try (Tokenizer wp = Tokenizer.wordPiece(wpVocab, wpIds, "##", new int[] {0}, true).unwrap()) {
            assertEquals("wordpiece", wp.algorithmName().unwrap());
            assertEquals(3, wp.vocabSize().unwrap());
            int[] encoded = wp.encode("Playing", false).unwrap();
            assertArrayEquals(new int[] {1, 2}, encoded);
            assertFalse(wp.decode(encoded, true).unwrap().isEmpty());
        }

        // 3. Unigram
        String[] uniPieces = {"<unk>", "\u2581hello", "\u2581", "h", "e", "l", "o"};
        double[] uniScores = {-10.0, -0.5, -2.0, -3.0, -3.0, -3.0, -3.0};
        try (Tokenizer uni = Tokenizer.unigram(uniPieces, uniScores, new int[] {0}, true).unwrap()) {
            assertEquals("unigram_viterbi", uni.algorithmName().unwrap());
            assertEquals(7, uni.vocabSize().unwrap());
            int[] encoded = uni.encode("hello", false).unwrap();
            assertTrue(encoded.length >= 1);
            assertEquals("hello", uni.decode(encoded, true).unwrap());
        }

        // 4. Direct HF JSON & TokenizerRegistry
        try (Tokenizer fromJson = Tokenizer.fromHfJson(MINIMAL_HF_BPE_TOKENIZER_JSON).unwrap();
                TokenizerRegistry reg = TokenizerRegistry.create().unwrap();
                Tokenizer fromReg = reg.loadHfJson(MINIMAL_HF_BPE_TOKENIZER_JSON).unwrap()) {
            assertEquals(9, fromJson.vocabSize().unwrap());
            assertEquals(9, fromReg.vocabSize().unwrap());
            assertArrayEquals(new int[] {8}, fromReg.encode("hello", false).unwrap());
        }

        // 5. GPT-2 byte-to-unicode
        assertEquals("A", Model.gpt2ByteToUnicodeAt((byte) 'A').unwrap());
        assertFalse(Model.gpt2ByteToUnicodeAt((byte) 0).unwrap().isEmpty());
    }

    @Test
    void multimodalRoutingBlake2bSafetyBoundsPayloadsCodecsAndBridges() {
        assertTrue(Model.modalityRequiresFp32Coords("point_cloud").unwrap());
        assertFalse(Model.modalityRequiresFp32Coords("text").unwrap());

        byte[] payload = "synop-multimodal".getBytes(StandardCharsets.UTF_8);
        byte[] hash1 = Model.modalityHash("vision", 1, new long[] {1L, 16L}, "f32", payload).unwrap();
        byte[] hash2 = Model.modalityHash("vision", 1, new long[] {1L, 16L}, "f32", payload).unwrap();
        assertEquals(32, hash1.length);
        assertArrayEquals(hash1, hash2);

        byte[] digestPlain = Model.blake2b256(payload, null).unwrap();
        byte[] pers = new byte[16];
        pers[0] = 0x42;
        byte[] digestPers = Model.blake2b256(payload, pers).unwrap();
        assertEquals(32, digestPlain.length);
        assertEquals(32, digestPers.length);
        assertFalse(java.util.Arrays.equals(digestPlain, digestPers));

        try (ActionSafetyBounds bounds = ActionSafetyBounds.create(
                new float[] {-1.0f, -2.0f},
                new float[] {1.0f, 2.0f},
                true,
                0.5f).unwrap();
                Tensor rawChunk = Tensor.fromF32(new float[] {5.0f, -5.0f}, new long[] {1L, 2L}).unwrap();
                Tensor clamped = bounds.clamp(rawChunk, new float[] {0.0f, 0.0f}).unwrap()) {
            assertTrue(bounds.isValid());
            assertArrayEquals(new float[] {0.5f, -0.5f}, clamped.toF32Array().unwrap(), 1e-4f);
        }

        try (Tensor t = Tensor.onesF32(new long[] {2L, 3L}).unwrap();
                ModalityPayload mp = ModalityPayload.create("point_cloud", t).unwrap()) {
            assertTrue(mp.isValid());
            assertTrue(mp.validate().unwrap());
            assertFalse(mp.kind().unwrap().isEmpty());
        }

        try (ModalityCodecRegistry codecReg = ModalityCodecRegistry.create().unwrap()) {
            assertTrue(codecReg.isValid());
            assertFalse(codecReg.hasInputCodec("vision").unwrap());
            codecReg.registerDenseF32Input(1, "vision", 16).unwrap();
            assertTrue(codecReg.hasInputCodec("vision").unwrap());
        }

        ModalitySpanHeaderInfo span = Model.modalitySpanHeaderInit(
                4, 16, "vision_encoder", "vision", (byte) 3).unwrap();
        assertEquals(4, span.tokenOffset());
        assertEquals(16, span.tokenLen());
        assertEquals(3, span.flags());
        assertEquals(32, span.mmHash().length);
        assertFalse(span.encoderRole().isEmpty());
        assertFalse(span.kind().isEmpty());

        EncoderProjectorBridgeInfo bridge = Model.encoderProjectorBridgeInit(
                "point_cloud", "point_cloud_encoder", "backbone", 64, "projector", true).unwrap();
        assertEquals(64, bridge.outputDim());
        assertTrue(bridge.hasProjectorRole());
        assertTrue(bridge.requiresFp32Coords());
        assertFalse(bridge.kind().isEmpty());
        assertFalse(bridge.encoderRole().isEmpty());
        assertFalse(bridge.projectorRole().isEmpty());
        assertFalse(bridge.targetRole().isEmpty());
    }

    @Test
    void globMatcherParamTransformsWeightKeyMapperShardedManifestAndGraphBuilder() {
        // 1. PathGlobMatcher
        try (PathGlobMatcher glob = PathGlobMatcher.compile("backbone.layers.*.weight").unwrap()) {
            assertTrue(glob.isValid());
            assertEquals("backbone.layers.*.weight", glob.pattern().unwrap());
            assertTrue(glob.matches("backbone.layers.0.weight").unwrap());
            assertFalse(glob.matches("backbone.layers.0.bias").unwrap());
        }

        // 2. ParamTransform: WeightNorm, SpectralNorm, SemiStructured 2:4, ScaleShift
        try (Tensor w = Tensor.fromF32(new float[] {
                        3f, 4f, 0f, 0f,
                        0f, 0f, 3f, 4f}, new long[] {2L, 4L}).unwrap();
                Tensor g = Tensor.fromF32(new float[] {10f, 10f}, new long[] {2L, 1L}).unwrap();
                ParamTransform wn = ParamTransform.weightNorm(g, (byte) 1, 1e-6f).unwrap();
                Tensor wnOut = wn.apply(w).unwrap();
                Tensor u = Tensor.fromF32(new float[] {1f, 0f}, new long[] {2L}).unwrap();
                ParamTransform sn = ParamTransform.spectralNorm(u, (byte) 2, 1e-6f).unwrap();
                Tensor snOut = sn.apply(w).unwrap();
                Tensor mask = Tensor.fromF32(new float[] {
                        1f, 1f, 0f, 0f,
                        0f, 0f, 1f, 1f}, new long[] {2L, 4L}).unwrap();
                ParamTransform sp = ParamTransform.semiStructured2To4(mask, (byte) 1).unwrap();
                Tensor spOut = sp.apply(w).unwrap();
                Tensor scale = Tensor.fromF32(new float[] {2f, 3f}, new long[] {2L, 1L}).unwrap();
                Tensor shift = Tensor.fromF32(new float[] {1f, -1f}, new long[] {2L, 1L}).unwrap();
                ParamTransform ss = ParamTransform.scaleShift(scale, shift, (byte) 0).unwrap();
                Tensor ssOut = ss.apply(w).unwrap()) {
            assertEquals(8L, wnOut.numel().unwrap());
            assertEquals(8L, snOut.numel().unwrap());
            assertArrayEquals(w.toF32Array().unwrap(), spOut.toF32Array().unwrap(), 1e-4f);
            float[] ssVals = ssOut.toF32Array().unwrap();
            assertEquals(7.0f, ssVals[0], 1e-4f); // 3*2 + 1
            assertEquals(8.0f, ssVals[6], 1e-4f); // 3*3 - 1
        }

        // 3. WeightKeyMapper
        try (WeightKeyMapper mapper = WeightKeyMapper.create().unwrap()) {
            assertTrue(mapper.isValid());
            mapper.addExact("lm_head.weight", "lm_head.proj.weight").unwrap();
            mapper.addPrefix("model.layers.", "backbone.blocks.").unwrap();
            assertEquals(2, mapper.ruleCount().unwrap());
            assertEquals(Optional.of("lm_head.proj.weight"),
                    mapper.mapHfToSynop("lm_head.weight").unwrap());
            assertEquals(Optional.of("backbone.blocks.0.attn"),
                    mapper.mapHfToSynop("model.layers.0.attn").unwrap());
            assertEquals(Optional.of("lm_head.weight"),
                    mapper.mapSynopToHf("lm_head.proj.weight").unwrap());
            assertTrue(mapper.mapHfToSynop("unknown.key").unwrap().isEmpty());
        }

        // 4. ShardedWeightManifest + ZIP-Slip guard
        byte[] digests = new byte[64];
        digests[0] = 1;
        digests[32] = 2;
        try (ShardedWeightManifest manifest = ShardedWeightManifest.create(
                "safetensors",
                new String[] {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"},
                new long[] {1024L, 2048L},
                digests).unwrap()) {
            assertTrue(manifest.isValid());
            assertEquals(2, manifest.shardCount().unwrap());
            assertNotEquals(0L, manifest.fingerprint().unwrap());
        }
        SynopResult<ShardedWeightManifest> zipSlip = ShardedWeightManifest.create(
                "safetensors",
                new String[] {"../escape.safetensors"},
                new long[] {1024L},
                new byte[32]);
        assertTrue(zipSlip.isErr());

        // 5. ModelGraphBuilder
        try (ModelGraphBuilder gb = ModelGraphBuilder.create("custom-vlm", 16).unwrap()) {
            assertTrue(gb.isValid());
            gb.addLinearSubnet("vision_encoder", 16, 16, 1L).unwrap();
            gb.addLinearSubnet("backbone", 16, 16, 2L).unwrap();
            gb.connectPorts("vision_encoder", "output", "backbone", "input").unwrap();
            gb.pinFp32CoordPath("vision_encoder.weight").unwrap();
            ModelTopologyInfo topo = gb.buildSummary().unwrap();
            assertEquals("custom-vlm", topo.modelId());
            assertEquals(2, topo.subnetCount());
            assertTrue(topo.paramCount() >= 2);
            assertEquals(1, topo.edgeCount());
            assertEquals(1, topo.portBindingCount());
        }
    }

    @Test
    void jsonParserBuiltinRecipeSpecsAndArchitectureCatalog() {
        assertEquals("object", Model.parseJsonKind("{\"a\":1}").unwrap());
        assertEquals("array", Model.parseJsonKind("[1,2,3]").unwrap());
        assertEquals("string", Model.parseJsonKind("\"synop\"").unwrap());
        assertEquals("number", Model.parseJsonKind("42.5").unwrap());
        assertEquals("bool", Model.parseJsonKind("true").unwrap());
        assertEquals("null", Model.parseJsonKind("null").unwrap());

        long recipeCount = Model.builtinRecipeCount().unwrap();
        assertEquals(31L, recipeCount);
        for (long i = 0; i < recipeCount; i++) {
            String family = Model.builtinRecipeFamilyAt(i).unwrap();
            assertFalse(family.isEmpty());
            long mtCount = Model.builtinRecipeModelTypeCount(i).unwrap();
            assertTrue(mtCount >= 1L);
            String firstMt = Model.builtinRecipeModelTypeAt(i, 0L).unwrap();
            assertFalse(firstMt.isEmpty());
        }

        ModelArchitectureCatalog cat = Model.catalog().unwrap();
        assertEquals(138, cat.exportedSymbolCount());
        assertEquals(31, cat.builtinRecipeCount());
        assertEquals(14, cat.quantRecipePresetCount());
        assertTrue(cat.weightSourceFormatCount() >= 2);
        assertEquals(256, cat.gpt2UnicodeVocabSize());
        assertTrue(cat.modelConfigBytes() > 0);
        assertTrue(cat.pathPrecisionEntryBytes() > 0);
        assertTrue(cat.stateEpochStampBytes() > 0);
        assertEquals(32, cat.modalityHashBytes());
        assertTrue(cat.modalitySpanHeaderBytes() > 0);
        assertTrue(cat.weightShardEntryBytes() > 0);
    }
}
