package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;
import rs.synop.foundation.DType;
import rs.synop.foundation.DType.BitPackedResult;
import rs.synop.foundation.DType.Complex128Pair;
import rs.synop.foundation.DType.DTypeCodecCatalog;
import rs.synop.foundation.DType.DTypeInfo;
import rs.synop.foundation.DType.FloatSpecInfo;
import rs.synop.foundation.DType.FloatSpecLimitsInfo;
import rs.synop.foundation.DType.Nvfp4TwoLevelScales;
import rs.synop.foundation.DType.PhiloxRng;
import rs.synop.foundation.DType.QuantBlockSpecInfo;
import rs.synop.foundation.DType.QuantRequiredSizes;
import rs.synop.foundation.DType.QuantSliceVerdict;
import rs.synop.foundation.DType.QuantizedBlock;
import rs.synop.foundation.DType.RngDomains;
import rs.synop.foundation.OpSchema;
import rs.synop.foundation.OpSchema.CompileContextCheck;
import rs.synop.foundation.OpSchema.InferredTensorMeta;
import rs.synop.foundation.OpSchema.OpDescriptorInfo;
import rs.synop.foundation.OpSchema.OpDetailsInfo;
import rs.synop.foundation.OpSchema.OpNumericPolicyInfo;
import rs.synop.foundation.OpSchema.OpSchemaSlotCatalog;
import rs.synop.foundation.OpSchema.TensorInputSpec;
import rs.synop.generated.SynopOpSchema;
import rs.synop.nativeabi.NativeFoundation;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

final class Stage1FoundationTest {

    @Test
    void allFifteenPodStructLayoutsMatchC99StaticAssertsByteForByte() {
        // Foundation #1 (`synop-dtype`): 9 POD structs
        assertEquals(112L, NativeFoundation.DTYPE_INFO_LAYOUT.byteSize());
        assertEquals(64L, NativeFoundation.FLOAT_SPEC_INFO_LAYOUT.byteSize());
        assertEquals(96L, NativeFoundation.FLOAT_SPEC_LIMITS_INFO_LAYOUT.byteSize());
        assertEquals(108L, NativeFoundation.QUANT_BLOCK_SPEC_INFO_LAYOUT.byteSize());
        assertEquals(72L, NativeFoundation.QUANT_SLICE_VERDICT_LAYOUT.byteSize());
        assertEquals(16L, NativeFoundation.NVFP4_TWO_LEVEL_SCALES_LAYOUT.byteSize());
        assertEquals(16L, NativeFoundation.COMPLEX128_PAIR_LAYOUT.byteSize());
        assertEquals(104L, NativeFoundation.RNG_DOMAINS_LAYOUT.byteSize());
        assertEquals(52L, NativeFoundation.DTYPE_CODEC_CATALOG_LAYOUT.byteSize());

        // Foundation #2 (`synop-opschema`): 6 POD structs
        assertEquals(592L, NativeFoundation.OP_DESCRIPTOR_INFO_LAYOUT.byteSize());
        assertEquals(208L, NativeFoundation.OP_NUMERIC_POLICY_INFO_LAYOUT.byteSize());
        assertEquals(1056L, NativeFoundation.OP_DETAILS_INFO_LAYOUT.byteSize());
        assertEquals(136L, NativeFoundation.INFERRED_TENSOR_META_LAYOUT.byteSize());
        assertEquals(132L, NativeFoundation.COMPILE_CONTEXT_CHECK_LAYOUT.byteSize());
        assertEquals(36L, NativeFoundation.OPSCHEMA_SLOT_CATALOG_LAYOUT.byteSize());
    }

    @Test
    void scalarDTypeIntrospectionCastAndCategory() {
        assertEquals(33L, DType.count());
        List<String> allNames = DType.allNames().unwrap();
        assertEquals(33, allNames.size());
        assertTrue(allNames.contains("float32"));
        assertTrue(allNames.contains("bfloat16"));
        assertTrue(allNames.contains("float8_e4m3fn"));
        assertTrue(allNames.contains("complex128"));

        assertEquals(allNames.get(0), DType.nameAt(0L).unwrap());
        assertTrue(DType.nameAt(999L).isErr());

        DTypeInfo f32 = DType.info("f32").unwrap();
        assertEquals("float32", f32.canonicalName());
        assertEquals(32, f32.bitWidth());
        assertEquals(4, f32.byteSize());
        assertTrue(f32.isFloating());
        assertFalse(f32.isInteger());
        assertFalse(f32.isComplex());
        assertTrue(f32.isSigned());
        assertFalse(f32.isFp8());

        DTypeInfo fp8 = DType.info("f8_e4m3fn").unwrap();
        assertEquals(8, fp8.bitWidth());
        assertEquals(1, fp8.byteSize());
        assertTrue(fp8.isFloating());
        assertTrue(fp8.isFp8());

        DTypeInfo c128 = DType.info("c128").unwrap();
        assertTrue(c128.isComplex());
        assertEquals(16, c128.byteSize());

        String castKind = DType.classifyCast("f16", "f32").unwrap();
        assertFalse(castKind.isBlank());
        String cat = DType.category("f32").unwrap();
        assertEquals(f32.category(), cat);

        assertEquals(SynopStatus.ERR_INVALID_ARG, DType.info("unknown_dtype_xyz").error().status());
        assertEquals(SynopStatus.ERR_NULL_POINTER, DType.info(null).error().status());
    }

    @Test
    void floatSpecLimitsAndSoftfloatRoundtrip() {
        FloatSpecInfo bf16Spec = DType.floatSpecInfo("bf16").unwrap();
        assertEquals("bf16", bf16Spec.name());
        assertEquals(8, bf16Spec.expBits());
        assertEquals(7, bf16Spec.mantissaBits());
        assertEquals(16, bf16Spec.totalBits());
        assertTrue(bf16Spec.hasInf());
        assertTrue(bf16Spec.hasNan());
        assertTrue(bf16Spec.isSigned());
        assertFalse(bf16Spec.isSubByte());

        FloatSpecLimitsInfo fp8Lim = DType.floatSpecLimits("f8_e4m3fn").unwrap();
        assertFalse(fp8Lim.defaultRounding().isBlank());
        assertEquals(8, fp8Lim.totalBits());
        assertTrue(fp8Lim.maxFiniteF32() > 400.0);
        assertTrue(fp8Lim.minNormalF32() > 0.0);
        assertFalse(fp8Lim.hasPosInf());
        assertTrue(fp8Lim.hasCanonicalNan());

        float rtF16 = DType.softfloatRoundtripF32("f16", 1.5f).unwrap();
        assertEquals(1.5f, rtF16, 1e-6f);
        float rtBf16 = DType.softfloatRoundtripF32("bf16", 3.1415927f).unwrap();
        assertEquals(3.140625f, rtBf16, 1e-4f);
        float rtFp8 = DType.softfloatRoundtripF32("f8_e4m3fn", 2.0f).unwrap();
        assertEquals(2.0f, rtFp8, 1e-6f);

        float[] sliceIn = {0.0f, 1.0f, -2.5f, 3.5f};
        float[] sliceOut = DType.softfloatRoundtripF32Slice("f16", "rne", sliceIn).unwrap();
        assertArrayEquals(sliceIn, sliceOut, 1e-4f);

        float[] sliceDefaultRm = DType.softfloatRoundtripF32Slice("bf16", null, sliceIn).unwrap();
        assertArrayEquals(sliceIn, sliceDefaultRm, 1e-3f);
    }

    @Test
    void quantSchemesBlockQuantDequantDotAndAlignmentGuards() {
        long schemeCount = DType.quantSchemeCount();
        assertTrue(schemeCount >= 26L);
        List<String> schemes = DType.allQuantSchemeNames().unwrap();
        assertEquals(schemeCount, schemes.size());
        assertTrue(schemes.contains("gguf_q4_0"));
        assertTrue(schemes.contains("mxfp4_e2m1"));
        assertTrue(schemes.contains("nvfp4_e2m1"));
        assertEquals(schemes.get(0), DType.quantSchemeNameAt(0L).unwrap());

        QuantBlockSpecInfo q4Spec = DType.quantBlockSpec("gguf_q4_0").unwrap();
        assertEquals("gguf_q4_0", q4Spec.scheme());
        assertEquals(32, q4Spec.blockElements());
        assertTrue(q4Spec.dataBlockBytes() > 0);
        assertTrue(q4Spec.alignmentBytes() > 0);
        assertFalse(q4Spec.scaleGranularity().isBlank());
        assertFalse(q4Spec.scaleStorage().isBlank());

        QuantRequiredSizes req = DType.quantRequiredSizes("gguf_q4_0", 32L).unwrap();
        assertEquals(q4Spec.dataBlockBytes(), req.dataBytes());

        float[] block = new float[32];
        float[] rhs = new float[32];
        double expectedDot = 0.0;
        for (int i = 0; i < 32; i++) {
            block[i] = 0.5f;
            rhs[i] = 2.0f;
            expectedDot += block[i] * rhs[i];
        }

        QuantizedBlock qb = DType.quantizeBlockF32("gguf_q4_0", block).unwrap();
        assertEquals(req.dataBytes(), qb.data().length);

        float[] deq = DType.dequantizeBlockF32("gguf_q4_0", qb.data(), qb.scales(), 32).unwrap();
        assertEquals(32, deq.length);
        assertEquals(0.5f, deq[0], 0.1f);

        double dot = DType.quantizedDotF32("gguf_q4_0", qb.data(), qb.scales(), rhs).unwrap();
        assertEquals(expectedDot, dot, 2.0);

        // Alignment guards
        assertTrue(DType.validateQuantInnerDim("gguf_q4_0", 64L).isOk());
        assertTrue(DType.validateQuantInnerDim("gguf_q4_0", 17L).isErr());

        QuantSliceVerdict aligned = DType.validateQuantSlice("gguf_q4_0", 32L, 64L, false).unwrap();
        assertEquals("zero_copy_aligned", aligned.kind());
        assertEquals(1L, aligned.startBlock());
        assertEquals(2L, aligned.numBlocks());
        assertEquals(0L, aligned.elemTrimLeft());
        assertEquals(0L, aligned.elemTrimRight());

        assertTrue(DType.validateQuantSlice("gguf_q4_0", 5L, 40L, false).isErr());
        QuantSliceVerdict lazy = DType.validateQuantSlice("gguf_q4_0", 5L, 40L, true).unwrap();
        assertEquals("requires_lazy_dequant", lazy.kind());
        assertEquals(5L, lazy.elemTrimLeft());

        // Custom quant registry probe
        assertFalse(DType.customQuantExists(65000));
    }

    @Test
    void bitPacked1SurrogateGradScalingAmaxCastFp4ComplexAndFinite() {
        // BitPacked1 pack / unpack / active bits
        float[] spikes = {0.0f, 1.5f, -0.2f, 2.0f, 0.5f, 3.0f, -1.0f, 0.0f};
        BitPackedResult packed = DType.packBitPacked1(spikes, 0.5f).unwrap();
        assertEquals(1, packed.words().length);
        assertTrue(packed.activeCount() >= 3L);

        float[] unpacked = DType.unpackBitPacked1(packed.words(), spikes.length).unwrap();
        assertEquals(spikes.length, unpacked.length);
        assertEquals(0.0f, unpacked[0], 1e-6f);
        assertEquals(1.0f, unpacked[1], 1e-6f);
        assertEquals(1.0f, unpacked[3], 1e-6f);

        int[] activeBits = DType.iterActiveBits(0b1010_0101L).unwrap();
        assertArrayEquals(new int[] {0, 2, 5, 7}, activeBits);

        // Surrogate gradient
        float gradAtan = DType.surrogateGrad("atan", 0.0f, 2.0f, true, 0.0f).unwrap();
        assertTrue(Float.isFinite(gradAtan) && gradAtan > 0.0f);
        float gradSte = DType.surrogateGrad("ste_identity", 0.5f, 1.0f, false, 0.0f).unwrap();
        assertEquals(1.0f, gradSte, 1e-6f);

        // FP8 scale & NVFP4 two-level scales & amax history reduction
        float fp8Scale = DType.computeFp8Scale(10.0f, "f8_e4m3fn", 0).unwrap();
        assertTrue(Float.isFinite(fp8Scale) && fp8Scale > 0.0f);

        Nvfp4TwoLevelScales nvfp4 = DType.computeNvfp4TwoLevelScales(12.0f, 3.0f).unwrap();
        assertTrue(Double.isFinite(nvfp4.globalScale()) && nvfp4.globalScale() > 0.0);
        assertNotEquals(0, nvfp4.blockScaleBits());

        float[] hist = {1.0f, 4.0f, 2.0f};
        assertEquals(4.0f, DType.reduceAmaxHistory(hist, "max", 0.9f).unwrap(), 1e-6f);
        assertEquals(2.0f, DType.reduceAmaxHistory(hist, "most_recent", 0.9f).unwrap(), 1e-6f);
        float ema = DType.reduceAmaxHistory(hist, "ema", 0.5f).unwrap();
        assertTrue(Float.isFinite(ema) && ema > 0.0f);

        // Dense byte cast (f32 -> f16 -> f32)
        ByteBuffer bb = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
        bb.putFloat(1.5f).putFloat(-2.25f);
        byte[] f16Bytes = DType.castDenseBytes(bb.array(), "f32", "f16").unwrap();
        assertEquals(4, f16Bytes.length);
        byte[] backF32 = DType.castDenseBytes(f16Bytes, "f16", "f32").unwrap();
        assertEquals(8, backF32.length);
        ByteBuffer outBb = ByteBuffer.wrap(backF32).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(1.5f, outBb.getFloat(), 1e-3f);
        assertEquals(-2.25f, outBb.getFloat(), 1e-3f);

        // FP4 E2M1 x2 encode / decode
        float[] fp4In = {0.0f, 1.0f, -2.0f, 6.0f};
        byte[] fp4Packed = DType.encodeFp4E2m1X2(fp4In).unwrap();
        assertEquals(2, fp4Packed.length);
        float[] fp4Out = DType.decodeFp4E2m1X2(fp4Packed).unwrap();
        assertArrayEquals(fp4In, fp4Out, 1e-6f);

        // Complex128 multiply & dense element read/write
        Complex128Pair prod = DType.complexMulF64(1.0, 2.0, 3.0, 4.0).unwrap();
        assertEquals(-5.0, prod.re(), 1e-12);
        assertEquals(10.0, prod.im(), 1e-12);

        byte[] c128Elem = DType.writeDenseElemC128("c128", 7.25, -3.5).unwrap();
        assertEquals(16, c128Elem.length);
        Complex128Pair readBack = DType.readDenseElemC128(c128Elem, "c128", 0L).unwrap();
        assertEquals(7.25, readBack.re(), 1e-12);
        assertEquals(-3.5, readBack.im(), 1e-12);

        // Finite validators
        assertEquals(3.25f, DType.finiteF32(3.25f).unwrap(), 1e-6f);
        assertEquals(SynopStatus.ERR_NON_FINITE, DType.finiteF32(Float.NaN).error().status());
        assertEquals(-9.5, DType.finiteF64(-9.5).unwrap(), 1e-12);
        assertEquals(SynopStatus.ERR_NON_FINITE, DType.finiteF64(Double.POSITIVE_INFINITY).error().status());
    }

    @Test
    void philox4x32RngDomainsStatefulHandleAndCodecCatalog() {
        // Stateless Philox4x32 block determinism
        int[] b1 = DType.philox4x32Block(1, 2, 0, 0, 0, 0).unwrap();
        int[] b2 = DType.philox4x32Block(1, 2, 0, 0, 0, 0).unwrap();
        assertEquals(4, b1.length);
        assertArrayEquals(b1, b2);

        // 13 distinct RngDomains
        RngDomains domains = DType.rngDomains().unwrap();
        Set<Long> uniqueDomains = Set.of(
                domains.weightInit(),
                domains.dropout(),
                domains.diffusionInit(),
                domains.diffusionStep(),
                domains.diffusionTimestep(),
                domains.dlmCorrupt(),
                domains.dlmSample(),
                domains.dlmRemask(),
                domains.tokenSample(),
                domains.specVerify(),
                domains.dataShuffle(),
                domains.sketchLinalg(),
                domains.telemetry());
        assertEquals(13, uniqueDomains.size());

        // Stateful RAII PhiloxRng: all 15 lifecycle + sampling methods
        try (PhiloxRng rng = PhiloxRng.create(42L, domains.weightInit()).unwrap();
             PhiloxRng forked = rng.fork(7L).unwrap()) {
            assertTrue(rng.isValid());
            assertTrue(forked.isValid());

            int u32 = rng.nextU32().unwrap();
            long u64 = rng.nextU64().unwrap();
            assertTrue(u32 != 0 || u64 != 0L);

            float uf32 = forked.nextUnitF32().unwrap();
            assertTrue(uf32 >= 0.0f && uf32 < 1.0f);
            float of32 = forked.nextOpen01F32().unwrap();
            assertTrue(of32 > 0.0f && of32 < 1.0f);

            double uf64 = forked.nextUnitF64().unwrap();
            assertTrue(uf64 >= 0.0 && uf64 < 1.0);
            double of64 = forked.nextOpen01F64().unwrap();
            assertTrue(of64 > 0.0 && of64 < 1.0);

            double rad = forked.nextRademacherF64().unwrap();
            assertTrue(rad == -1.0 || rad == 1.0);

            int b32 = forked.nextBoundedU32(100).unwrap();
            assertTrue(b32 >= 0 && b32 < 100);
            long b64 = forked.nextBoundedU64(1000L).unwrap();
            assertTrue(b64 >= 0L && b64 < 1000L);

            float[] uFill = forked.nextUniformF32Fill(16).unwrap();
            assertEquals(16, uFill.length);
            for (float v : uFill) {
                assertTrue(v >= 0.0f && v < 1.0f);
            }

            float[] nFill = forked.nextNormalF32Fill(17).unwrap();
            assertEquals(17, nFill.length);
            for (float v : nFill) {
                assertTrue(Float.isFinite(v));
            }

            int[] perm = forked.shuffleIndices(12).unwrap();
            assertEquals(12, perm.length);
            Set<Integer> seen = new HashSet<>();
            for (int p : perm) {
                assertTrue(p >= 0 && p < 12);
                seen.add(p);
            }
            assertEquals(12, seen.size());
        }

        // Idempotent close & post-close null-pointer firewall
        PhiloxRng closedRng = PhiloxRng.create(1L, 0L).unwrap();
        closedRng.close();
        closedRng.close();
        assertFalse(closedRng.isValid());
        SynopResult<Integer> afterClose = closedRng.nextU32();
        assertTrue(afterClose.isErr());
        assertEquals(SynopStatus.ERR_NULL_POINTER, afterClose.error().status());

        // DTypeCodecCatalog
        DTypeCodecCatalog cat = DType.codecCatalog().unwrap();
        assertEquals(4, cat.complex32Bytes());
        assertEquals(8, cat.complex64Bytes());
        assertEquals(16, cat.complex128Bytes());
        assertEquals(32, cat.complex256Bytes());
        assertTrue(cat.ggufQ4_0BlockBytes() > 0);
        assertTrue(cat.ggufQ8_0BlockBytes() > 0);
        assertTrue(cat.ggufQ4KBlockBytes() > 0);
        assertTrue(cat.ggufQ5KBlockBytes() > 0);
        assertTrue(cat.ggufQ6KBlockBytes() > 0);
        assertTrue(cat.ggufIq2XxsBlockBytes() > 0);
        assertTrue(cat.ggufIq4NlBlockBytes() > 0);
        assertTrue(cat.dtypeTagBytes() > 0);
        assertTrue(cat.storageFormatTagBytes() > 0);
    }

    @Test
    void opSchemaCatalogDescriptorsPoliciesMetaInferenceAndCompileContext() {
        assertEquals(63, OpSchema.totalDefinedCoreOps());
        assertEquals(63L, OpSchema.listCount());

        List<OpDescriptorInfo> allOps = OpSchema.allOps().unwrap();
        assertEquals(63, allOps.size());

        OpDescriptorInfo first = OpSchema.getAt(0L).unwrap();
        assertEquals(first, OpSchema.getOp(first.opcode()).unwrap());
        assertEquals(first, OpSchema.getOpByName(first.name()).unwrap());
        assertEquals(first, OpSchema.getOpByName(first.qualifiedName()).unwrap());
        assertFalse(first.name().isBlank());
        assertFalse(first.domain().isBlank());
        assertFalse(first.adjointPolicy().isBlank());

        OpNumericPolicyInfo policy = OpSchema.getNumericPolicy(first.opcode()).unwrap();
        assertFalse(policy.inputPromoteRule().isBlank());
        assertFalse(policy.fwdAccumDtype().isBlank());
        assertFalse(policy.bwdAccumDtype().isBlank());
        assertFalse(policy.minReduceDtype().isBlank());

        OpDetailsInfo details = OpSchema.getOpDetails(first.opcode()).unwrap();
        assertEquals(first.opcode(), details.opcode());
        assertEquals(first.name(), details.name());
        assertFalse(details.qualifiedName().isBlank());

        // Meta inference: matmul (2x3) @ (3x4) -> (2x4)
        OpDescriptorInfo matmulOp = OpSchema.getOpByName("matmul").unwrap();
        List<InferredTensorMeta> mmOut = OpSchema.inferCoreOpMeta(
                matmulOp.opcode(),
                List.of(
                        new TensorInputSpec(new long[] {2L, 3L}, "f32"),
                        new TensorInputSpec(new long[] {3L, 4L}, "f32")))
                .unwrap();
        assertEquals(1, mmOut.size());
        assertEquals(2, mmOut.get(0).rank());
        assertArrayEquals(new long[] {2L, 4L}, mmOut.get(0).dims());
        assertFalse(mmOut.get(0).format().isBlank());

        // CompileContext validation
        CompileContextCheck lazyCheck = OpSchema.checkCompileContext(
                "default", "lazy", "flash_auto", true, 1, 2).unwrap();
        assertEquals("Default", lazyCheck.stance());
        assertEquals("Lazy", lazyCheck.execMode());
        assertEquals("FlashAuto", lazyCheck.sdpaPref());
        assertEquals("FlushToZero", lazyCheck.denormalMode());
        assertTrue(lazyCheck.allowsRecompile());
        assertTrue(lazyCheck.isLazy());

        CompileContextCheck staticCheck = OpSchema.checkCompileContext(
                "static_only", "eager", "math_exact", false, 0, 0).unwrap();
        assertEquals("StaticOnly", staticCheck.stance());
        assertEquals("Eager", staticCheck.execMode());
        assertEquals("Preserve", staticCheck.denormalMode());
        assertFalse(staticCheck.allowsRecompile());
        assertFalse(staticCheck.isLazy());

        // OpSchemaSlotCatalog
        OpSchemaSlotCatalog catalog = OpSchema.slotCatalog().unwrap();
        assertEquals(SynopOpSchema.SCHEMA_ABI_VERSION, catalog.schemaAbiVersion());
        assertEquals(63, catalog.coreOpTableLen());
        assertTrue(catalog.coreOpSlotsLen() >= 63);
        assertEquals(63, catalog.activeSlotCount());
        assertTrue(catalog.pathIdBytes() > 0);
        assertTrue(catalog.regionIdBytes() > 0);
        assertTrue(catalog.shardingSpecIdBytes() > 0);
        assertTrue(catalog.symDimIdBytes() > 0);
        assertTrue(catalog.aliasGroupIdBytes() > 0);
    }
}
