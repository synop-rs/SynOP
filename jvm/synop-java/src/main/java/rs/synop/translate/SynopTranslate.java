package rs.synop.translate;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.charset.StandardCharsets;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeTranslate;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * High-level Java 23 Panama FFM facade for SynOP Interop Axis 1 ({@code synop-translate}),
 * covering 100% of {@code cpp/include/synop/synop_c_translate.h} (all 20 C99 ABI symbols and
 * both fixed-layout POD structs) with deterministic {@link Arena#ofConfined()} allocation and
 * leak-free {@code synop_string_free} cleanup in {@code finally} blocks.
 */
public final class SynopTranslate {
    private SynopTranslate() {}

    // =========================================================================
    // 1-8. Catalogs, HF Ingest, Purification, Transpilation, Weaving, Weight Plan
    // =========================================================================

    /** 1. Returns a JSON array of all 7 supported target framework dialect identifiers. */
    public static SynopResult<String> supportedDialectsJson() {
        return callOutJsonOnly(NativeTranslate.SYNOP_TRANSLATE_SUPPORTED_DIALECTS_JSON);
    }

    /** 2. Returns a JSON array of all supported HuggingFace architecture family identifiers. */
    public static SynopResult<String> supportedHfFamiliesJson() {
        return callOutJsonOnly(NativeTranslate.SYNOP_TRANSLATE_SUPPORTED_HF_FAMILIES_JSON);
    }

    /** 3. Ingests a HuggingFace {@code config.json} string into canonical SynOP IR JSON. */
    public static SynopResult<String> ingestHfConfig(String configJson) {
        return ingestHfConfig(configJson, null);
    }

    /** 3. Ingests a HuggingFace {@code config.json} string with an optional model name override. */
    public static SynopResult<String> ingestHfConfig(String configJson, String modelNameOpt) {
        if (configJson == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "configJson must not be null");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = arena.allocateFrom(configJson, StandardCharsets.UTF_8);
            MemorySegment nameSeg = modelNameOpt == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(modelNameOpt, StandardCharsets.UTF_8);
            MemorySegment outSlot = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment rawPtr = MemorySegment.NULL;
            try {
                int status = (int) NativeTranslate.SYNOP_TRANSLATE_INGEST_HF_CONFIG.invokeExact(
                        cfgSeg, nameSeg, outSlot);
                rawPtr = outSlot.get(ValueLayout.ADDRESS, 0L);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NativeCore.readCString(rawPtr));
            } finally {
                freeNativeString(rawPtr);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** 4. Purifies in-place ops / stateful RNG and verifies a canonical IR JSON. */
    public static SynopResult<String> purifyAndVerify(String irJson) {
        return callStrToOutJson(NativeTranslate.SYNOP_TRANSLATE_PURIFY_AND_VERIFY, irJson, "irJson");
    }

    /** 5. Purifies, verifies, builds weight plan, and emits target dialect code from canonical IR JSON. */
    public static SynopResult<String> transpileIr(String irJson, String targetDialect) {
        if (irJson == null || targetDialect == null) {
            return SynopResult.err(
                    SynopStatus.ERR_NULL_POINTER, "irJson and targetDialect must not be null");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment irSeg = arena.allocateFrom(irJson, StandardCharsets.UTF_8);
            MemorySegment dialectSeg = arena.allocateFrom(targetDialect, StandardCharsets.UTF_8);
            MemorySegment outSlot = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment rawPtr = MemorySegment.NULL;
            try {
                int status = (int) NativeTranslate.SYNOP_TRANSLATE_TRANSPILE_IR.invokeExact(
                        irSeg, dialectSeg, outSlot);
                rawPtr = outSlot.get(ValueLayout.ADDRESS, 0L);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NativeCore.readCString(rawPtr));
            } finally {
                freeNativeString(rawPtr);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** 6. End-to-end HuggingFace {@code config.json} to target dialect transpilation. */
    public static SynopResult<String> transpileHfConfig(String configJson, String targetDialect) {
        return transpileHfConfig(configJson, targetDialect, null);
    }

    /** 6. End-to-end HuggingFace {@code config.json} to target dialect transpilation with optional name. */
    public static SynopResult<String> transpileHfConfig(
            String configJson, String targetDialect, String modelNameOpt) {
        if (configJson == null || targetDialect == null) {
            return SynopResult.err(
                    SynopStatus.ERR_NULL_POINTER, "configJson and targetDialect must not be null");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = arena.allocateFrom(configJson, StandardCharsets.UTF_8);
            MemorySegment dialectSeg = arena.allocateFrom(targetDialect, StandardCharsets.UTF_8);
            MemorySegment nameSeg = modelNameOpt == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(modelNameOpt, StandardCharsets.UTF_8);
            MemorySegment outSlot = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment rawPtr = MemorySegment.NULL;
            try {
                int status = (int) NativeTranslate.SYNOP_TRANSLATE_TRANSPILE_HF_CONFIG.invokeExact(
                        cfgSeg, dialectSeg, nameSeg, outSlot);
                rawPtr = outSlot.get(ValueLayout.ADDRESS, 0L);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NativeCore.readCString(rawPtr));
            } finally {
                freeNativeString(rawPtr);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** 7. Purifies &amp; verifies canonical IR once at the SynOP hub and weaves it to all 7 target dialects. */
    public static SynopResult<String> weaveAll(String irJson) {
        return callStrToOutJson(NativeTranslate.SYNOP_TRANSLATE_WEAVE_ALL, irJson, "irJson");
    }

    /** 8. Builds a target dialect weight remap plan JSON and standalone Python safetensors script. */
    public static SynopResult<WeightPlanResult> buildWeightPlan(String irJson, String targetDialect) {
        if (irJson == null || targetDialect == null) {
            return SynopResult.err(
                    SynopStatus.ERR_NULL_POINTER, "irJson and targetDialect must not be null");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment irSeg = arena.allocateFrom(irJson, StandardCharsets.UTF_8);
            MemorySegment dialectSeg = arena.allocateFrom(targetDialect, StandardCharsets.UTF_8);
            MemorySegment planSlot = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment scriptSlot = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment planPtr = MemorySegment.NULL;
            MemorySegment scriptPtr = MemorySegment.NULL;
            try {
                int status = (int) NativeTranslate.SYNOP_TRANSLATE_BUILD_WEIGHT_PLAN.invokeExact(
                        irSeg, dialectSeg, planSlot, scriptSlot);
                planPtr = planSlot.get(ValueLayout.ADDRESS, 0L);
                scriptPtr = scriptSlot.get(ValueLayout.ADDRESS, 0L);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new WeightPlanResult(
                        NativeCore.readCString(planPtr),
                        NativeCore.readCString(scriptPtr)));
            } finally {
                freeNativeString(planPtr);
                freeNativeString(scriptPtr);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 9-15. Bidirectional Weight & Layout Transpositions
    // =========================================================================

    /** 9. Exact 2D transpose {@code [rows, cols] -> [cols, rows]}. */
    public static SynopResult<float[]> transpose2dF32(float[] src, int rows, int cols) {
        if (src == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "src must not be null");
        }
        if (rows < 0 || cols < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "rows and cols must be >= 0");
        }
        long expected = (long) rows * (long) cols;
        if (expected != src.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "src length (" + src.length + ") != rows * cols (" + expected + ")");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = allocateFloatArray(arena, src);
            MemorySegment dstSeg = allocateFloatBuffer(arena, src.length);
            int status = (int) NativeTranslate.SYNOP_TRANSLATE_TRANSPOSE_2D_F32.invokeExact(
                    srcSeg, (long) rows, (long) cols, dstSeg, (long) src.length);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readFloatArray(dstSeg, src.length));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** 10. Exact 4D Conv2d kernel transposition {@code [O, I, kH, kW] -> [kH, kW, I, O]}. */
    public static SynopResult<float[]> transposeOihwToHwioF32(
            float[] src, int o, int i, int kh, int kw) {
        return transpose4dF32(
                NativeTranslate.SYNOP_TRANSLATE_TRANSPOSE_OIHW_TO_HWIO_F32, src, o, i, kh, kw);
    }

    /** 11. Exact 4D Conv2d kernel transposition {@code [kH, kW, I, O] -> [O, I, kH, kW]}. */
    public static SynopResult<float[]> transposeHwioToOihwF32(
            float[] src, int kh, int kw, int i, int o) {
        return transpose4dF32(
                NativeTranslate.SYNOP_TRANSLATE_TRANSPOSE_HWIO_TO_OIHW_F32, src, kh, kw, i, o);
    }

    /** 12. Splits a fused QKV projection {@code [qDim + kDim + vDim, inDim]} into {@code (Q, K, V)}. */
    public static SynopResult<SplitQkvResult> splitFusedQkvF32(
            float[] src, int qDim, int kDim, int vDim, int inDim) {
        if (src == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "src must not be null");
        }
        if (qDim < 0 || kDim < 0 || vDim < 0 || inDim < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "QKV dimensions must be >= 0");
        }
        long qLenL = (long) qDim * (long) inDim;
        long kLenL = (long) kDim * (long) inDim;
        long vLenL = (long) vDim * (long) inDim;
        long totalL = qLenL + kLenL + vLenL;
        if (totalL != src.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "src length (" + src.length + ") != (qDim + kDim + vDim) * inDim (" + totalL + ")");
        }
        int qLen = Math.toIntExact(qLenL);
        int kLen = Math.toIntExact(kLenL);
        int vLen = Math.toIntExact(vLenL);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = allocateFloatArray(arena, src);
            MemorySegment qSeg = allocateFloatBuffer(arena, qLen);
            MemorySegment kSeg = allocateFloatBuffer(arena, kLen);
            MemorySegment vSeg = allocateFloatBuffer(arena, vLen);
            int status = (int) NativeTranslate.SYNOP_TRANSLATE_SPLIT_FUSED_QKV_F32.invokeExact(
                    srcSeg,
                    (long) qDim,
                    (long) kDim,
                    (long) vDim,
                    (long) inDim,
                    qSeg,
                    kSeg,
                    vSeg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SplitQkvResult(
                    readFloatArray(qSeg, qLen),
                    readFloatArray(kSeg, kLen),
                    readFloatArray(vSeg, vLen)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** 13. Fuses separate {@code (Q, K, V)} projections into {@code [qDim + kDim + vDim, inDim]}. */
    public static SynopResult<float[]> fuseQkvF32(
            float[] q, float[] k, float[] v, int qDim, int kDim, int vDim, int inDim) {
        if (q == null || k == null || v == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "q, k, and v must not be null");
        }
        if (qDim < 0 || kDim < 0 || vDim < 0 || inDim < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "QKV dimensions must be >= 0");
        }
        long qLenL = (long) qDim * (long) inDim;
        long kLenL = (long) kDim * (long) inDim;
        long vLenL = (long) vDim * (long) inDim;
        if (q.length != qLenL || k.length != kLenL || v.length != vLenL) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "q/k/v lengths do not match qDim/kDim/vDim * inDim");
        }
        long totalL = qLenL + kLenL + vLenL;
        if (totalL > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "fused QKV output exceeds int capacity");
        }
        int total = (int) totalL;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment qSeg = allocateFloatArray(arena, q);
            MemorySegment kSeg = allocateFloatArray(arena, k);
            MemorySegment vSeg = allocateFloatArray(arena, v);
            MemorySegment dstSeg = allocateFloatBuffer(arena, total);
            int status = (int) NativeTranslate.SYNOP_TRANSLATE_FUSE_QKV_F32.invokeExact(
                    qSeg,
                    kSeg,
                    vSeg,
                    (long) qDim,
                    (long) kDim,
                    (long) vDim,
                    (long) inDim,
                    dstSeg,
                    totalL);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readFloatArray(dstSeg, total));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** 14. Permutes Q/K projection rows from interleaved RoPE layout to split-half RoPE layout. */
    public static SynopResult<float[]> ropeInterleavedToHalfF32(
            float[] src, int numHeads, int headDim, int inDim) {
        return ropePermuteF32(
                NativeTranslate.SYNOP_TRANSLATE_ROPE_INTERLEAVED_TO_HALF_F32,
                src,
                numHeads,
                headDim,
                inDim);
    }

    /** 15. Permutes Q/K projection rows from split-half RoPE layout to interleaved RoPE layout. */
    public static SynopResult<float[]> ropeHalfToInterleavedF32(
            float[] src, int numHeads, int headDim, int inDim) {
        return ropePermuteF32(
                NativeTranslate.SYNOP_TRANSLATE_ROPE_HALF_TO_INTERLEAVED_F32,
                src,
                numHeads,
                headDim,
                inDim);
    }

    // =========================================================================
    // 16-17. Numerical Equivalence Oracle & Live Central Hub Certification
    // =========================================================================

    /** 16. Verifies numerical equivalence between {@code sourceOut} and {@code targetOut}. */
    public static SynopResult<EquivalenceReport> verifyEquivalenceF32(
            float[] sourceOut, float[] targetOut, double rtol, double atol) {
        if (sourceOut == null || targetOut == null) {
            return SynopResult.err(
                    SynopStatus.ERR_NULL_POINTER, "sourceOut and targetOut must not be null");
        }
        if (sourceOut.length != targetOut.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "sourceOut length (" + sourceOut.length + ") != targetOut length (" + targetOut.length + ")");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = allocateFloatArray(arena, sourceOut);
            MemorySegment tgtSeg = allocateFloatArray(arena, targetOut);
            MemorySegment reportSeg = arena.allocate(NativeTranslate.EQUIVALENCE_REPORT_LAYOUT);
            int status = (int) NativeTranslate.SYNOP_TRANSLATE_VERIFY_EQUIVALENCE_F32.invokeExact(
                    srcSeg, tgtSeg, (long) sourceOut.length, rtol, atol, reportSeg);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(EquivalenceReport.readFrom(reportSeg));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** 17. Certifies a canonical model JSON across {@code batchDims} and includes the JSON report. */
    public static SynopResult<HubCertResult> certifyModelHub(
            String irJson, long[] batchDims, long seed) {
        return certifyModelHub(irJson, batchDims, seed, true);
    }

    /** 17. Certifies a canonical model JSON across {@code batchDims} with optional JSON report. */
    public static SynopResult<HubCertResult> certifyModelHub(
            String irJson, long[] batchDims, long seed, boolean includeJson) {
        if (irJson == null || batchDims == null) {
            return SynopResult.err(
                    SynopStatus.ERR_NULL_POINTER, "irJson and batchDims must not be null");
        }
        for (long d : batchDims) {
            if (d < 0L) {
                return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "batchDims entries must be >= 0");
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment irSeg = arena.allocateFrom(irJson, StandardCharsets.UTF_8);
            MemorySegment dimsSeg = batchDims.length == 0
                    ? arena.allocate(ValueLayout.JAVA_LONG)
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, batchDims);
            MemorySegment summarySeg = arena.allocate(NativeTranslate.HUB_CERT_SUMMARY_LAYOUT);
            MemorySegment jsonSlot = includeJson ? arena.allocate(ValueLayout.ADDRESS) : MemorySegment.NULL;
            MemorySegment jsonPtr = MemorySegment.NULL;
            try {
                int status = (int) NativeTranslate.SYNOP_TRANSLATE_CERTIFY_MODEL_HUB.invokeExact(
                        irSeg, dimsSeg, (long) batchDims.length, seed, summarySeg, jsonSlot);
                if (includeJson) {
                    jsonPtr = jsonSlot.get(ValueLayout.ADDRESS, 0L);
                }
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                String reportJson = includeJson ? NativeCore.readCString(jsonPtr) : "";
                return SynopResult.ok(HubCertResult.readFrom(summarySeg, reportJson));
            } finally {
                freeNativeString(jsonPtr);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // 18-20. Hub RewriteRegistry Queries
    // =========================================================================

    /** 18. Lists all canonical hub rewrite op keys registered in {@code RewriteRegistry} as JSON. */
    public static SynopResult<String> listRewriteOpsJson() {
        return callOutJsonOnly(NativeTranslate.SYNOP_TRANSLATE_LIST_REWRITE_OPS_JSON);
    }

    /** 19. Translates a source framework symbol through the SynOP hub to a target rewrite rule JSON. */
    public static SynopResult<String> symbolThroughHubJson(
            String sourceDialect, String symbol, String targetDialect) {
        if (sourceDialect == null || symbol == null || targetDialect == null) {
            return SynopResult.err(
                    SynopStatus.ERR_NULL_POINTER,
                    "sourceDialect, symbol, and targetDialect must not be null");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = arena.allocateFrom(sourceDialect, StandardCharsets.UTF_8);
            MemorySegment symSeg = arena.allocateFrom(symbol, StandardCharsets.UTF_8);
            MemorySegment tgtSeg = arena.allocateFrom(targetDialect, StandardCharsets.UTF_8);
            MemorySegment outSlot = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment rawPtr = MemorySegment.NULL;
            try {
                int status = (int) NativeTranslate.SYNOP_TRANSLATE_SYMBOL_THROUGH_HUB_JSON.invokeExact(
                        srcSeg, symSeg, tgtSeg, outSlot);
                rawPtr = outSlot.get(ValueLayout.ADDRESS, 0L);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NativeCore.readCString(rawPtr));
            } finally {
                freeNativeString(rawPtr);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** 20. Projects a keyword argument through the SynOP hub ({@code source -> canonical -> target}). */
    public static SynopResult<String> kwargThroughHubJson(
            String sourceDialect, String canonicalOp, String kwarg, String targetDialect) {
        if (sourceDialect == null || canonicalOp == null || kwarg == null || targetDialect == null) {
            return SynopResult.err(
                    SynopStatus.ERR_NULL_POINTER,
                    "sourceDialect, canonicalOp, kwarg, and targetDialect must not be null");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = arena.allocateFrom(sourceDialect, StandardCharsets.UTF_8);
            MemorySegment opSeg = arena.allocateFrom(canonicalOp, StandardCharsets.UTF_8);
            MemorySegment kwSeg = arena.allocateFrom(kwarg, StandardCharsets.UTF_8);
            MemorySegment tgtSeg = arena.allocateFrom(targetDialect, StandardCharsets.UTF_8);
            MemorySegment outSlot = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment rawPtr = MemorySegment.NULL;
            try {
                int status = (int) NativeTranslate.SYNOP_TRANSLATE_KWARG_THROUGH_HUB_JSON.invokeExact(
                        srcSeg, opSeg, kwSeg, tgtSeg, outSlot);
                rawPtr = outSlot.get(ValueLayout.ADDRESS, 0L);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NativeCore.readCString(rawPtr));
            } finally {
                freeNativeString(rawPtr);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Private Panama FFM Helpers
    // =========================================================================

    private static void freeNativeString(MemorySegment ptr) {
        if (ptr == null || ptr.equals(MemorySegment.NULL)) {
            return;
        }
        try {
            NativeTranslate.SYNOP_STRING_FREE.invokeExact(ptr);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<String> callOutJsonOnly(MethodHandle handle) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outSlot = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment rawPtr = MemorySegment.NULL;
            try {
                int status = (int) handle.invokeExact(outSlot);
                rawPtr = outSlot.get(ValueLayout.ADDRESS, 0L);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NativeCore.readCString(rawPtr));
            } finally {
                freeNativeString(rawPtr);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<String> callStrToOutJson(
            MethodHandle handle, String input, String argName) {
        if (input == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, argName + " must not be null");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment inSeg = arena.allocateFrom(input, StandardCharsets.UTF_8);
            MemorySegment outSlot = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment rawPtr = MemorySegment.NULL;
            try {
                int status = (int) handle.invokeExact(inSeg, outSlot);
                rawPtr = outSlot.get(ValueLayout.ADDRESS, 0L);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NativeCore.readCString(rawPtr));
            } finally {
                freeNativeString(rawPtr);
            }
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<float[]> transpose4dF32(
            MethodHandle handle, float[] src, int d0, int d1, int d2, int d3) {
        if (src == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "src must not be null");
        }
        if (d0 < 0 || d1 < 0 || d2 < 0 || d3 < 0) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "4D dimensions must be >= 0");
        }
        long expected = (long) d0 * (long) d1 * (long) d2 * (long) d3;
        if (expected != src.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "src length (" + src.length + ") != d0 * d1 * d2 * d3 (" + expected + ")");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = allocateFloatArray(arena, src);
            MemorySegment dstSeg = allocateFloatBuffer(arena, src.length);
            int status = (int) handle.invokeExact(
                    srcSeg, (long) d0, (long) d1, (long) d2, (long) d3, dstSeg, (long) src.length);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readFloatArray(dstSeg, src.length));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<float[]> ropePermuteF32(
            MethodHandle handle, float[] src, int numHeads, int headDim, int inDim) {
        if (src == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "src must not be null");
        }
        if (numHeads < 0 || headDim < 0 || inDim < 0) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG, "numHeads, headDim, and inDim must be >= 0");
        }
        long expected = (long) numHeads * (long) headDim * (long) inDim;
        if (expected != src.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "src length (" + src.length + ") != numHeads * headDim * inDim (" + expected + ")");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = allocateFloatArray(arena, src);
            MemorySegment dstSeg = allocateFloatBuffer(arena, src.length);
            int status = (int) handle.invokeExact(
                    srcSeg,
                    (long) numHeads,
                    (long) headDim,
                    (long) inDim,
                    dstSeg,
                    (long) src.length);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readFloatArray(dstSeg, src.length));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static MemorySegment allocateFloatArray(Arena arena, float[] data) {
        if (data.length == 0) {
            return arena.allocate(ValueLayout.JAVA_FLOAT);
        }
        return arena.allocateFrom(ValueLayout.JAVA_FLOAT, data);
    }

    private static MemorySegment allocateFloatBuffer(Arena arena, int count) {
        if (count == 0) {
            return arena.allocate(ValueLayout.JAVA_FLOAT);
        }
        return arena.allocate(ValueLayout.JAVA_FLOAT, count);
    }

    private static float[] readFloatArray(MemorySegment seg, int count) {
        if (count == 0) {
            return new float[0];
        }
        return seg.asSlice(0L, (long) count * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT);
    }
}
