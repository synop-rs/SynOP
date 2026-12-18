package rs.synop.model;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeModel;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Facade for standalone SynOP Layer 4 Model Organization &amp; Runtime State utilities
 * ({@code synop_c_model.h}, 124 symbols, 12 PODs).
 */
public final class Model {
    private Model() {}

    /** Builds a {@link PrecisionScopeInfo} from Layer 0 dtype policy for {@code forwardDtype}. */
    public static SynopResult<PrecisionScopeInfo> precisionScopeFromDtype(String forwardDtype) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dtSeg = ModelTensorBridge.allocCString(arena, forwardDtype);
            MemorySegment out = arena.allocate(NativeModel.PRECISION_SCOPE_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_PRECISION_SCOPE_FROM_DTYPE
                    .invokeExact(dtSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(PrecisionScopeInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Queries the number of built-in {@code QuantRecipePreset} variants. */
    public static SynopResult<Long> quantRecipePresetCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeModel.SYNOP_MODEL_QUANT_RECIPE_PRESET_COUNT.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns the canonical {@code QuantRecipePreset} name at {@code index}. */
    public static SynopResult<String> quantRecipePresetAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    64L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_QUANT_RECIPE_PRESET_AT
                            .invokeExact(index, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Constructs a {@link QatStePolicyInfo} snapshot. */
    public static SynopResult<QatStePolicyInfo> qatStePolicyInit(
            boolean dualAxis,
            boolean stochasticBwdRounding,
            boolean clampGradOutsideRange) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeModel.QAT_STE_POLICY_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_QAT_STE_POLICY_INIT.invokeExact(
                    dualAxis, stochasticBwdRounding, clampGradOutsideRange, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(QatStePolicyInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Constructs and validates a {@link KvCachePrecisionInfo} specification. */
    public static SynopResult<KvCachePrecisionInfo> kvCachePrecisionSpecValidate(
            String kDtype,
            String vDtype,
            String scaleDtype,
            String descaleGranularity,
            String kScaling,
            String vScaling,
            boolean allowFp8QkGemm,
            boolean forceFp32SoftmaxLse,
            short quantGroupSize) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment kSeg = ModelTensorBridge.allocCString(arena, kDtype);
            MemorySegment vSeg = ModelTensorBridge.allocCString(arena, vDtype);
            MemorySegment sSeg = ModelTensorBridge.allocCString(arena, scaleDtype);
            MemorySegment dgSeg = ModelTensorBridge.allocCString(arena, descaleGranularity);
            MemorySegment ksSeg = ModelTensorBridge.allocCString(arena, kScaling);
            MemorySegment vsSeg = ModelTensorBridge.allocCString(arena, vScaling);
            MemorySegment out = arena.allocate(NativeModel.KV_CACHE_PRECISION_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_KV_CACHE_PRECISION_SPEC_VALIDATE.invokeExact(
                    kSeg,
                    vSeg,
                    sSeg,
                    dgSeg,
                    ksSeg,
                    vsSeg,
                    allowFp8QkGemm,
                    forceFp32SoftmaxLse,
                    quantGroupSize,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(KvCachePrecisionInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns the reversible GPT-2 byte-to-Unicode character for {@code byteVal} (0..255). */
    public static SynopResult<String> gpt2ByteToUnicodeAt(byte byteVal) {
        try (Arena arena = Arena.ofConfined()) {
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    16L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_GPT2_BYTE_TO_UNICODE_AT
                            .invokeExact(byteVal, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns whether {@code kind} requires GATE-07 FP32 spatial coordinates. */
    public static SynopResult<Boolean> modalityRequiresFp32Coords(String kind) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment kindSeg = ModelTensorBridge.allocCString(arena, kind);
            MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeModel.SYNOP_MODEL_MODALITY_REQUIRES_FP32_COORDS
                    .invokeExact(kindSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Computes the 32-byte RFC 7693 BLAKE2b-256 {@code ModalityHash} for a payload buffer. */
    public static SynopResult<byte[]> modalityHash(
            String kind, int codecId, long[] shape, String dtype, byte[] rawBytes) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment kindSeg = ModelTensorBridge.allocCString(arena, kind);
            long[] safeShape = shape == null ? new long[0] : shape;
            byte[] safeBytes = rawBytes == null ? new byte[0] : rawBytes;
            MemorySegment shapeSeg = ModelTensorBridge.allocLongs(arena, safeShape);
            MemorySegment dtSeg = ModelTensorBridge.allocCString(arena, dtype);
            MemorySegment bytesSeg = ModelTensorBridge.allocBytes(arena, safeBytes);
            MemorySegment outDigest = arena.allocate(ValueLayout.JAVA_BYTE, 32L);
            int status = (int) NativeModel.SYNOP_MODEL_MODALITY_HASH.invokeExact(
                    kindSeg,
                    codecId,
                    shapeSeg,
                    (long) safeShape.length,
                    dtSeg,
                    bytesSeg,
                    (long) safeBytes.length,
                    outDigest);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ModelTensorBridge.readFixedBytes(outDigest, 0L, 32));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Computes a 32-byte RFC 7693 BLAKE2b-256 digest with optional 16-byte personalization. */
    public static SynopResult<byte[]> blake2b256(byte[] data, byte[] personalization16) {
        try (Arena arena = Arena.ofConfined()) {
            byte[] safeData = data == null ? new byte[0] : data;
            MemorySegment dataSeg = ModelTensorBridge.allocBytes(arena, safeData);
            MemorySegment persSeg = personalization16 == null
                    ? MemorySegment.NULL
                    : ModelTensorBridge.allocBytes(arena, personalization16);
            MemorySegment outDigest = arena.allocate(ValueLayout.JAVA_BYTE, 32L);
            int status = (int) NativeModel.SYNOP_MODEL_BLAKE2B_256.invokeExact(
                    dataSeg, (long) safeData.length, persSeg, outDigest);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ModelTensorBridge.readFixedBytes(outDigest, 0L, 32));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Constructs a {@link ModalitySpanHeaderInfo} snapshot. */
    public static SynopResult<ModalitySpanHeaderInfo> modalitySpanHeaderInit(
            int tokenOffset, int tokenLen, String encoderRole, String kind, byte flags) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment roleSeg = ModelTensorBridge.allocCString(arena, encoderRole);
            MemorySegment kindSeg = ModelTensorBridge.allocCString(arena, kind);
            MemorySegment out = arena.allocate(NativeModel.MODALITY_SPAN_HEADER_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_MODALITY_SPAN_HEADER_INIT.invokeExact(
                    tokenOffset, tokenLen, roleSeg, kindSeg, flags, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ModalitySpanHeaderInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Constructs an {@link EncoderProjectorBridgeInfo} snapshot. */
    public static SynopResult<EncoderProjectorBridgeInfo> encoderProjectorBridgeInit(
            String kind,
            String encoderRole,
            String targetRole,
            int outputDim,
            String projectorRole,
            boolean requiresFp32Coords) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment kindSeg = ModelTensorBridge.allocCString(arena, kind);
            MemorySegment encSeg = ModelTensorBridge.allocCString(arena, encoderRole);
            MemorySegment tgtSeg = ModelTensorBridge.allocCString(arena, targetRole);
            MemorySegment projSeg = ModelTensorBridge.allocCString(arena, projectorRole);
            MemorySegment out = arena.allocate(NativeModel.ENCODER_PROJECTOR_BRIDGE_INFO_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_ENCODER_PROJECTOR_BRIDGE_INIT.invokeExact(
                    kindSeg, encSeg, tgtSeg, outputDim, projSeg, requiresFp32Coords, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(EncoderProjectorBridgeInfo.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Parses a JSON string using SynOP's zero-crate RFC 8259 parser and returns its value kind. */
    public static SynopResult<String> parseJsonKind(String json) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment jsonSeg = ModelTensorBridge.allocCString(arena, json);
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    32L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_PARSE_JSON_KIND
                            .invokeExact(jsonSeg, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Queries the number of built-in {@code ModelArchitectureRecipe} families (31). */
    public static SynopResult<Long> builtinRecipeCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeModel.SYNOP_MODEL_BUILTIN_RECIPE_COUNT.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns the family name of built-in recipe {@code index}. */
    public static SynopResult<String> builtinRecipeFamilyAt(long index) {
        try (Arena arena = Arena.ofConfined()) {
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    64L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_BUILTIN_RECIPE_FAMILY_AT
                            .invokeExact(index, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Queries how many HuggingFace {@code model_type} strings built-in recipe {@code recipeIndex} supports. */
    public static SynopResult<Long> builtinRecipeModelTypeCount(long recipeIndex) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeModel.SYNOP_MODEL_BUILTIN_RECIPE_MODEL_TYPE_COUNT
                    .invokeExact(recipeIndex, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Returns the {@code typeIndex}-th supported {@code model_type} string of built-in recipe {@code recipeIndex}. */
    public static SynopResult<String> builtinRecipeModelTypeAt(long recipeIndex, long typeIndex) {
        try (Arena arena = Arena.ofConfined()) {
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    64L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_BUILTIN_RECIPE_MODEL_TYPE_AT
                            .invokeExact(recipeIndex, typeIndex, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Populates the live Layer 4 model architecture catalog and 138-symbol witness. */
    public static SynopResult<ModelArchitectureCatalog> catalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeModel.ARCHITECTURE_CATALOG_LAYOUT);
            int status = (int) NativeModel.SYNOP_MODEL_ARCHITECTURE_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ModelArchitectureCatalog.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
